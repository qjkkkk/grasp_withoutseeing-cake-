#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


RawFrame = Dict[str, np.ndarray]


@dataclass
class TactileDetectorConfig:
    detect_hz: float = 15.0
    log_hz: float = 1.0
    baseline_seconds: float = 5.0
    contact_consecutive_frames: int = 1

    # 比上一版更灵敏。真实环境误触发多时，优先调大这三个值。
    min_cell_delta: float = 18.0
    min_region_sum_delta: float = 70.0
    min_frame_delta: float = 12.0
    noise_std_scale: float = 4.0

    include_palm: bool = True

    # 动态基线：无触碰时跟随漂移；恢复期快速重建零点。
    baseline_alpha_free: float = 0.05
    baseline_alpha_contact: float = 0.0
    baseline_alpha_recover: float = 0.35

    # 触觉皮肤触碰后零点漂移明显，所以按“事件”检测：
    # 触碰后如果相邻帧变化连续变小，就认为这次触碰事件结束，进入恢复期。
    release_consecutive_frames: int = 4
    recovery_seconds: float = 1.0

    hand_ip: str = "192.168.1.21"
    hand_port: int = 6000


@dataclass
class SensorPart:
    key: str
    name: str
    start_attr: str
    end_attr: str
    raw_len: int


@dataclass
class SensorRegion:
    part_key: str
    part_name: str
    region_key: str
    region_name: str
    data_slice: slice

    @property
    def full_key(self) -> str:
        return f"{self.part_key}_{self.region_key}"

    @property
    def description(self) -> str:
        return f"{self.part_name}{self.region_name}"


@dataclass
class ContactEvent:
    part_key: str
    part_name: str
    region_key: str
    region_name: str
    sum_abs_delta: float
    max_abs_delta: float
    max_frame_delta: float
    max_cell_index: int
    triggered_by: Tuple[str, ...]

    @property
    def description(self) -> str:
        return f"{self.part_name}{self.region_name}"


@dataclass
class TactileDetectionResult:
    touched: bool
    contact_count: int
    contacts: List[ContactEvent]
    best_contact: Optional[ContactEvent]
    metrics: Dict[str, float]

    @property
    def description(self) -> str:
        if self.best_contact is None:
            return "未触碰"
        return f"发生触碰，在{self.best_contact.description}"


class TactileContactDetector:
    """
    触觉检测器：四指上下段 + 掌心左中右。

    算法:
    1. 前 baseline_seconds 秒采集初始触觉均值和噪声。
    2. 实时检测每个区域相对动态基线的差值。
    3. 同时看相邻两帧变化量，提高轻触的实时响应。
    4. 检测结束后持续更新动态基线，减少松开后的残留误报。
    """

    PARTS: Tuple[SensorPart, ...] = (
        SensorPart("pinky", "小拇指", "TOUCH_SENSOR_BASE_ADDR_PINKY", "TOUCH_SENSOR_END_ADDR_PINKY", 185),
        SensorPart("ring", "无名指", "TOUCH_SENSOR_BASE_ADDR_RING", "TOUCH_SENSOR_END_ADDR_RING", 185),
        SensorPart("middle", "中指", "TOUCH_SENSOR_BASE_ADDR_MIDDLE", "TOUCH_SENSOR_END_ADDR_MIDDLE", 185),
        SensorPart("index", "食指", "TOUCH_SENSOR_BASE_ADDR_INDEX", "TOUCH_SENSOR_END_ADDR_INDEX", 185),
        SensorPart("palm", "掌心", "TOUCH_SENSOR_BASE_ADDR_PALM", "TOUCH_SENSOR_END_ADDR_PALM", 112),
    )

    def __init__(self, hand, cfg: Optional[TactileDetectorConfig] = None):
        self.hand = hand
        self.cfg = cfg or TactileDetectorConfig()
        self.parts = tuple(part for part in self.PARTS if self.cfg.include_palm or part.key != "palm")
        self.regions = self._build_regions()

        self.baseline_mean: RawFrame = {}
        self.baseline_std: RawFrame = {}
        self.dynamic_baseline: RawFrame = {}
        self.prev_raw: Optional[RawFrame] = None

        self.cell_thresholds: Dict[str, float] = {}
        self.sum_thresholds: Dict[str, float] = {}
        self.frame_thresholds: Dict[str, float] = {}

        self.contact_count = 0
        self.release_count = 0
        self.state = "free"
        self.recover_until = 0.0
        self._last_log_time = 0.0
        self._last_state_desc = "未触碰"

    def _build_regions(self) -> Tuple[SensorRegion, ...]:
        regions: List[SensorRegion] = []
        for part in self.parts:
            if part.key == "palm":
                # 掌心原始数据为 14x8。按实际手掌方向，原始前段对应右侧，后段对应左侧。
                regions.extend(
                    [
                        SensorRegion(part.key, part.name, "right", "右段", slice(0, 40)),
                        SensorRegion(part.key, part.name, "middle", "中段", slice(40, 80)),
                        SensorRegion(part.key, part.name, "left", "左段", slice(80, 112)),
                    ]
                )
            else:
                regions.extend(
                    [
                        SensorRegion(part.key, part.name, "upper", "上段", slice(0, 105)),
                        SensorRegion(part.key, part.name, "lower", "下段", slice(105, 185)),
                    ]
                )
        return tuple(regions)

    def _safe_read(self, part: SensorPart) -> np.ndarray:
        try:
            start_addr = int(getattr(self.hand, part.start_attr))
            end_addr = int(getattr(self.hand, part.end_attr))
            values = self.hand.read_register_range(start_addr, end_addr)
        except Exception as exc:
            print(f"[WARN] 触觉读取失败 {part.name}: {exc}")
            values = []

        arr = np.asarray(list(values) if values is not None else [], dtype=float)
        if arr.size < part.raw_len:
            arr = np.pad(arr, (0, part.raw_len - arr.size), mode="constant")
        return arr[: part.raw_len]

    def read_raw(self) -> RawFrame:
        return {part.key: self._safe_read(part) for part in self.parts}

    def calibrate(self) -> None:
        sample_count = max(1, int(round(self.cfg.baseline_seconds * self.cfg.detect_hz)))
        period = 1.0 / max(self.cfg.detect_hz, 1.0)
        samples: Dict[str, List[np.ndarray]] = {part.key: [] for part in self.parts}

        print(
            f"[INFO] 采集触觉基线 {self.cfg.baseline_seconds:.1f}s "
            f"@ {self.cfg.detect_hz:.1f}Hz，请保持未接触。"
        )
        for i in range(sample_count):
            t0 = time.monotonic()
            raw = self.read_raw()
            for key in samples:
                samples[key].append(raw[key])

            if i == 0 or (i + 1) % max(int(self.cfg.detect_hz), 1) == 0 or i + 1 == sample_count:
                sums = ", ".join(f"{key}={float(np.sum(raw[key])):.1f}" for key in samples)
                print(f"[BASELINE] {i + 1}/{sample_count} {sums}")

            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

        for part in self.parts:
            stack = np.vstack(samples[part.key])
            mean = np.mean(stack, axis=0)
            std = np.std(stack, axis=0)
            self.baseline_mean[part.key] = mean
            self.baseline_std[part.key] = std
            self.dynamic_baseline[part.key] = mean.copy()

        self._build_thresholds(samples)
        self.prev_raw = self.read_raw()
        print("[INFO] 触觉基线完成，区域阈值:")
        for region in self.regions:
            print(
                f"  {region.description}: "
                f"cell_th={self.cell_thresholds[region.full_key]:.1f}, "
                f"sum_th={self.sum_thresholds[region.full_key]:.1f}, "
                f"frame_th={self.frame_thresholds[region.full_key]:.1f}"
            )

    def _build_thresholds(self, samples: Dict[str, List[np.ndarray]]) -> None:
        for region in self.regions:
            stack = np.vstack(samples[region.part_key])
            mean = self.baseline_mean[region.part_key]
            noise_delta = np.abs(stack - mean)[:, region.data_slice]

            cell_noise = np.max(noise_delta, axis=1)
            sum_noise = np.sum(noise_delta, axis=1)
            frame_noise = np.zeros_like(cell_noise)
            if stack.shape[0] > 1:
                frame_delta = np.abs(np.diff(stack, axis=0))[:, region.data_slice]
                frame_noise = np.max(frame_delta, axis=1)

            self.cell_thresholds[region.full_key] = max(
                self.cfg.min_cell_delta,
                float(np.mean(cell_noise) + self.cfg.noise_std_scale * np.std(cell_noise)),
            )
            self.sum_thresholds[region.full_key] = max(
                self.cfg.min_region_sum_delta,
                float(np.mean(sum_noise) + self.cfg.noise_std_scale * np.std(sum_noise)),
            )
            self.frame_thresholds[region.full_key] = max(
                self.cfg.min_frame_delta,
                float(np.mean(frame_noise) + self.cfg.noise_std_scale * np.std(frame_noise)),
            )

    def _ensure_calibrated(self) -> None:
        if not self.dynamic_baseline:
            raise RuntimeError("TactileContactDetector must be calibrated before detect().")

    def _update_dynamic_baseline(self, raw: RawFrame, alpha: float) -> None:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        for key, values in raw.items():
            self.dynamic_baseline[key] = (1.0 - alpha) * self.dynamic_baseline[key] + alpha * values

    def detect(self) -> TactileDetectionResult:
        self._ensure_calibrated()
        raw = self.read_raw()
        contacts: List[ContactEvent] = []
        metrics: Dict[str, float] = {}

        for region in self.regions:
            delta = raw[region.part_key] - self.dynamic_baseline[region.part_key]
            abs_delta = np.abs(delta)
            region_delta = abs_delta[region.data_slice]

            if self.prev_raw is None:
                frame_region_delta = np.zeros_like(region_delta)
            else:
                frame_delta = raw[region.part_key] - self.prev_raw[region.part_key]
                frame_region_delta = np.abs(frame_delta[region.data_slice])

            sum_abs_delta = float(np.sum(region_delta))
            max_abs_delta = float(np.max(region_delta)) if region_delta.size else 0.0
            max_frame_delta = float(np.max(frame_region_delta)) if frame_region_delta.size else 0.0
            local_max_index = int(np.argmax(region_delta)) if region_delta.size else 0
            max_cell_index = local_max_index + int(region.data_slice.start or 0)

            metrics[f"{region.full_key}_sum_abs_delta"] = sum_abs_delta
            metrics[f"{region.full_key}_max_abs_delta"] = max_abs_delta
            metrics[f"{region.full_key}_max_frame_delta"] = max_frame_delta

            triggered_by: List[str] = []
            if sum_abs_delta >= self.sum_thresholds[region.full_key]:
                triggered_by.append("sum")
            if max_abs_delta >= self.cell_thresholds[region.full_key]:
                triggered_by.append("cell")
            if max_frame_delta >= self.frame_thresholds[region.full_key]:
                triggered_by.append("frame")

            if triggered_by:
                contacts.append(
                    ContactEvent(
                        part_key=region.part_key,
                        part_name=region.part_name,
                        region_key=region.region_key,
                        region_name=region.region_name,
                        sum_abs_delta=sum_abs_delta,
                        max_abs_delta=max_abs_delta,
                        max_frame_delta=max_frame_delta,
                        max_cell_index=max_cell_index,
                        triggered_by=tuple(triggered_by),
                    )
                )

        contacts.sort(
            key=lambda item: (item.max_frame_delta, item.max_abs_delta, item.sum_abs_delta),
            reverse=True,
        )
        raw_has_contact = bool(contacts)
        frame_active = any("frame" in contact.triggered_by for contact in contacts)
        now = time.monotonic()

        if self.state == "recover":
            self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_recover)
            if now >= self.recover_until and not frame_active:
                self.state = "free"
                self.release_count = 0
            self.contact_count = 0
            touched = False
            visible_contacts: List[ContactEvent] = []

        elif self.state == "contact":
            # 在触碰事件内，新的相邻帧突变说明仍有动作；信号稳定则进入恢复期。
            if frame_active:
                self.release_count = 0
            else:
                self.release_count += 1

            if self.release_count >= self.cfg.release_consecutive_frames:
                self.state = "recover"
                self.recover_until = now + self.cfg.recovery_seconds
                self.contact_count = 0
                touched = False
                visible_contacts = []
                self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_recover)
            else:
                self.contact_count += 1
                touched = True
                visible_contacts = contacts
                self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_contact)

        elif raw_has_contact:
            self.contact_count += 1
            if self.contact_count >= self.cfg.contact_consecutive_frames:
                self.state = "contact"
                self.release_count = 0
                touched = True
                visible_contacts = contacts
                self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_contact)
            else:
                touched = False
                visible_contacts = []
                self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_free)

        else:
            self.contact_count = 0
            self.release_count = 0
            touched = False
            visible_contacts = []
            self._update_dynamic_baseline(raw, self.cfg.baseline_alpha_free)

        result = TactileDetectionResult(
            touched=touched,
            contact_count=self.contact_count,
            contacts=visible_contacts,
            best_contact=visible_contacts[0] if visible_contacts else None,
            metrics=metrics,
        )

        self.prev_raw = {key: value.copy() for key, value in raw.items()}
        return result

    def should_log(self) -> bool:
        now = time.monotonic()
        if now - self._last_log_time >= 1.0 / max(self.cfg.log_hz, 1e-6):
            self._last_log_time = now
            return True
        return False

    def log_result(self, result: TactileDetectionResult, force: bool = False) -> None:
        state_desc = result.description if result.touched else "未触碰"
        state_changed = state_desc != self._last_state_desc
        if not force and not state_changed and not self.should_log():
            return

        self._last_state_desc = state_desc
        if result.best_contact is None or not result.touched:
            print(f"[TACTILE] 未触碰 confirm={result.contact_count}/{self.cfg.contact_consecutive_frames}")
            return

        contact = result.best_contact
        print(
            "[TACTILE] "
            f"{contact.description}: "
            f"max_delta={contact.max_abs_delta:.1f}, "
            f"frame_delta={contact.max_frame_delta:.1f}, "
            f"sum_delta={contact.sum_abs_delta:.1f}, "
            f"cell={contact.max_cell_index}, "
            f"triggered={list(contact.triggered_by)}, "
            f"confirm={result.contact_count}/{self.cfg.contact_consecutive_frames}"
        )

    def wait_until_touch(self, timeout_sec: Optional[float] = None) -> Optional[TactileDetectionResult]:
        period = 1.0 / max(self.cfg.detect_hz, 1.0)
        start = time.monotonic()
        while True:
            t0 = time.monotonic()
            result = self.detect()
            self.log_result(result, force=result.touched)
            if result.touched:
                print(f"[DETECTED] {result.description}")
                return result
            if timeout_sec is not None and time.monotonic() - start >= timeout_sec:
                return None

            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    def monitor(self, timeout_sec: Optional[float] = None) -> None:
        period = 1.0 / max(self.cfg.detect_hz, 1.0)
        start = time.monotonic()

        print("[INFO] 开始持续触觉检测，Ctrl+C 停止。")
        while True:
            t0 = time.monotonic()
            result = self.detect()
            self.log_result(result)

            if timeout_sec is not None and time.monotonic() - start >= timeout_sec:
                print("[INFO] 持续触觉检测超时退出。")
                return

            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)


# 兼容旧名字：之前的调用不用改。
FourFingerTactileDetector = TactileContactDetector


def build_detector(hand, cfg: Optional[TactileDetectorConfig] = None) -> TactileContactDetector:
    detector = TactileContactDetector(hand, cfg)
    detector.calibrate()
    return detector


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="触觉检测测试")
    parser.add_argument("--ip", default=TactileDetectorConfig.hand_ip, help="Inspire hand IP")
    parser.add_argument("--port", type=int, default=TactileDetectorConfig.hand_port, help="Inspire hand port")
    parser.add_argument("--timeout", type=float, default=None, help="检测超时时间，单位 s")
    parser.add_argument("--no-palm", action="store_true", help="不检测掌心，只检测四指")
    parser.add_argument("--stop-on-touch", action="store_true", help="检测到触碰后立即退出。默认持续检测。")
    parser.add_argument("--cell-th", type=float, default=TactileDetectorConfig.min_cell_delta, help="最小单点差值阈值")
    parser.add_argument("--sum-th", type=float, default=TactileDetectorConfig.min_region_sum_delta, help="最小区域总差值阈值")
    parser.add_argument("--frame-th", type=float, default=TactileDetectorConfig.min_frame_delta, help="最小相邻帧差值阈值")
    parser.add_argument(
        "--release-frames",
        type=int,
        default=TactileDetectorConfig.release_consecutive_frames,
        help="触碰后连续多少帧相邻帧稳定才进入恢复期",
    )
    parser.add_argument(
        "--recovery",
        type=float,
        default=TactileDetectorConfig.recovery_seconds,
        help="触碰释放后的快速基线恢复时间，单位 s",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    import sys

    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    from inspire_4th_hand_vis import RH56DFTP_hand

    hand = RH56DFTP_hand(args.ip, args.port, is_connect=True)
    try:
        cfg = TactileDetectorConfig(
            hand_ip=args.ip,
            hand_port=args.port,
            include_palm=not args.no_palm,
            min_cell_delta=args.cell_th,
            min_region_sum_delta=args.sum_th,
            min_frame_delta=args.frame_th,
            release_consecutive_frames=args.release_frames,
            recovery_seconds=args.recovery,
        )
        detector = build_detector(hand, cfg)
        if args.stop_on_touch:
            result = detector.wait_until_touch(timeout_sec=args.timeout)
            if result is None:
                print("[INFO] 未检测到触碰，超时退出。")
        else:
            detector.monitor(timeout_sec=args.timeout)
    except KeyboardInterrupt:
        print("\n[INFO] 用户停止触觉检测。")
    finally:
        try:
            hand.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
