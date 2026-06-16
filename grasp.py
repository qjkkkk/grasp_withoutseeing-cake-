#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from contact_geometry import ContactGeometry2D, ContactGeometryConfig
from particle_filter_2d import ObjectRectangle, ParticleFilter2D, ParticleFilterConfig, ParticleFilterVisualizer
from pos_text import (
    AppConfig as MotionConfig,
    build_probe_points,
    build_snake_table_points,
    countdown_before_execute,
    get_robot_pos_from_table,
    validate_table_point,
)
from tactile_contact_detector import TactileContactDetector, TactileDetectorConfig, TactileDetectionResult


TablePoint = Tuple[float, float, float]


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUPERMARKET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SCRIPTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))


@dataclass(frozen=True)
class TargetObjectSpec:
    choice: str
    name: str
    slug: str
    length: float
    width: float


TARGET_OBJECTS: Dict[str, TargetObjectSpec] = {
    "1": TargetObjectSpec("1", "苏打饼干", "soda_biscuit", 0.12, 0.08),
    "2": TargetObjectSpec("2", "奥利奥", "oreo", 0.21, 0.055),
}


class MotionCommandError(RuntimeError):
    pass


@dataclass
class ExperimentConfig:
    execute: bool = False
    show_visual: bool = True

    step: float = 0.02
    move_speed: int = 40
    wait_sec: float = 0.15
    countdown_sec: int = 5

    touch_sample_seconds: float = 0.35
    recovery_timeout_sec: float = 2.6
    skip_failed_down_probe: bool = True

    initial_hand_pause_sec: float = 1.0

    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    hand_ip: str = "192.168.1.21"
    hand_port: int = 6000
    tactile_cell_th: float = 18.0
    tactile_sum_th: float = 70.0
    tactile_frame_th: float = 25.0
    tactile_release_frames: int = 4
    tactile_recovery_sec: float = 2.0
    particle_grid_step: float = 0.005
    particle_padding_x: float = 0.04
    particle_padding_z: float = 0.04

    object_choice: str = "1"
    object_name: str = "苏打饼干"
    object_slug: str = "soda_biscuit"
    object_length: float = 0.12
    object_width: float = 0.08
    object_top_k: int = 30
    enable_grasp: bool = True
    grasp_on_motion_error: bool = False
    grasp_down: float = 0.01
    grasp_lift: float = 0.10
    grasp_pause_sec: float = 4.0
    grasp_slow_speed: int = 80
    wait_window: bool = True
    final_pause_sec: float = 2.0
    save_dir: str = os.path.join(os.path.dirname(__file__), "data")


def make_motion_config(cfg: ExperimentConfig) -> MotionConfig:
    return MotionConfig(
        step=cfg.step,
        rx=cfg.rx,
        ry=cfg.ry,
        rz=cfg.rz,
        move_speed=cfg.move_speed,
        wait_sec=cfg.wait_sec,
        countdown_sec=cfg.countdown_sec,
    )


def make_tactile_config(cfg: ExperimentConfig) -> TactileDetectorConfig:
    # 对应命令: tactile_contact_detector.py --frame-th 25 --release-frames 4 --recovery 2.0
    return TactileDetectorConfig(
        hand_ip=cfg.hand_ip,
        hand_port=cfg.hand_port,
        min_cell_delta=cfg.tactile_cell_th,
        min_region_sum_delta=cfg.tactile_sum_th,
        min_frame_delta=cfg.tactile_frame_th,
        release_consecutive_frames=cfg.tactile_release_frames,
        recovery_seconds=cfg.tactile_recovery_sec,
    )


def select_target_object(choice: Optional[str]) -> TargetObjectSpec:
    if choice is not None:
        normalized = choice.strip()
        if normalized not in TARGET_OBJECTS:
            raise ValueError("object choice must be 1 or 2")
        return TARGET_OBJECTS[normalized]

    print("[ITEM] 请选择本次需要检测的物品:")
    print("  1. 苏打饼干  长 0.120m, 短 0.080m")
    print("  2. 奥利奥    长 0.210m, 短 0.055m")
    while True:
        selected = input("请输入 1 或 2: ").strip()
        if selected in TARGET_OBJECTS:
            return TARGET_OBJECTS[selected]
        print("[WARN] 输入无效，请输入 1 或 2。")


def log_target_object(cfg: ExperimentConfig) -> None:
    print(
        "[ITEM] 本次检测物品: "
        f"{cfg.object_name} (choice={cfg.object_choice}, "
        f"length={cfg.object_length:.3f}m, width={cfg.object_width:.3f}m)"
    )


def move_table_point(
    robot,
    table_point: TablePoint,
    motion_cfg: MotionConfig,
    *,
    validate_range: bool = True,
) -> None:
    if validate_range:
        validate_table_point(table_point, motion_cfg)
    x, y, z = table_point
    pos = get_robot_pos_from_table(x, y, z, motion_cfg.rx, motion_cfg.ry, motion_cfg.rz)
    print(f"[MOVE] table=({x:.3f}, {y:.3f}, {z:.3f}) robot={[round(v, 4) for v in pos]}")
    try:
        robot.movej_p(pos, v=motion_cfg.move_speed, r=0, connect=0, block=1)
    except SystemExit as exc:
        raise MotionCommandError(
            f"movej_p failed at table=({x:.3f}, {y:.3f}, {z:.3f}), "
            f"robot={[round(v, 4) for v in pos]}"
        ) from exc
    if motion_cfg.wait_sec > 0:
        time.sleep(motion_cfg.wait_sec)


def poll_touch(
    detector: TactileContactDetector,
    duration_sec: float,
) -> Tuple[bool, Optional[TactileDetectionResult]]:
    period = 1.0 / max(detector.cfg.detect_hz, 1.0)
    end_time = time.monotonic() + max(duration_sec, period)
    best_result: Optional[TactileDetectionResult] = None
    touched = False

    while time.monotonic() < end_time:
        t0 = time.monotonic()
        result = detector.detect()
        detector.log_result(result, force=result.touched)
        if result.touched:
            touched = True
            best_result = result
        elapsed = time.monotonic() - t0
        if elapsed < period:
            time.sleep(period - elapsed)

    return touched, best_result


def recover_tactile(detector: TactileContactDetector, timeout_sec: float) -> None:
    period = 1.0 / max(detector.cfg.detect_hz, 1.0)
    end_time = time.monotonic() + timeout_sec
    while time.monotonic() < end_time:
        t0 = time.monotonic()
        result = detector.detect()
        detector.log_result(result)
        if detector.state == "free" and not result.touched:
            return
        elapsed = time.monotonic() - t0
        if elapsed < period:
            time.sleep(period - elapsed)


def update_particles_from_probe(
    pf: ParticleFilter2D,
    geometry: ContactGeometry2D,
    ee_xy: Tuple[float, float],
    touched: bool,
    result: Optional[TactileDetectionResult],
) -> Tuple[float, float]:
    if touched:
        contact_xy = geometry.contact_point_from_detection(ee_xy, result)
        pf.update(contact_xy, touched=True)
        return contact_xy

    contact_xy = ee_xy
    for possible_contact_xy in geometry.all_contact_points_for_probe(ee_xy):
        pf.update(possible_contact_xy, touched=False)
    return contact_xy


def run_dry_preview(
    scan_points: Sequence[TablePoint],
    pf: ParticleFilter2D,
    visual: ParticleFilterVisualizer,
    geometry: ContactGeometry2D,
) -> None:
    print(f"[DRY] scan points: {len(scan_points)}")
    for i, (x, _y, z) in enumerate(scan_points):
        touched = False
        contact_xy = update_particles_from_probe(pf, geometry, (x, z), touched=touched, result=None)
        visual.update(contact_xy, touched=touched)
        if i < 10 or i == len(scan_points) - 1:
            best_point, best_prob = pf.best()
            print(
                f"[DRY] {i + 1}/{len(scan_points)} ee=({x:.3f},{z:.3f}) "
                f"touched={touched} best=({best_point[0]:.3f},{best_point[1]:.3f}) p={best_prob:.4f}"
            )
    print("[DRY] 预览完成。加 --execute 才会连接机械臂和灵巧手。")


def finalize_object_estimate(
    pf: ParticleFilter2D,
    visual: ParticleFilterVisualizer,
    cfg: ExperimentConfig,
) -> ObjectRectangle:
    rectangle = pf.estimate_object_rectangle(
        length=cfg.object_length,
        width=cfg.object_width,
        top_k=cfg.object_top_k,
    )
    visual.draw_object_rectangle(rectangle, label=cfg.object_slug)
    best_point, best_prob = pf.best()
    print(
        f"[OBJECT] {cfg.object_name} rectangle "
        f"center=({rectangle.center[0]:.3f}, {rectangle.center[1]:.3f}), "
        f"x=[{rectangle.x_min:.3f}, {rectangle.x_min + rectangle.width:.3f}], "
        f"y/z=[{rectangle.y_min:.3f}, {rectangle.y_min + rectangle.height:.3f}], "
        f"best_particle=({best_point[0]:.3f}, {best_point[1]:.3f}), "
        f"best_p={best_prob:.4f}"
    )
    os.makedirs(cfg.save_dir, exist_ok=True)
    save_path = os.path.join(
        cfg.save_dir,
        f"particle_{cfg.object_slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
    )
    saved = visual.save_figure(save_path)
    if saved is not None:
        print(f"[SAVE] 粒子概率图已保存: {saved}")
    meta_path = os.path.join(cfg.save_dir, "latest_object_rectangle.json")
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "object_choice": cfg.object_choice,
        "object_name": cfg.object_name,
        "object_slug": cfg.object_slug,
        "object_length": cfg.object_length,
        "object_width": cfg.object_width,
        "center": [rectangle.center[0], rectangle.center[1]],
        "x_min": rectangle.x_min,
        "x_max": rectangle.x_min + rectangle.width,
        "z_min": rectangle.y_min,
        "z_max": rectangle.y_min + rectangle.height,
        "width": rectangle.width,
        "height": rectangle.height,
        "best_particle": [best_point[0], best_point[1]],
        "best_probability": best_prob,
        "figure_path": saved,
    }
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    legacy_meta_path = os.path.join(cfg.save_dir, "latest_biscuit_rectangle.json")
    with open(legacy_meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    print(f"[SAVE] 目标物体矩形中心已保存: {meta_path}")
    return rectangle


def set_hand_forces(hand, forces: Sequence[int]) -> None:
    if hasattr(hand, "set_forces"):
        hand.set_forces(list(forces))
        return
    if hasattr(hand, "write6"):
        hand.write6("forceSet", list(forces))
        return
    raise AttributeError("hand controller has neither set_forces() nor write6('forceSet', ...)")


def set_hand_angles(hand, angles: Sequence[int]) -> None:
    if hasattr(hand, "set_angles"):
        hand.set_angles(list(angles))
        return
    if hasattr(hand, "write6"):
        hand.write6("angleSet", list(angles))
        return
    raise AttributeError("hand controller has neither set_angles() nor write6('angleSet', ...)")


def set_hand_speeds(hand, speeds: Sequence[int]) -> None:
    if hasattr(hand, "set_speeds"):
        hand.set_speeds(list(speeds))
        return
    if hasattr(hand, "write6"):
        hand.write6("speedSet", list(speeds))
        return
    raise AttributeError("hand controller has neither set_speeds() nor write6('speedSet', ...)")


def warn_if_grasp_outside_scan(center_x: float, center_z: float, motion_cfg: MotionConfig) -> None:
    outside = not (
        motion_cfg.x_min - 1e-9 <= center_x <= motion_cfg.x_max + 1e-9
        and motion_cfg.z_min - 1e-9 <= center_z <= motion_cfg.z_max + 1e-9
    )
    if outside:
        print(
            "[WARN] 目标中心超出原始末端扫描范围，仍按估计中心执行坐标变换: "
            f"center=({center_x:.3f}, {center_z:.3f}), "
            f"scan_x=[{motion_cfg.x_min:.3f},{motion_cfg.x_max:.3f}], "
            f"scan_z=[{motion_cfg.z_min:.3f},{motion_cfg.z_max:.3f}]"
        )


def grasp_biscuit_from_rectangle(
    robot,
    hand,
    rectangle: ObjectRectangle,
    motion_cfg: MotionConfig,
    cfg: ExperimentConfig,
) -> None:
    center_x, center_z = rectangle.center
    safe_point = (center_x, motion_cfg.y_safe, center_z)
    down_point = (center_x, motion_cfg.y_safe - cfg.grasp_down, center_z)
    lift_point = (center_x, down_point[1] + cfg.grasp_lift, center_z)

    warn_if_grasp_outside_scan(center_x, center_z, motion_cfg)
    print(
        f"[GRASP] {cfg.object_name}中心工作台坐标 "
        f"({center_x:.3f}, {motion_cfg.y_safe:.3f}, {center_z:.3f}); "
        f"下降 {cfg.grasp_down:.3f}m，闭合后上抬 {cfg.grasp_lift:.3f}m。"
    )

    move_table_point(robot, safe_point, motion_cfg, validate_range=False)
    move_table_point(robot, down_point, motion_cfg, validate_range=False)

    set_hand_forces(hand, [1000, 1000, 1000, 1000, 1000, 1000])
    set_hand_speeds(hand, [1000, 1000, 1000, 1000, 1000, 1000])
    set_hand_angles(hand, [1000, 1000, 1000, 1000, 1000, 200])
    time.sleep(cfg.grasp_pause_sec)
    set_hand_speeds(hand, [cfg.grasp_slow_speed] * 6)
    set_hand_angles(hand, [400, 400, 400, 400, 400, 200])
    print(f"[GRASP] 手指已闭合，等待 {cfg.grasp_pause_sec:.1f}s 抓稳后再上抬。")
    time.sleep(cfg.grasp_pause_sec)

    move_table_point(robot, lift_point, motion_cfg, validate_range=False)
    print("[GRASP] 抓取动作完成，已上抬 0.10m，程序将结束。")


def initialize_hand_for_scan(hand, cfg: ExperimentConfig) -> None:
    print("[HAND] 设置灵巧手初始状态: [1000, 1000, 1000, 1000, 1000, 1000]")
    set_hand_angles(hand, [1000, 1000, 1000, 1000, 1000, 1000])
    if cfg.initial_hand_pause_sec > 0:
        time.sleep(cfg.initial_hand_pause_sec)


def run_experiment(cfg: ExperimentConfig) -> None:
    log_target_object(cfg)
    motion_cfg = make_motion_config(cfg)
    scan_points = build_snake_table_points(
        x_min=motion_cfg.x_min,
        x_max=motion_cfg.x_max,
        z_min=motion_cfg.z_min,
        z_max=motion_cfg.z_max,
        y=motion_cfg.y_safe,
        step=motion_cfg.step,
    )
    geometry = ContactGeometry2D(
        ContactGeometryConfig(
            ee_x_min=motion_cfg.x_min,
            ee_x_max=motion_cfg.x_max,
            ee_z_min=motion_cfg.z_min,
            ee_z_max=motion_cfg.z_max,
            particle_padding_x=cfg.particle_padding_x,
            particle_padding_z=cfg.particle_padding_z,
        )
    )
    particle_x_min, particle_x_max, particle_z_min, particle_z_max = geometry.particle_bounds()

    pf = ParticleFilter2D(
        ParticleFilterConfig(
            x_min=particle_x_min,
            x_max=particle_x_max,
            y_min=particle_z_min,
            y_max=particle_z_max,
            grid_step=cfg.particle_grid_step,
        )
    )
    visual = ParticleFilterVisualizer(pf, enabled=cfg.show_visual)
    visual.update()

    if not cfg.execute:
        run_dry_preview(scan_points, pf, visual, geometry)
        finalize_object_estimate(pf, visual, cfg)
        if cfg.final_pause_sec > 0:
            print(f"[INFO] {cfg.object_name}矩形已绘制并保存，暂停 {cfg.final_pause_sec:.1f}s 后继续。")
            time.sleep(cfg.final_pause_sec)
        if cfg.wait_window:
            visual.show_blocking()
        else:
            visual.pause(2.0)
        return

    for path in (SUPERMARKET_DIR, SCRIPTS_DIR):
        if path not in sys.path:
            sys.path.append(path)
    from inspire_4th_hand_vis import RH56DFTP_hand
    from realman_robot_control import RobotArmController

    countdown_before_execute(motion_cfg.countdown_sec)
    hand = None
    robot = None
    detector = None
    should_show_window = cfg.wait_window and cfg.show_visual
    scan_completed = False
    skipped_down_probes = 0

    try:
        hand = RH56DFTP_hand(cfg.hand_ip, cfg.hand_port, is_connect=True)
        initialize_hand_for_scan(hand, cfg)
        robot = RobotArmController(motion_cfg.arm_ip, motion_cfg.arm_port, motion_cfg.arm_level)
        detector = TactileContactDetector(hand, make_tactile_config(cfg))
        detector.calibrate()

        for i, point in enumerate(scan_points):
            x, _safe_y, z = point
            safe_point, down_point, up_point = build_probe_points(point, motion_cfg)

            print(f"[PROBE] {i + 1}/{len(scan_points)} workbench=({x:.3f}, {z:.3f})")
            move_table_point(robot, safe_point, motion_cfg)
            try:
                move_table_point(robot, down_point, motion_cfg)
            except MotionCommandError as exc:
                if not cfg.skip_failed_down_probe:
                    raise
                skipped_down_probes += 1
                print(f"[WARN] 下探运动失败，跳过该点触觉采样并继续: {exc}")
                print("[TOUCH] 跳过采样")
                visual.update((x, z), touched=False)
                continue

            touched, result = poll_touch(detector, cfg.touch_sample_seconds)
            if touched and result is not None:
                contact_xy = geometry.contact_point_from_detection((x, z), result)
                print(f"[TOUCH] {result.description} -> contact=({contact_xy[0]:.3f}, {contact_xy[1]:.3f})")
            else:
                print("[TOUCH] 未触碰")

            contact_xy = update_particles_from_probe(pf, geometry, (x, z), touched=touched, result=result)
            visual.update(contact_xy, touched=touched)

            best_point, best_prob = pf.best()
            estimate = pf.estimate()
            print(
                f"[PF] best=({best_point[0]:.3f}, {best_point[1]:.3f}) p={best_prob:.4f}, "
                f"mean=({estimate[0]:.3f}, {estimate[1]:.3f})"
            )

            move_table_point(robot, up_point, motion_cfg)
            recover_tactile(detector, cfg.recovery_timeout_sec)

        scan_completed = True
        if skipped_down_probes > 0:
            print(f"[DONE] 实验完成，跳过下探采样点 {skipped_down_probes} 个。")
        else:
            print("[DONE] 实验完成。")
    except MotionCommandError as exc:
        print(f"[ERROR] {exc}")
        print("[INFO] 运动异常结束，仍会保存当前粒子概率图。")
    finally:
        rectangle = finalize_object_estimate(pf, visual, cfg)
        if cfg.final_pause_sec > 0:
            print(f"[INFO] {cfg.object_name}矩形已绘制并保存，暂停 {cfg.final_pause_sec:.1f}s 后继续。")
            time.sleep(cfg.final_pause_sec)

        if cfg.execute and cfg.enable_grasp:
            can_grasp = scan_completed or cfg.grasp_on_motion_error
            if can_grasp and robot is not None and hand is not None:
                if not scan_completed:
                    print("[WARN] 扫描未完整完成，但 --grasp-on-fail 已启用，将根据当前矩形估计继续抓取。")
                try:
                    grasp_biscuit_from_rectangle(robot, hand, rectangle, motion_cfg, cfg)
                except MotionCommandError as exc:
                    print(f"[ERROR] 抓取阶段机械臂运动失败: {exc}")
                except Exception as exc:
                    print(f"[ERROR] 抓取阶段失败: {exc}")
            else:
                print("[INFO] 扫描未完整完成，跳过抓取动作。需要强制抓取可加 --grasp-on-fail。")

        try:
            if hand is not None:
                hand.disconnect()
        except Exception:
            pass
        try:
            if robot is not None:
                robot.disconnect()
        except Exception:
            pass
        if should_show_window:
            visual.show_blocking()
        elif cfg.show_visual:
            visual.pause(5.0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="无视觉触觉粒子滤波抓取实验")
    parser.add_argument("--object-choice", choices=sorted(TARGET_OBJECTS), default=None, help="检测物品: 1=苏打饼干, 2=奥利奥；不填则启动时交互选择")
    parser.add_argument("--execute", action="store_true", help="实际连接机械臂和灵巧手执行实验")
    parser.add_argument("--no-vis", action="store_true", help="关闭实时可视化")
    parser.add_argument("--step", type=float, default=ExperimentConfig.step, help="蛇形扫描步长，单位 m")
    parser.add_argument("--speed", type=int, default=ExperimentConfig.move_speed, help="机械臂 movej_p 速度")
    parser.add_argument("--wait", type=float, default=ExperimentConfig.wait_sec, help="每次 movej_p 后等待时间，单位 s")
    parser.add_argument("--countdown", type=int, default=ExperimentConfig.countdown_sec, help="执行前倒计时秒数")
    parser.add_argument("--initial-hand-pause", type=float, default=ExperimentConfig.initial_hand_pause_sec, help="设置灵巧手初始状态后的等待时间，单位 s")
    parser.add_argument("--rz", type=float, default=ExperimentConfig.rz, help="末端 rz，单位 rad")
    parser.add_argument("--touch-window", type=float, default=ExperimentConfig.touch_sample_seconds, help="每次下探后的触觉采样时长，单位 s")
    parser.add_argument("--recovery-timeout", type=float, default=ExperimentConfig.recovery_timeout_sec, help="每次抬起后的触觉恢复等待上限，单位 s")
    parser.add_argument("--abort-on-down-fail", action="store_true", help="下探运动失败时立即中止；默认跳过该点并继续")
    parser.add_argument("--cell-th", type=float, default=ExperimentConfig.tactile_cell_th, help="触觉最小单点差值阈值")
    parser.add_argument("--sum-th", type=float, default=ExperimentConfig.tactile_sum_th, help="触觉最小区域总差值阈值")
    parser.add_argument("--frame-th", type=float, default=ExperimentConfig.tactile_frame_th, help="触觉最小相邻帧差值阈值")
    parser.add_argument("--release-frames", type=int, default=ExperimentConfig.tactile_release_frames, help="触碰后连续多少帧稳定才释放")
    parser.add_argument("--recovery", type=float, default=ExperimentConfig.tactile_recovery_sec, help="触觉恢复期，单位 s")
    parser.add_argument("--particle-step", type=float, default=ExperimentConfig.particle_grid_step, help="粒子网格步长，单位 m")
    parser.add_argument("--particle-padding-x", type=float, default=ExperimentConfig.particle_padding_x, help="末端/手几何范围外额外扩展的粒子 x 范围，单位 m")
    parser.add_argument("--particle-padding-z", type=float, default=ExperimentConfig.particle_padding_z, help="末端/手几何范围外额外扩展的粒子 z 范围，单位 m")
    parser.add_argument("--object-length", type=float, default=None, help="覆盖所选物品长边，单位 m")
    parser.add_argument("--object-width", type=float, default=None, help="覆盖所选物品短边，单位 m")
    parser.add_argument("--object-top-k", type=int, default=ExperimentConfig.object_top_k, help="用于估计矩形的最高概率粒子数")
    parser.add_argument("--no-grasp", action="store_true", help="只做标定、画矩形和保存图片，不执行抓取")
    parser.add_argument("--grasp-on-fail", action="store_true", help="即使扫描阶段出现运动失败，也根据当前矩形估计继续抓取")
    parser.add_argument("--grasp-down", type=float, default=ExperimentConfig.grasp_down, help="抓取时末端下降距离，单位 m")
    parser.add_argument("--grasp-lift", type=float, default=ExperimentConfig.grasp_lift, help="抓取闭合后末端上抬距离，单位 m")
    parser.add_argument("--grasp-pause", type=float, default=ExperimentConfig.grasp_pause_sec, help="抓取手指动作间隔，单位 s")
    parser.add_argument("--grasp-slow-speed", type=int, default=ExperimentConfig.grasp_slow_speed, help="第二次闭合手指时的灵巧手速度，0~1000")
    parser.add_argument("--no-wait-window", action="store_true", help="结束后不阻塞保留可视化窗口")
    parser.add_argument("--final-pause", type=float, default=ExperimentConfig.final_pause_sec, help="绘制并保存饼干矩形后的暂停时间，单位 s")
    parser.add_argument("--save-dir", default=ExperimentConfig.save_dir, help="粒子概率图保存目录")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    target = select_target_object(args.object_choice)
    object_length = args.object_length if args.object_length is not None else target.length
    object_width = args.object_width if args.object_width is not None else target.width
    cfg = ExperimentConfig(
        execute=args.execute,
        show_visual=not args.no_vis,
        step=args.step,
        move_speed=args.speed,
        wait_sec=args.wait,
        countdown_sec=args.countdown,
        initial_hand_pause_sec=args.initial_hand_pause,
        rz=args.rz,
        touch_sample_seconds=args.touch_window,
        recovery_timeout_sec=args.recovery_timeout,
        skip_failed_down_probe=not args.abort_on_down_fail,
        tactile_cell_th=args.cell_th,
        tactile_sum_th=args.sum_th,
        tactile_frame_th=args.frame_th,
        tactile_release_frames=args.release_frames,
        tactile_recovery_sec=args.recovery,
        particle_grid_step=args.particle_step,
        particle_padding_x=args.particle_padding_x,
        particle_padding_z=args.particle_padding_z,
        object_choice=target.choice,
        object_name=target.name,
        object_slug=target.slug,
        object_length=object_length,
        object_width=object_width,
        object_top_k=args.object_top_k,
        enable_grasp=not args.no_grasp,
        grasp_on_motion_error=args.grasp_on_fail,
        grasp_down=args.grasp_down,
        grasp_lift=args.grasp_lift,
        grasp_pause_sec=args.grasp_pause,
        grasp_slow_speed=args.grasp_slow_speed,
        wait_window=not args.no_wait_window,
        final_pause_sec=args.final_pause,
        save_dir=args.save_dir,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
