#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import grasp as grasp_exp
from contact_geometry import ContactGeometry2D, ContactGeometryConfig
from particle_filter_2d import ObjectRectangle, ParticleFilter2D, ParticleFilterConfig, ParticleFilterVisualizer
from pos_text import build_probe_points, build_snake_table_points, countdown_before_execute
from tactile_contact_detector import TactileContactDetector


TablePoint = Tuple[float, float, float]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUPERMARKET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SCRIPTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))


@dataclass
class AutoExperimentConfig(grasp_exp.ExperimentConfig):
    auto_top_k: int = 80
    auto_confidence_margin: float = 0.035
    force_object_choice: Optional[str] = None


@dataclass
class CandidateEstimate:
    target: grasp_exp.TargetObjectSpec
    rectangle: ObjectRectangle
    score: float
    coverage: float
    top_coverage: float
    enrichment_score: float
    shape_score: float
    containment_score: float
    observed_span_x: float
    observed_span_z: float
    observed_ratio: float

    def to_json(self) -> Dict[str, object]:
        return {
            "choice": self.target.choice,
            "name": self.target.name,
            "slug": self.target.slug,
            "length": self.target.length,
            "width": self.target.width,
            "score": self.score,
            "coverage": self.coverage,
            "top_coverage": self.top_coverage,
            "enrichment_score": self.enrichment_score,
            "shape_score": self.shape_score,
            "containment_score": self.containment_score,
            "observed_span_x": self.observed_span_x,
            "observed_span_z": self.observed_span_z,
            "observed_ratio": self.observed_ratio,
            "center": [self.rectangle.center[0], self.rectangle.center[1]],
        }


def _normalized(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), 0.0)
    total = float(np.sum(values))
    if total <= 1e-12:
        return np.full_like(values, 1.0 / max(len(values), 1), dtype=float)
    return values / total


def _combined_particle_score(pf: ParticleFilter2D) -> np.ndarray:
    prob = _normalized(pf.prob)
    if float(np.max(pf.touch_heat)) <= 1e-12:
        return prob
    heat = _normalized(pf.touch_heat)
    return _normalized(0.65 * prob + 0.35 * heat)


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    values = np.asarray(values, dtype=float)
    weights = _normalized(weights)
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    return float(np.interp(percentile / 100.0, cumulative, sorted_values))


def _top_indices(weights: np.ndarray, count: int) -> np.ndarray:
    count = max(1, min(int(count), len(weights)))
    return np.argsort(weights)[-count:][::-1]


def _rectangle_mask(pf: ParticleFilter2D, center: Tuple[float, float], length: float, width: float) -> np.ndarray:
    half_length = length / 2.0
    half_width = width / 2.0
    return (
        (np.abs(pf.positions[:, 0] - center[0]) <= half_length + 1e-9)
        & (np.abs(pf.positions[:, 1] - center[1]) <= half_width + 1e-9)
    )


def _estimate_rectangle_from_score(
    pf: ParticleFilter2D,
    score: np.ndarray,
    length: float,
    width: float,
    top_k: int,
) -> ObjectRectangle:
    x_min_bound, x_max_bound = pf.cfg.x_min, pf.cfg.x_max
    y_min_bound, y_max_bound = pf.cfg.y_min, pf.cfg.y_max
    half_length = length / 2.0
    half_width = width / 2.0

    candidate_centers = pf.positions.copy()
    candidate_centers[:, 0] = np.clip(candidate_centers[:, 0], x_min_bound + half_length, x_max_bound - half_length)
    candidate_centers[:, 1] = np.clip(candidate_centers[:, 1], y_min_bound + half_width, y_max_bound - half_width)

    best_center = candidate_centers[0]
    best_score = -1.0
    for center in candidate_centers:
        inside = _rectangle_mask(pf, (float(center[0]), float(center[1])), length, width)
        window_score = float(np.sum(score[inside]))
        if window_score > best_score:
            best_score = window_score
            best_center = center

    center = np.asarray(best_center, dtype=float)
    center[0] = np.clip(center[0], x_min_bound + half_length, x_max_bound - half_length)
    center[1] = np.clip(center[1], y_min_bound + half_width, y_max_bound - half_width)
    selected_mask = _rectangle_mask(pf, (float(center[0]), float(center[1])), length, width)
    selected_points = pf.positions[selected_mask]
    selected_probs = score[selected_mask]
    if len(selected_points) > top_k:
        idx = np.argsort(selected_probs)[-top_k:][::-1]
        selected_points = selected_points[idx]
        selected_probs = selected_probs[idx]
    selected_probs = _normalized(selected_probs)

    return ObjectRectangle(
        center=(float(center[0]), float(center[1])),
        x_min=float(center[0] - half_length),
        y_min=float(center[1] - half_width),
        width=float(length),
        height=float(width),
        selected_points=selected_points,
        selected_probs=selected_probs,
    )


def _shape_scores_from_top_particles(
    pf: ParticleFilter2D,
    target: grasp_exp.TargetObjectSpec,
    top_k: int,
) -> Tuple[float, float, float, float, float]:
    top_idx = _top_indices(pf.prob, top_k)
    top_points = pf.positions[top_idx]
    top_weights = _normalized(pf.prob[top_idx])

    x_low = _weighted_percentile(top_points[:, 0], top_weights, 7.5)
    x_high = _weighted_percentile(top_points[:, 0], top_weights, 92.5)
    z_low = _weighted_percentile(top_points[:, 1], top_weights, 7.5)
    z_high = _weighted_percentile(top_points[:, 1], top_weights, 92.5)
    span_x = max(0.0, x_high - x_low)
    span_z = max(0.0, z_high - z_low)
    grid = max(float(pf.cfg.grid_step), 1e-6)

    observed_ratio = (span_x + grid) / (span_z + grid)
    target_ratio = target.length / target.width
    ratio_error = abs(float(np.log(observed_ratio / target_ratio)))
    shape_score = float(np.exp(-0.5 * (ratio_error / 0.65) ** 2))

    margin = 2.0 * grid
    overflow_x = max(0.0, span_x - target.length - margin) / max(target.length, grid)
    overflow_z = max(0.0, span_z - target.width - margin) / max(target.width, grid)
    containment_score = float(np.exp(-6.0 * (overflow_x * overflow_x + overflow_z * overflow_z)))
    return span_x, span_z, observed_ratio, shape_score, containment_score


def evaluate_candidate(
    pf: ParticleFilter2D,
    target: grasp_exp.TargetObjectSpec,
    cfg: AutoExperimentConfig,
) -> CandidateEstimate:
    score = _combined_particle_score(pf)
    rectangle = _estimate_rectangle_from_score(
        pf,
        score,
        length=target.length,
        width=target.width,
        top_k=cfg.object_top_k,
    )
    inside = _rectangle_mask(pf, rectangle.center, target.length, target.width)

    coverage = float(np.sum(score[inside]))
    area_fraction = max(float(np.mean(inside)), 1.0 / max(len(inside), 1))
    enrichment = coverage / area_fraction
    enrichment_score = float(min(1.0, np.log1p(enrichment) / np.log1p(8.0)))

    top_idx = _top_indices(pf.prob, cfg.auto_top_k)
    top_weights = pf.prob[top_idx]
    top_coverage = float(np.sum(top_weights[inside[top_idx]]) / max(float(np.sum(top_weights)), 1e-12))

    span_x, span_z, observed_ratio, shape_score, containment_score = _shape_scores_from_top_particles(
        pf,
        target,
        cfg.auto_top_k,
    )

    final_score = (
        0.42 * coverage
        + 0.28 * top_coverage
        + 0.16 * enrichment_score
        + 0.09 * shape_score
        + 0.05 * containment_score
    )

    return CandidateEstimate(
        target=target,
        rectangle=rectangle,
        score=float(final_score),
        coverage=coverage,
        top_coverage=top_coverage,
        enrichment_score=enrichment_score,
        shape_score=shape_score,
        containment_score=containment_score,
        observed_span_x=span_x,
        observed_span_z=span_z,
        observed_ratio=observed_ratio,
    )


def choose_auto_object(
    pf: ParticleFilter2D,
    cfg: AutoExperimentConfig,
) -> Tuple[CandidateEstimate, List[CandidateEstimate], float]:
    candidates = [
        evaluate_candidate(pf, target, cfg)
        for target in grasp_exp.TARGET_OBJECTS.values()
    ]
    candidates.sort(key=lambda item: item.score, reverse=True)

    if cfg.force_object_choice is not None:
        forced = grasp_exp.TARGET_OBJECTS[cfg.force_object_choice]
        for candidate in candidates:
            if candidate.target.choice == forced.choice:
                return candidate, candidates, 1.0

    margin = candidates[0].score - candidates[1].score if len(candidates) > 1 else candidates[0].score
    return candidates[0], candidates, float(margin)


def _apply_target_to_config(cfg: AutoExperimentConfig, target: grasp_exp.TargetObjectSpec) -> None:
    cfg.object_choice = target.choice
    cfg.object_name = target.name
    cfg.object_slug = target.slug
    cfg.object_length = target.length
    cfg.object_width = target.width


def finalize_auto_object_estimate(
    pf: ParticleFilter2D,
    visual: ParticleFilterVisualizer,
    cfg: AutoExperimentConfig,
) -> ObjectRectangle:
    selected, candidates, margin = choose_auto_object(pf, cfg)
    _apply_target_to_config(cfg, selected.target)

    for candidate in candidates:
        print(
            f"[AUTO] {candidate.target.name}: score={candidate.score:.4f}, "
            f"coverage={candidate.coverage:.3f}, top={candidate.top_coverage:.3f}, "
            f"shape={candidate.shape_score:.3f}, contain={candidate.containment_score:.3f}, "
            f"span=({candidate.observed_span_x:.3f},{candidate.observed_span_z:.3f}), "
            f"ratio={candidate.observed_ratio:.2f}"
        )
    if cfg.force_object_choice is not None:
        print(f"[AUTO] 已按 --force-object-choice 强制使用: {selected.target.name}")
    elif margin < cfg.auto_confidence_margin:
        print(
            f"[WARN] 两类商品得分接近，仍选择最高分: {selected.target.name} "
            f"(margin={margin:.4f} < {cfg.auto_confidence_margin:.4f})"
        )
    else:
        print(f"[AUTO] 自动判别结果: {selected.target.name} (margin={margin:.4f})")

    rectangle = selected.rectangle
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
        f"particle_auto_{cfg.object_slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
    )
    saved = visual.save_figure(save_path)
    if saved is not None:
        print(f"[SAVE] 粒子概率图已保存: {saved}")

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "auto_detected": True,
        "auto_margin": margin,
        "auto_confidence_margin": cfg.auto_confidence_margin,
        "candidate_scores": [candidate.to_json() for candidate in candidates],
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
    meta_path = os.path.join(cfg.save_dir, "latest_object_rectangle.json")
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    legacy_meta_path = os.path.join(cfg.save_dir, "latest_biscuit_rectangle.json")
    with open(legacy_meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    print(f"[SAVE] 自动识别目标矩形中心已保存: {meta_path}")
    return rectangle


def run_dry_preview(
    scan_points: Sequence[TablePoint],
    pf: ParticleFilter2D,
    visual: ParticleFilterVisualizer,
    geometry: ContactGeometry2D,
) -> None:
    print(f"[DRY] scan points: {len(scan_points)}")
    for i, (x, _y, z) in enumerate(scan_points):
        touched = False
        contact_xy = grasp_exp.update_particles_from_probe(pf, geometry, (x, z), touched=touched, result=None)
        visual.update(contact_xy, touched=touched)
        if i < 10 or i == len(scan_points) - 1:
            best_point, best_prob = pf.best()
            print(
                f"[DRY] {i + 1}/{len(scan_points)} ee=({x:.3f},{z:.3f}) "
                f"touched={touched} best=({best_point[0]:.3f},{best_point[1]:.3f}) p={best_prob:.4f}"
            )
    print("[DRY] 预览完成。加 --execute 才会连接机械臂和灵巧手。")


def run_experiment(cfg: AutoExperimentConfig) -> None:
    print("[ITEM] 自动检测候选物品:")
    for target in grasp_exp.TARGET_OBJECTS.values():
        print(f"  {target.choice}. {target.name}  长 {target.length:.3f}m, 短 {target.width:.3f}m")

    motion_cfg = grasp_exp.make_motion_config(cfg)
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
        finalize_auto_object_estimate(pf, visual, cfg)
        if cfg.final_pause_sec > 0:
            print(f"[INFO] 自动矩形已绘制并保存，暂停 {cfg.final_pause_sec:.1f}s 后继续。")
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
    touch_events = 0

    try:
        hand = RH56DFTP_hand(cfg.hand_ip, cfg.hand_port, is_connect=True)
        grasp_exp.initialize_hand_for_scan(hand, cfg)
        robot = RobotArmController(motion_cfg.arm_ip, motion_cfg.arm_port, motion_cfg.arm_level)
        detector = TactileContactDetector(hand, grasp_exp.make_tactile_config(cfg))
        detector.calibrate()

        for i, point in enumerate(scan_points):
            x, _safe_y, z = point
            safe_point, down_point, up_point = build_probe_points(point, motion_cfg)

            print(f"[PROBE] {i + 1}/{len(scan_points)} workbench=({x:.3f}, {z:.3f})")
            grasp_exp.move_table_point(robot, safe_point, motion_cfg)
            try:
                grasp_exp.move_table_point(robot, down_point, motion_cfg)
            except grasp_exp.MotionCommandError as exc:
                if not cfg.skip_failed_down_probe:
                    raise
                skipped_down_probes += 1
                print(f"[WARN] 下探运动失败，跳过该点触觉采样并继续: {exc}")
                print("[TOUCH] 跳过采样")
                visual.update((x, z), touched=False)
                continue

            touched, result = grasp_exp.poll_touch(detector, cfg.touch_sample_seconds)
            if touched and result is not None:
                touch_events += 1
                contact_xy = geometry.contact_point_from_detection((x, z), result)
                print(f"[TOUCH] {result.description} -> contact=({contact_xy[0]:.3f}, {contact_xy[1]:.3f})")
            else:
                print("[TOUCH] 未触碰")

            contact_xy = grasp_exp.update_particles_from_probe(pf, geometry, (x, z), touched=touched, result=result)
            visual.update(contact_xy, touched=touched)

            best_point, best_prob = pf.best()
            estimate = pf.estimate()
            print(
                f"[PF] best=({best_point[0]:.3f}, {best_point[1]:.3f}) p={best_prob:.4f}, "
                f"mean=({estimate[0]:.3f}, {estimate[1]:.3f})"
            )

            grasp_exp.move_table_point(robot, up_point, motion_cfg)
            grasp_exp.recover_tactile(detector, cfg.recovery_timeout_sec)

        scan_completed = True
        if skipped_down_probes > 0:
            print(f"[DONE] 实验完成，跳过下探采样点 {skipped_down_probes} 个。")
        else:
            print("[DONE] 实验完成。")
    except grasp_exp.MotionCommandError as exc:
        print(f"[ERROR] {exc}")
        print("[INFO] 运动异常结束，仍会保存当前粒子概率图。")
    finally:
        rectangle = finalize_auto_object_estimate(pf, visual, cfg)
        if cfg.final_pause_sec > 0:
            print(f"[INFO] {cfg.object_name}矩形已绘制并保存，暂停 {cfg.final_pause_sec:.1f}s 后继续。")
            time.sleep(cfg.final_pause_sec)

        if cfg.execute and cfg.enable_grasp:
            can_grasp = (scan_completed and touch_events > 0) or cfg.grasp_on_motion_error
            if can_grasp and robot is not None and hand is not None:
                if not scan_completed:
                    print("[WARN] 扫描未完整完成，但 --grasp-on-fail 已启用，将根据当前矩形估计继续抓取。")
                if touch_events <= 0:
                    print("[WARN] 未记录到触碰事件，--grasp-on-fail 已启用，将仍按当前自动估计继续抓取。")
                try:
                    grasp_exp.grasp_biscuit_from_rectangle(robot, hand, rectangle, motion_cfg, cfg)
                except grasp_exp.MotionCommandError as exc:
                    print(f"[ERROR] 抓取阶段机械臂运动失败: {exc}")
                except Exception as exc:
                    print(f"[ERROR] 抓取阶段失败: {exc}")
            else:
                if touch_events <= 0:
                    print("[INFO] 未记录到触碰事件，自动分类置信度不足，跳过抓取。需要强制抓取可加 --grasp-on-fail。")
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
    parser = argparse.ArgumentParser(description="无视觉触觉自动二分类粒子滤波抓取实验")
    parser.add_argument("--execute", action="store_true", help="实际连接机械臂和灵巧手执行实验")
    parser.add_argument("--no-vis", action="store_true", help="关闭实时可视化")
    parser.add_argument("--step", type=float, default=AutoExperimentConfig.step, help="蛇形扫描步长，单位 m")
    parser.add_argument("--speed", type=int, default=AutoExperimentConfig.move_speed, help="机械臂 movej_p 速度")
    parser.add_argument("--wait", type=float, default=AutoExperimentConfig.wait_sec, help="每次 movej_p 后等待时间，单位 s")
    parser.add_argument("--countdown", type=int, default=AutoExperimentConfig.countdown_sec, help="执行前倒计时秒数")
    parser.add_argument("--initial-hand-pause", type=float, default=AutoExperimentConfig.initial_hand_pause_sec, help="设置灵巧手初始状态后的等待时间，单位 s")
    parser.add_argument("--rz", type=float, default=AutoExperimentConfig.rz, help="末端 rz，单位 rad")
    parser.add_argument("--touch-window", type=float, default=AutoExperimentConfig.touch_sample_seconds, help="每次下探后的触觉采样时长，单位 s")
    parser.add_argument("--recovery-timeout", type=float, default=AutoExperimentConfig.recovery_timeout_sec, help="每次抬起后的触觉恢复等待上限，单位 s")
    parser.add_argument("--abort-on-down-fail", action="store_true", help="下探运动失败时立即中止；默认跳过该点并继续")
    parser.add_argument("--cell-th", type=float, default=AutoExperimentConfig.tactile_cell_th, help="触觉最小单点差值阈值")
    parser.add_argument("--sum-th", type=float, default=AutoExperimentConfig.tactile_sum_th, help="触觉最小区域总差值阈值")
    parser.add_argument("--frame-th", type=float, default=AutoExperimentConfig.tactile_frame_th, help="触觉最小相邻帧差值阈值")
    parser.add_argument("--release-frames", type=int, default=AutoExperimentConfig.tactile_release_frames, help="触碰后连续多少帧稳定才释放")
    parser.add_argument("--recovery", type=float, default=AutoExperimentConfig.tactile_recovery_sec, help="触觉恢复期，单位 s")
    parser.add_argument("--particle-step", type=float, default=AutoExperimentConfig.particle_grid_step, help="粒子网格步长，单位 m")
    parser.add_argument("--particle-padding-x", type=float, default=AutoExperimentConfig.particle_padding_x, help="末端/手几何范围外额外扩展的粒子 x 范围，单位 m")
    parser.add_argument("--particle-padding-z", type=float, default=AutoExperimentConfig.particle_padding_z, help="末端/手几何范围外额外扩展的粒子 z 范围，单位 m")
    parser.add_argument("--object-top-k", type=int, default=AutoExperimentConfig.object_top_k, help="用于估计矩形的最高概率粒子数")
    parser.add_argument("--auto-top-k", type=int, default=AutoExperimentConfig.auto_top_k, help="自动判别时使用的最大概率粒子数量")
    parser.add_argument("--auto-margin", type=float, default=AutoExperimentConfig.auto_confidence_margin, help="自动判别低置信度提示阈值")
    parser.add_argument("--force-object-choice", choices=sorted(grasp_exp.TARGET_OBJECTS), default=None, help="调试用: 强制使用 1=苏打饼干, 2=奥利奥")
    parser.add_argument("--no-grasp", action="store_true", help="只做标定、画矩形和保存图片，不执行抓取")
    parser.add_argument("--grasp-on-fail", action="store_true", help="即使扫描阶段出现运动失败，也根据当前矩形估计继续抓取")
    parser.add_argument("--grasp-down", type=float, default=AutoExperimentConfig.grasp_down, help="抓取时末端下降距离，单位 m")
    parser.add_argument("--grasp-lift", type=float, default=AutoExperimentConfig.grasp_lift, help="抓取闭合后末端上抬距离，单位 m")
    parser.add_argument("--grasp-pause", type=float, default=AutoExperimentConfig.grasp_pause_sec, help="抓取手指动作间隔，单位 s")
    parser.add_argument("--grasp-slow-speed", type=int, default=AutoExperimentConfig.grasp_slow_speed, help="第二次闭合手指时的灵巧手速度，0~1000")
    parser.add_argument("--no-wait-window", action="store_true", help="结束后不阻塞保留可视化窗口")
    parser.add_argument("--final-pause", type=float, default=AutoExperimentConfig.final_pause_sec, help="绘制并保存目标矩形后的暂停时间，单位 s")
    parser.add_argument("--save-dir", default=AutoExperimentConfig.save_dir, help="粒子概率图保存目录")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = AutoExperimentConfig(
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
        auto_top_k=args.auto_top_k,
        auto_confidence_margin=args.auto_margin,
        force_object_choice=args.force_object_choice,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
