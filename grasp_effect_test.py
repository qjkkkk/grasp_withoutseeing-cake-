#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations
import copy
import argparse
import importlib.util
import json
import pandas
import os
import sys
from typing import Any, Dict, Tuple

import numpy as np

from particle_filter_2d import ObjectRectangle


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUPERMARKET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SCRIPTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_RECT_JSON = os.path.join(SCRIPT_DIR, "data", "latest_object_rectangle.json")


def load_grasp_module():
    module_path = os.path.join(SCRIPT_DIR, "grasp.py")
    spec = importlib.util.spec_from_file_location("grasp_experiment", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load grasp.py from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_rectangle_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    center = data.get("center")
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError(f"{path} 里没有合法的 center=[x,z]")
    return data


def make_rectangle(center_x: float, center_z: float, length: float, width: float) -> ObjectRectangle:
    return ObjectRectangle(
        center=(center_x, center_z),
        x_min=center_x - length / 2.0,
        y_min=center_z - width / 2.0,
        width=length,
        height=width,
        selected_points=np.asarray([[center_x, center_z]], dtype=float),
        selected_probs=np.asarray([1.0], dtype=float),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单独验证目标中心抓取效果")
    parser.add_argument("--execute", action="store_true", help="实际连接机械臂和灵巧手执行抓取")
    parser.add_argument("--x", type=float, default=None, help="手动指定目标中心工作台 x，单位 m")
    parser.add_argument("--z", type=float, default=None, help="手动指定目标中心工作台 z，单位 m")
    parser.add_argument("--rect-json", default=DEFAULT_RECT_JSON, help="读取 grasp.py 保存的目标矩形中心 JSON")
    parser.add_argument("--object-choice", choices=["1", "2"], default="1", help="手动指定中心时使用的物品: 1=苏打饼干, 2=奥利奥")
    parser.add_argument("--object-length", type=float, default=None, help="覆盖目标长边，单位 m")
    parser.add_argument("--object-width", type=float, default=None, help="覆盖目标短边，单位 m")
    parser.add_argument("--grasp-down", type=float, default=0.01, help="抓取时下降距离，单位 m")
    parser.add_argument("--grasp-lift", type=float, default=0.02, help="抓取后上抬距离，单位 m")
    parser.add_argument("--grasp-pause", type=float, default=2.0, help="两次手指动作后的等待时间，单位 s")
    parser.add_argument("--grasp-slow-speed", type=int, default=80, help="第二次闭合手指速度，0~1000")
    parser.add_argument("--speed", type=int, default=5, help="机械臂 movej_p 速度")
    parser.add_argument("--wait", type=float, default=0.15, help="每次 movej_p 后等待时间，单位 s")
    parser.add_argument("--countdown", type=int, default=5, help="执行前倒计时秒数")
    parser.add_argument("--initial-hand-pause", type=float, default=1.0, help="设置灵巧手初始状态后的等待时间，单位 s")
    parser.add_argument("--rz", type=float, default=0.0, help="末端 rz，单位 rad")
    parser.add_argument("--hand-ip", default="192.168.1.21", help="灵巧手 IP")
    parser.add_argument("--hand-port", type=int, default=6000, help="灵巧手端口")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    grasp_exp = load_grasp_module()

    if args.x is None or args.z is None:
        rect_data = load_rectangle_json(args.rect_json)
        center_x, center_z = float(rect_data["center"][0]), float(rect_data["center"][1])
        object_choice = str(rect_data.get("object_choice", args.object_choice))
        object_name = str(rect_data.get("object_name", "目标物体"))
        object_slug = str(rect_data.get("object_slug", "object"))
        object_length = args.object_length if args.object_length is not None else float(rect_data.get("object_length", rect_data.get("width", 0.12)))
        object_width = args.object_width if args.object_width is not None else float(rect_data.get("object_width", rect_data.get("height", 0.08)))
        print(f"[INFO] 从 {args.rect_json} 读取{object_name}中心: x={center_x:.3f}, z={center_z:.3f}")
    else:
        center_x, center_z = float(args.x), float(args.z)
        target = grasp_exp.TARGET_OBJECTS[args.object_choice]
        object_choice = target.choice
        object_name = target.name
        object_slug = target.slug
        object_length = args.object_length if args.object_length is not None else target.length
        object_width = args.object_width if args.object_width is not None else target.width
        print(f"[INFO] 使用手动{object_name}中心: x={center_x:.3f}, z={center_z:.3f}")

    cfg = grasp_exp.ExperimentConfig(
        execute=args.execute,
        move_speed=args.speed,
        wait_sec=args.wait,
        countdown_sec=args.countdown,
        initial_hand_pause_sec=args.initial_hand_pause,
        rz=args.rz,
        hand_ip=args.hand_ip,
        hand_port=args.hand_port,
        object_choice=object_choice,
        object_name=object_name,
        object_slug=object_slug,
        object_length=object_length,
        object_width=object_width,
        grasp_down=args.grasp_down,
        grasp_lift=args.grasp_lift,
        grasp_pause_sec=args.grasp_pause,
        grasp_slow_speed=args.grasp_slow_speed,
    )
    motion_cfg = grasp_exp.make_motion_config(cfg)
    rectangle = make_rectangle(center_x, center_z, object_length, object_width)

    safe_point = (center_x, motion_cfg.y_safe, center_z)
    down_point = (center_x, motion_cfg.y_safe - cfg.grasp_down, center_z)
    lift_point = (center_x, down_point[1] + cfg.grasp_lift, center_z)
    for name, point in (("safe", safe_point), ("down", down_point), ("lift", lift_point)):
        pose = grasp_exp.get_robot_pos_from_table(point[0], point[1], point[2], motion_cfg.rx, motion_cfg.ry, motion_cfg.rz)
        print(f"[PREVIEW] {name} table={tuple(round(v, 4) for v in point)} robot={[round(v, 4) for v in pose]}")

    if not args.execute:
        print("dry-run only. Add --execute to run the final grasp.")
        return

    for path in (SUPERMARKET_DIR, SCRIPTS_DIR):
        if path not in sys.path:
            sys.path.append(path)
    from inspire_4th_hand_vis import RH56DFTP_hand
    from realman_robot_control import RobotArmController

    grasp_exp.countdown_before_execute(cfg.countdown_sec)
    hand = None
    robot = None
    try:
        hand = RH56DFTP_hand(cfg.hand_ip, cfg.hand_port, is_connect=True)
        grasp_exp.initialize_hand_for_scan(hand, cfg)
        robot = RobotArmController(motion_cfg.arm_ip, motion_cfg.arm_port, motion_cfg.arm_level)
        grasp_exp.grasp_biscuit_from_rectangle(robot, hand, rectangle, motion_cfg, cfg)
    finally:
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


if __name__ == "__main__":
    main()
