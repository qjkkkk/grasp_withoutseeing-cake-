#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple
import numpy as np

from workbench_transform import (
    robot_to_table_xyz,
    table_to_robot_pose,
    table_to_robot_xyz,
)


TablePoint = Tuple[float, float, float]
RobotPose = List[float]


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))


@dataclass
class AppConfig:
    # 与 robot_control_realman+inspire.py 保持一致，默认部署到左臂。
    arm_ip: str = "192.168.1.19"
    arm_port: int = 8080
    arm_level: int = 3

    # 工作台局部坐标范围，单位 m。
    x_min: float = 0.0
    x_max: float = 0.19
    y_safe: float = 0.0
    y_down: float = -0.05
    z_min: float = 0.0
    z_max: float = 0.06
    step: float = 0.03

    # 末端姿态，单位 rad。按需要改成你的抓取/触碰姿态。
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    move_speed: int = 5
    wait_sec: float = 0.2
    countdown_sec: int = 5


def get_robot_xyz_from_table(table_x: float, table_y: float, table_z: float) -> Tuple[float, float, float]:
    """输入工作台坐标，返回机械臂基坐标 xyz。"""
    return table_to_robot_xyz(table_x, table_y, table_z)


def get_robot_pos_from_table(
    table_x: float,
    table_y: float,
    table_z: float,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
) -> RobotPose:
    """输入工作台坐标和姿态，返回 robot_controller.movej_p 可用的 pos。"""
    return list(table_to_robot_pose(table_x, table_y, table_z, rx, ry, rz))


def _axis_values(start: float, end: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("step must be positive")

    values: List[float] = []
    value = start
    while value <= end + 1e-9:
        values.append(round(value, 6))
        value += step

    if not values or abs(values[-1] - end) > 1e-9:
        values.append(round(end, 6))
    return values


def build_snake_table_points(
    x_min: float = 0.0,
    x_max: float = 0.19,
    z_min: float = 0.0,
    z_max: float = 0.06,
    y: float = 0.0,
    step: float = 0.02,
) -> List[TablePoint]:
    """生成 x-z 平面的蛇形轨迹点，点格式为工作台局部坐标 (x, y, z)。"""
    xs = _axis_values(x_min, x_max, step)
    zs = _axis_values(z_min, z_max, step)

    points: List[TablePoint] = []
    for row_index, z in enumerate(zs):
        row_xs = xs if row_index % 2 == 0 else list(reversed(xs))
        for x in row_xs:
            points.append((x, y, z))
    return points


def build_probe_points(point: TablePoint, cfg: AppConfig) -> List[TablePoint]:
    """单个采样点动作：到点上方 -> 下探 -> 抬起。"""
    x, _, z = point
    safe = (x, cfg.y_safe, z)
    down = (x, cfg.y_down, z)
    return [safe, down, safe]


def build_table_trajectory(cfg: AppConfig) -> List[TablePoint]:
    """完整工作台轨迹：蛇形遍历每个点，并在每个点执行下探/抬起。"""
    snake = build_snake_table_points(
        x_min=cfg.x_min,
        x_max=cfg.x_max,
        z_min=cfg.z_min,
        z_max=cfg.z_max,
        y=cfg.y_safe,
        step=cfg.step,
    )

    trajectory: List[TablePoint] = []
    for point in snake:
        trajectory.extend(build_probe_points(point, cfg))
    return trajectory


def validate_table_point(point: TablePoint, cfg: AppConfig) -> None:
    x, y, z = point
    if not (cfg.x_min - 1e-9 <= x <= cfg.x_max + 1e-9):
        raise ValueError(f"table x out of range: {x}")
    if not (cfg.y_down - 1e-9 <= y <= cfg.y_safe + 1e-9):
        raise ValueError(f"table y out of range: {y}")
    if not (cfg.z_min - 1e-9 <= z <= cfg.z_max + 1e-9):
        raise ValueError(f"table z out of range: {z}")


def validate_table_trajectory(table_points: Iterable[TablePoint], cfg: AppConfig) -> None:
    for point in table_points:
        validate_table_point(point, cfg)


def table_points_to_robot_poses(
    table_points: Iterable[TablePoint],
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
) -> List[RobotPose]:
    return [get_robot_pos_from_table(x, y, z, rx, ry, rz) for x, y, z in table_points]


def print_trajectory_preview(table_points: Sequence[TablePoint], robot_poses: Sequence[RobotPose]) -> None:
    print(f"trajectory points: {len(table_points)}")
    for i, (table_point, robot_pose) in enumerate(zip(table_points, robot_poses)):
        print(
            f"{i:03d} table={tuple(round(v, 4) for v in table_point)} "
            f"robot_pos={[round(v, 4) for v in robot_pose]}"
        )


def run_robot_trajectory(robot_poses: Sequence[RobotPose], cfg: AppConfig) -> None:
    if SCRIPTS_DIR not in sys.path:
        sys.path.append(SCRIPTS_DIR)
    from realman_robot_control import RobotArmController

    print(f"[INFO] connecting left arm: {cfg.arm_ip}:{cfg.arm_port}")
    robot = RobotArmController(cfg.arm_ip, cfg.arm_port, cfg.arm_level)
    try:
        for i, pos in enumerate(robot_poses):
            print(f"[MOVE] {i + 1}/{len(robot_poses)} pos={[round(v, 4) for v in pos]}")
            robot.movej_p(pos, v=cfg.move_speed, r=0, connect=0, block=1)
            if cfg.wait_sec > 0:
                time.sleep(cfg.wait_sec)
    finally:
        robot.disconnect()


def countdown_before_execute(seconds: int) -> None:
    if seconds <= 0:
        return
    print(f"[WARN] {seconds}s 后开始执行真实机械臂轨迹，请确认工作空间安全。Ctrl+C 可取消。")
    for left in range(seconds, 0, -1):
        print(f"start in {left}...")
        time.sleep(1)


def deploy_to_real_arm(cfg: AppConfig) -> None:
    table_points = build_table_trajectory(cfg)
    validate_table_trajectory(table_points, cfg)
    robot_poses = table_points_to_robot_poses(table_points, cfg.rx, cfg.ry, cfg.rz)

    print_trajectory_preview(table_points, robot_poses)
    print("origin back-check:", robot_to_table_xyz(*robot_poses[0][:3]))
    countdown_before_execute(cfg.countdown_sec)
    run_robot_trajectory(robot_poses, cfg)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="工作台局部坐标蛇形轨迹部署到 Realman 机械臂")
    parser.add_argument("--execute", action="store_true", help="实际连接机械臂并执行轨迹")
    parser.add_argument("--step", type=float, default=AppConfig.step, help="蛇形轨迹步长，单位 m")
    parser.add_argument("--speed", type=int, default=AppConfig.move_speed, help="机械臂 movej_p 速度")
    parser.add_argument("--wait", type=float, default=AppConfig.wait_sec, help="每个点之间等待时间，单位 s")
    parser.add_argument("--rx", type=float, default=AppConfig.rx, help="末端姿态 rx，单位 rad")
    parser.add_argument("--ry", type=float, default=AppConfig.ry, help="末端姿态 ry，单位 rad")
    parser.add_argument("--rz", type=float, default=AppConfig.rz, help="末端姿态 rz，单位 rad")
    parser.add_argument("--countdown", type=int, default=AppConfig.countdown_sec, help="执行前倒计时秒数")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = AppConfig(
        step=args.step,
        rx=args.rx,
        ry=args.ry,
        rz=args.rz,
        move_speed=args.speed,
        wait_sec=args.wait,
        countdown_sec=args.countdown,
    )

    table_points = build_table_trajectory(cfg)
    validate_table_trajectory(table_points, cfg)
    robot_poses = table_points_to_robot_poses(table_points, cfg.rx, cfg.ry, cfg.rz)

    print_trajectory_preview(table_points, robot_poses)
    print("origin back-check:", robot_to_table_xyz(*robot_poses[0][:3]))

    if args.execute:
        countdown_before_execute(cfg.countdown_sec)
        run_robot_trajectory(robot_poses, cfg)
    else:
        print("dry-run only. Add --execute to move the robot arm.")


if __name__ == "__main__":
    main()
