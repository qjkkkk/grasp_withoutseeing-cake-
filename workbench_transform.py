#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


Point3 = Tuple[float, float, float]


# 四个点均为机械臂基坐标系下的工作台平面采样点，单位: m。
# 顺序:
#   p00: 工作台局部原点
#   p01: 工作台局部 +z 方向
#   p11: 工作台局部 +x +z 对角点
#   p10: 工作台局部 +x 方向
DEFAULT_WORKBENCH_CORNERS: Tuple[Point3, Point3, Point3, Point3] = (
    (-0.10, -0.26, 0.66),
    (-0.10, -0.26, 0.72),
    (0.09, -0.26, 0.72),
    (0.09, -0.26, 0.66),
)


def _as_point(point: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(tuple(point), dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a 3D point, got shape {arr.shape}")
    return arr


def _unit(vec: np.ndarray, name: str) -> np.ndarray:
    length = float(np.linalg.norm(vec))
    if length <= 1e-9:
        raise ValueError(f"{name} length is too small")
    return vec / length


@dataclass(frozen=True)
class WorkbenchTransform:
    """
    工作台局部坐标系 <-> 机械臂基坐标系转换。

    工作台局部坐标定义为:
      x: 从 p00 指向 p10，沿工作台长边，单位 m
      y: 工作台高度方向，正方向为机械臂基坐标系 +Y，单位 m
      z: 从 p00 指向 p01，沿工作台短边，单位 m

    机械臂位姿中的前三维通常可以直接使用 table_to_robot(...) 的结果。
    """

    origin: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray
    size_x: float
    size_z: float

    @classmethod
    def from_corners(
        cls,
        p00: Point3 = DEFAULT_WORKBENCH_CORNERS[0],
        p01: Point3 = DEFAULT_WORKBENCH_CORNERS[1],
        p11: Point3 = DEFAULT_WORKBENCH_CORNERS[2],
        p10: Point3 = DEFAULT_WORKBENCH_CORNERS[3],
    ) -> "WorkbenchTransform":
        origin = _as_point(p00, "p00")
        z_edge = _as_point(p01, "p01") - origin
        x_edge = _as_point(p10, "p10") - origin
        diagonal = _as_point(p11, "p11")

        size_x = float(np.linalg.norm(x_edge))
        size_z = float(np.linalg.norm(z_edge))
        x_axis = _unit(x_edge, "x_edge")
        z_axis = _unit(z_edge, "z_edge")

        # 由工作台平面两条边求高度轴。当前标定点下得到 +Y，即 y 值增大表示向上。
        y_axis = _unit(np.cross(z_axis, x_axis), "table_normal")
        if y_axis[1] < 0:
            y_axis = -y_axis

        expected_diagonal = origin + x_edge + z_edge
        diagonal_error = float(np.linalg.norm(diagonal - expected_diagonal))
        if diagonal_error > 0.01:
            print(
                "[WARN] 工作台四点不是严格矩形，"
                f"对角点误差 {diagonal_error:.4f} m，请检查采样顺序或重新标定。"
            )

        return cls(
            origin=origin,
            x_axis=x_axis,
            y_axis=y_axis,
            z_axis=z_axis,
            size_x=size_x,
            size_z=size_z,
        )

    @property
    def robot_from_table_matrix(self) -> np.ndarray:
        """4x4 齐次矩阵: robot_xyz = T @ [table_x, table_y, table_z, 1]."""
        matrix = np.eye(4, dtype=float)
        matrix[:3, 0] = self.x_axis
        matrix[:3, 1] = self.y_axis
        matrix[:3, 2] = self.z_axis
        matrix[:3, 3] = self.origin
        return matrix

    @property
    def table_from_robot_matrix(self) -> np.ndarray:
        """4x4 齐次矩阵: table_xyz = inv(T) @ [robot_x, robot_y, robot_z, 1]."""
        return np.linalg.inv(self.robot_from_table_matrix)

    def table_to_robot(self, table_xyz: Iterable[float]) -> np.ndarray:
        table_point = _as_point(table_xyz, "table_xyz")
        table_h = np.ones(4, dtype=float)
        table_h[:3] = table_point
        return (self.robot_from_table_matrix @ table_h)[:3]

    def robot_to_table(self, robot_xyz: Iterable[float]) -> np.ndarray:
        robot_point = _as_point(robot_xyz, "robot_xyz")
        robot_h = np.ones(4, dtype=float)
        robot_h[:3] = robot_point
        return (self.table_from_robot_matrix @ robot_h)[:3]

    def pose_from_table(
        self,
        table_xyz: Iterable[float],
        rpy: Iterable[float] = (0.0, 0.0, 0.0),
    ) -> Tuple[float, float, float, float, float, float]:
        robot_xyz = self.table_to_robot(table_xyz)
        robot_rpy = _as_point(rpy, "rpy")
        return tuple(float(v) for v in np.concatenate([robot_xyz, robot_rpy]))

    def print_calibration(self) -> None:
        print("工作台局部原点 -> 机械臂基坐标:", self.origin.tolist())
        print(f"工作台 x 方向长度: {self.size_x:.4f} m, 轴向: {self.x_axis.tolist()}")
        print(f"工作台 z 方向长度: {self.size_z:.4f} m, 轴向: {self.z_axis.tolist()}")
        print(f"工作台 y/高度轴向: {self.y_axis.tolist()}")
        print("robot_from_table_matrix:")
        print(np.array2string(self.robot_from_table_matrix, precision=6, suppress_small=True))


def build_default_transform() -> WorkbenchTransform:
    return WorkbenchTransform.from_corners(*DEFAULT_WORKBENCH_CORNERS)


def table_to_robot_xyz(table_x: float, table_y: float, table_z: float) -> Tuple[float, float, float]:
    """工作台局部坐标 -> 机械臂基坐标，单位 m。"""
    robot_xyz = build_default_transform().table_to_robot((table_x, table_y, table_z))
    return tuple(float(v) for v in robot_xyz)


def robot_to_table_xyz(robot_x: float, robot_y: float, robot_z: float) -> Tuple[float, float, float]:
    """机械臂基坐标 -> 工作台局部坐标，单位 m。"""
    table_xyz = build_default_transform().robot_to_table((robot_x, robot_y, robot_z))
    return tuple(float(v) for v in table_xyz)


def table_to_robot_pose(
    table_x: float,
    table_y: float,
    table_z: float,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
) -> Tuple[float, float, float, float, float, float]:
    """工作台局部 xyz + 末端姿态 rpy -> movej_p 可用的 6D 位姿。"""
    return build_default_transform().pose_from_table(
        (table_x, table_y, table_z),
        rpy=(rx, ry, rz),
    )


# 常用别名，含义更直观。
workbench_to_robot_xyz = table_to_robot_xyz
workbench_to_robot_pose = table_to_robot_pose


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="工作台坐标与机械臂基坐标转换")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--table",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="输入工作台局部坐标，输出机械臂基坐标，单位 m",
    )
    group.add_argument(
        "--robot",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="输入机械臂基坐标，输出工作台局部坐标，单位 m",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    transform = build_default_transform()

    if args.table is not None:
        robot_xyz = transform.table_to_robot(args.table)
        print("robot_xyz:", np.array2string(robot_xyz, precision=6, suppress_small=True))
    elif args.robot is not None:
        table_xyz = transform.robot_to_table(args.robot)
        print("table_xyz:", np.array2string(table_xyz, precision=6, suppress_small=True))
    else:
        transform.print_calibration()


if __name__ == "__main__":
    main()
