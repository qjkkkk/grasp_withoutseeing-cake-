#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from tactile_contact_detector import TactileDetectionResult


Point2 = Tuple[float, float]
RegionKey = Tuple[str, str]


@dataclass
class ContactGeometryConfig:
    # 末端扫描工作空间，坐标为工作台局部 (x, z)，单位 m。
    ee_x_min: float = 0.0
    ee_x_max: float = 0.19
    ee_z_min: float = 0.0
    ee_z_max: float = 0.06
    particle_padding_x: float = 0.04
    particle_padding_z: float = 0.04

    # 根据左手 RH56 四指横向间距给出的初始近似。
    # offset = contact_xy - ee_xy。后续应通过实测标定这些值。
    # 实验图像显示原 ±0.03m 横向偏移过宽，会把触碰热区拉散并带偏抓取中心；
    # 这里先收窄到约 ±0.018m，更接近四指有效触碰带的中心位置。
    region_offsets: Dict[RegionKey, Point2] = field(default_factory=lambda: {
        ("index", "upper"): (0.018, 0.055),
        ("index", "lower"): (0.018, 0.025),
        ("middle", "upper"): (0.006, 0.055),
        ("middle", "lower"): (0.006, 0.025),
        ("ring", "upper"): (-0.006, 0.055),
        ("ring", "lower"): (-0.006, 0.025),
        ("pinky", "upper"): (-0.018, 0.050),
        ("pinky", "lower"): (-0.018, 0.022),
        ("palm", "left"): (-0.018, 0.000),
        ("palm", "middle"): (0.000, 0.000),
        ("palm", "right"): (0.018, 0.000),
    })

    clip_to_particle_bounds: bool = True


class ContactGeometry2D:
    """
    将“机械臂末端扫描点 + 触觉区域”映射为工作台上的真实接触点。

    注意：默认 offset 是近似值。真实使用时建议在 readme 里记录实测 offset，
    或直接修改 ContactGeometryConfig.region_offsets。
    """

    def __init__(self, cfg: Optional[ContactGeometryConfig] = None):
        self.cfg = cfg or ContactGeometryConfig()

    def particle_bounds(self) -> Tuple[float, float, float, float]:
        offsets = np.asarray(list(self.cfg.region_offsets.values()), dtype=float)
        min_dx, min_dz = np.min(offsets, axis=0)
        max_dx, max_dz = np.max(offsets, axis=0)
        return (
            self.cfg.ee_x_min + float(min_dx) - self.cfg.particle_padding_x,
            self.cfg.ee_x_max + float(max_dx) + self.cfg.particle_padding_x,
            self.cfg.ee_z_min + float(min_dz) - self.cfg.particle_padding_z,
            self.cfg.ee_z_max + float(max_dz) + self.cfg.particle_padding_z,
        )

    def clamp(self, point: Point2) -> Point2:
        x_min, x_max, z_min, z_max = self.particle_bounds()
        x, z = point
        return (
            float(np.clip(x, x_min, x_max)),
            float(np.clip(z, z_min, z_max)),
        )

    def offset_for(self, part_key: str, region_key: str) -> Point2:
        return self.cfg.region_offsets.get((part_key, region_key), (0.0, 0.0))

    def contact_point_from_region(self, ee_xy: Point2, part_key: str, region_key: str) -> Point2:
        dx, dz = self.offset_for(part_key, region_key)
        point = (float(ee_xy[0] + dx), float(ee_xy[1] + dz))
        return self.clamp(point) if self.cfg.clip_to_particle_bounds else point

    def contact_point_from_detection(
        self,
        ee_xy: Point2,
        result: Optional[TactileDetectionResult],
    ) -> Point2:
        if result is None or result.best_contact is None:
            return ee_xy
        contact = result.best_contact
        return self.contact_point_from_region(ee_xy, contact.part_key, contact.region_key)

    def all_contact_points_for_probe(self, ee_xy: Point2) -> Iterable[Point2]:
        for part_key, region_key in self.cfg.region_offsets:
            yield self.contact_point_from_region(ee_xy, part_key, region_key)
