#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


Point2 = Tuple[float, float]


@dataclass
class ParticleFilterConfig:
    x_min: float = 0.0
    x_max: float = 0.19
    y_min: float = 0.0
    y_max: float = 0.06
    grid_step: float = 0.005

    touch_sigma: float = 0.018
    touch_gain: float = 1.25
    miss_sigma: float = 0.014
    miss_penalty: float = 0.45
    min_probability: float = 1e-12
    heat_gain: float = 0.28
    heat_decay: float = 0.985

    plot_margin_x: float = 0.01
    plot_margin_y: float = 0.01
    plot_flip_x: bool = True

    top_k: int = 12


@dataclass
class ObjectRectangle:
    center: Point2
    x_min: float
    y_min: float
    width: float
    height: float
    selected_points: np.ndarray
    selected_probs: np.ndarray


class ParticleFilter2D:
    """二维工作空间粒子滤波，坐标为工作台局部 (x, y)，这里 y 对应 pos_text 里的 z。"""

    def __init__(self, cfg: Optional[ParticleFilterConfig] = None):
        self.cfg = cfg or ParticleFilterConfig()
        self.positions = self._build_grid()
        self.prob = np.full(len(self.positions), 1.0 / len(self.positions), dtype=float)
        self.touch_heat = np.zeros(len(self.positions), dtype=float)
        self.update_count = 0

    def _build_grid(self) -> np.ndarray:
        xs = np.arange(self.cfg.x_min, self.cfg.x_max + 1e-9, self.cfg.grid_step)
        ys = np.arange(self.cfg.y_min, self.cfg.y_max + 1e-9, self.cfg.grid_step)
        grid_x, grid_y = np.meshgrid(xs, ys)
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])

    @staticmethod
    def _gaussian(distance: np.ndarray, sigma: float) -> np.ndarray:
        sigma = max(float(sigma), 1e-9)
        return np.exp(-0.5 * (distance / sigma) ** 2)

    def normalize(self) -> None:
        self.prob = np.maximum(self.prob, self.cfg.min_probability)
        total = float(np.sum(self.prob))
        if total <= 0:
            self.prob[:] = 1.0 / len(self.prob)
        else:
            self.prob /= total

    def update(self, probe_xy: Point2, touched: bool) -> None:
        probe = np.asarray(probe_xy, dtype=float)
        dist = np.linalg.norm(self.positions - probe, axis=1)

        if touched:
            likelihood = self._gaussian(dist, self.cfg.touch_sigma)
            self.prob *= 1.0 + self.cfg.touch_gain * likelihood
            self.touch_heat = self.cfg.heat_decay * self.touch_heat + self.cfg.heat_gain * likelihood
        else:
            likelihood = self._gaussian(dist, self.cfg.miss_sigma)
            self.prob *= np.clip(1.0 - self.cfg.miss_penalty * likelihood, 0.05, 1.0)
            self.touch_heat *= self.cfg.heat_decay

        self.normalize()
        self.update_count += 1

    def best_particles(self, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        count = min(k or self.cfg.top_k, len(self.prob))
        idx = np.argsort(self.prob)[-count:][::-1]
        return self.positions[idx], self.prob[idx]

    def estimate(self) -> Point2:
        mean = np.sum(self.positions * self.prob[:, None], axis=0)
        return float(mean[0]), float(mean[1])

    def best(self) -> Tuple[Point2, float]:
        idx = int(np.argmax(self.prob))
        point = self.positions[idx]
        return (float(point[0]), float(point[1])), float(self.prob[idx])

    def estimate_object_rectangle(
        self,
        length: float = 0.12,
        width: float = 0.08,
        top_k: int = 30,
    ) -> ObjectRectangle:
        x_min_bound, x_max_bound = self.cfg.x_min, self.cfg.x_max
        y_min_bound, y_max_bound = self.cfg.y_min, self.cfg.y_max
        half_length = length / 2.0
        half_width = width / 2.0

        # 画出来的红色来自 touch_heat，所以矩形也优先包络热度最大的区域。
        # 如果还没有触碰热度，再退回到概率分布。
        score = self.touch_heat.copy()
        if float(np.max(score)) <= 1e-12:
            score = self.prob.copy()

        candidate_centers = self.positions.copy()
        candidate_centers[:, 0] = np.clip(candidate_centers[:, 0], x_min_bound + half_length, x_max_bound - half_length)
        candidate_centers[:, 1] = np.clip(candidate_centers[:, 1], y_min_bound + half_width, y_max_bound - half_width)

        best_center = candidate_centers[0]
        best_score = -1.0
        for center in candidate_centers:
            inside = (
                (np.abs(self.positions[:, 0] - center[0]) <= half_length + 1e-9)
                & (np.abs(self.positions[:, 1] - center[1]) <= half_width + 1e-9)
            )
            window_score = float(np.sum(score[inside]))
            if window_score > best_score:
                best_score = window_score
                best_center = center

        center = np.asarray(best_center, dtype=float)
        center[0] = np.clip(center[0], x_min_bound + length / 2.0, x_max_bound - length / 2.0)
        center[1] = np.clip(center[1], y_min_bound + width / 2.0, y_max_bound - width / 2.0)
        selected_mask = (
            (np.abs(self.positions[:, 0] - center[0]) <= half_length + 1e-9)
            & (np.abs(self.positions[:, 1] - center[1]) <= half_width + 1e-9)
        )
        selected_points = self.positions[selected_mask]
        selected_probs = score[selected_mask]
        if len(selected_points) > top_k:
            idx = np.argsort(selected_probs)[-top_k:][::-1]
            selected_points = selected_points[idx]
            selected_probs = selected_probs[idx]
        selected_probs = selected_probs / max(float(np.sum(selected_probs)), 1e-12)

        return ObjectRectangle(
            center=(float(center[0]), float(center[1])),
            x_min=float(center[0] - length / 2.0),
            y_min=float(center[1] - width / 2.0),
            width=float(length),
            height=float(width),
            selected_points=selected_points,
            selected_probs=selected_probs,
        )


class ParticleFilterVisualizer:
    def __init__(self, particle_filter: ParticleFilter2D, enabled: bool = True):
        self.pf = particle_filter
        self.enabled = enabled
        self.fig = None
        self.ax = None
        self.scatter = None
        self.best_scatter = None
        self.probe_scatter = None
        self.object_patch = None

        if self.enabled:
            self._init_plot()

    def _init_plot(self) -> None:
        import matplotlib.pyplot as plt

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.scatter = self.ax.scatter(
            self.pf.positions[:, 0],
            self.pf.positions[:, 1],
            c=np.zeros(len(self.pf.positions)),
            cmap="Reds",
            vmin=0.0,
            vmax=1.0,
            s=8,
            marker="o",
            edgecolors="none",
            alpha=0.95,
        )
        self.best_scatter = self.ax.scatter([], [], s=50, facecolors="none", edgecolors="black", linewidths=1.2)
        self.probe_scatter = self.ax.scatter([], [], s=110, c="deepskyblue", marker="x", linewidths=2.0)
        x_left = self.pf.cfg.x_min - self.pf.cfg.plot_margin_x
        x_right = self.pf.cfg.x_max + self.pf.cfg.plot_margin_x
        if self.pf.cfg.plot_flip_x:
            self.ax.set_xlim(x_right, x_left)
        else:
            self.ax.set_xlim(x_left, x_right)
        self.ax.set_ylim(self.pf.cfg.y_min - self.pf.cfg.plot_margin_y, self.pf.cfg.y_max + self.pf.cfg.plot_margin_y)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("workbench x (m)")
        self.ax.set_ylabel("workbench y / z (m)")
        self.ax.grid(True, alpha=0.25)
        self.fig.colorbar(self.scatter, ax=self.ax, label="touch heat")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(self, probe_xy: Optional[Point2] = None, touched: bool = False) -> None:
        if not self.enabled:
            return

        heat = self.pf.touch_heat.copy()
        heat = np.clip(heat, 0.0, 1.0)
        self.scatter.set_array(heat)
        self.scatter.set_sizes(4 + 20 * np.sqrt(self.pf.prob / np.max(self.pf.prob)))

        best_points, _best_probs = self.pf.best_particles()
        self.best_scatter.set_offsets(best_points)

        if probe_xy is None:
            self.probe_scatter.set_offsets(np.empty((0, 2)))
        else:
            self.probe_scatter.set_offsets(np.asarray([probe_xy], dtype=float))

        best_point, best_prob = self.pf.best()
        estimate = self.pf.estimate()
        self.ax.set_title(
            f"updates={self.pf.update_count} touched={touched} "
            f"best=({best_point[0]:.3f},{best_point[1]:.3f}) p={best_prob:.3f} "
            f"mean=({estimate[0]:.3f},{estimate[1]:.3f})"
        )
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def pause(self, seconds: float = 0.001) -> None:
        if not self.enabled:
            return
        import matplotlib.pyplot as plt

        plt.pause(seconds)

    def draw_object_rectangle(self, rectangle: ObjectRectangle, label: str = "biscuit") -> None:
        if not self.enabled:
            return
        from matplotlib.patches import Rectangle

        if self.object_patch is not None:
            self.object_patch.remove()
        self.object_patch = Rectangle(
            (rectangle.x_min, rectangle.y_min),
            rectangle.width,
            rectangle.height,
            fill=False,
            edgecolor="royalblue",
            linewidth=2.0,
        )
        self.ax.add_patch(self.object_patch)
        self.ax.text(
            rectangle.center[0],
            rectangle.center[1],
            label,
            ha="center",
            va="center",
            color="royalblue",
            fontsize=9,
        )
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def save_figure(self, file_path: str) -> Optional[str]:
        if not self.enabled:
            return None
        self.fig.savefig(file_path, dpi=160, bbox_inches="tight")
        return file_path

    def show_blocking(self) -> None:
        if not self.enabled:
            return
        import matplotlib.pyplot as plt

        print("[VIS] 可视化窗口已保持打开，手动关闭窗口后程序才会退出。")
        plt.show(block=False)
        while plt.fignum_exists(self.fig.number):
            plt.pause(0.2)
