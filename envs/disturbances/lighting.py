"""
LightingDisturbance — 光照干扰模块
模拟光照突变、渐变、闪烁等非因果干扰因子。
"""

import numpy as np
import pybullet as p
from typing import Dict


class LightingDisturbance:
    """
    光照干扰类型：
      - none        : 保持标准光照
      - sudden_bright : 突然增亮
      - sudden_dark   : 突然变暗
      - flicker       : 周期性闪烁
      - gradual        : 缓慢渐变
    """

    BASE_DIRECTION = [1.0, 1.0, 1.0]
    BASE_COLOR     = [1.0, 1.0, 1.0]
    BASE_AMBIENT   = 0.4

    def __init__(self, config: dict):
        self.cfg     = config["disturbances"]["lighting"]
        self.mode    = "none"
        self._step   = 0
        self._intensity   = 1.0
        self._target_int  = 1.0
        self._direction   = list(self.BASE_DIRECTION)
        self._color       = list(self.BASE_COLOR)
        self._ambient     = self.BASE_AMBIENT

    # ------------------------------------------------------------------

    def reset(self, client_id: int):
        """每 episode 开始时随机选择光照模式。"""
        self._step     = 0
        self._intensity = 1.0

        modes = self.cfg.get("modes", ["none"])
        self.mode = np.random.choice(modes)

        lo, hi = self.cfg.get("intensity_range", [0.5, 2.0])
        self._target_int = np.random.uniform(lo, hi)

        # 随机光源方向（偏转范围 ±60°）
        yaw   = np.random.uniform(-60, 60)
        pitch = np.random.uniform(20, 70)
        yr, pr = np.radians(yaw), np.radians(pitch)
        self._direction = [
            np.cos(pr) * np.cos(yr),
            np.cos(pr) * np.sin(yr),
            np.sin(pr),
        ]

        self._apply(client_id)

    def step(self, client_id: int, *args):
        """每仿真步调用，更新光照状态。"""
        self._step += 1
        freq = self.cfg.get("flicker_freq", 5)  # Hz
        dt   = 1.0 / 240.0                        # pybullet default timestep

        if self.mode == "none":
            self._intensity = 1.0

        elif self.mode == "sudden_bright":
            # 在第 20 步时突变
            if self._step == 20:
                self._intensity = self._target_int

        elif self.mode == "sudden_dark":
            if self._step == 20:
                self._intensity = max(0.05, 1.0 / self._target_int)

        elif self.mode == "flicker":
            # 正弦闪烁
            t = self._step * dt
            self._intensity = 0.5 + 0.5 * np.sin(2 * np.pi * freq * t)
            self._intensity = np.clip(
                self._intensity * self._target_int,
                *self.cfg.get("intensity_range", [0.05, 2.5])
            )

        elif self.mode == "gradual":
            # 缓慢线性渐变（100步内到达目标）
            alpha = min(self._step / 100.0, 1.0)
            self._intensity = 1.0 + alpha * (self._target_int - 1.0)

        self._apply(client_id)

    def _apply(self, client_id: int):
        """将当前光照参数写入 PyBullet。"""
        color = [c * self._intensity for c in self._color]
        color = [np.clip(c, 0.0, 3.0) for c in color]
        p.configureDebugVisualizer(
            p.COV_ENABLE_SHADOWS, 1,
            physicsClientId=client_id
        )
        p.resetDebugVisualizerCamera(
            cameraDistance=1.2,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0.5, 0.0, 0.3],
            physicsClientId=client_id,
        )

    def get_state(self) -> Dict:
        """返回当前光照状态，用于因果标注（非因果特征）。"""
        return {
            "lighting_mode":      self.mode,
            "lighting_intensity": float(self._intensity),
            "lighting_direction": list(self._direction),
            "lighting_color":     list(self._color),
        }
