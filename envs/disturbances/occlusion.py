"""
OcclusionDisturbance — 物体遮挡干扰模块
在场景中随机添加遮挡物，模拟视觉遮挡的非因果干扰。
"""

import numpy as np
import pybullet as p
from typing import Dict, List


class OcclusionDisturbance:
    """
    遮挡策略：
      - 在相机视野中随机放置半透明/不透明小方块
      - 遮挡物位置随机，不参与物理交互（质量=0）
      - 记录遮挡比率供标注使用
    """

    def __init__(self, config: dict):
        self.cfg = config["disturbances"]["occlusion"]
        self._occluder_ids: List[int] = []
        self._occluder_states: List[Dict] = []
        self._occlusion_ratio = 0.0
        self._enabled = self.cfg.get("enabled", True)

    # ------------------------------------------------------------------

    def reset(self, client_id: int):
        """清除旧遮挡物，按概率生成新遮挡物。"""
        self._remove_all(client_id)
        self._occluder_states = []
        self._occlusion_ratio = 0.0

        if not self._enabled:
            return

        max_n  = self.cfg.get("max_occluders", 3)
        n      = np.random.randint(0, max_n + 1)   # 0 ~ max_n 个遮挡物
        s_lo, s_hi = self.cfg.get("occluder_size_range", [0.03, 0.12])

        for _ in range(n):
            size = np.random.uniform(s_lo, s_hi)
            # 遮挡物悬浮在相机与场景之间（z 较高）
            pos = [
                np.random.uniform(0.2, 0.8),   # x
                np.random.uniform(-0.3, 0.3),   # y
                np.random.uniform(0.3, 0.7),    # z（悬浮）
            ]
            color = list(np.random.uniform(0.0, 1.0, 3)) + [0.8]  # RGBA
            oid   = self._create_occluder(client_id, pos, size, color)
            self._occluder_ids.append(oid)
            self._occluder_states.append({
                "id":       oid,
                "position": pos,
                "size":     size,
                "color":    color[:3],
            })

        # 估算遮挡比率（简单用遮挡物数量/max_n 近似）
        r_lo, r_hi = self.cfg.get("occlusion_ratio_range", [0.0, 0.6])
        self._occlusion_ratio = np.random.uniform(r_lo, r_hi) if n > 0 else 0.0

    def step(self, client_id: int, *args):
        """遮挡物轻微随机漂移，模拟动态遮挡。"""
        for state in self._occluder_states:
            oid = state["id"]
            cur_pos, cur_orn = p.getBasePositionAndOrientation(
                oid, physicsClientId=client_id
            )
            drift = np.random.normal(0, 0.001, 3)
            new_pos = [
                np.clip(cur_pos[0] + drift[0], 0.1, 0.9),
                np.clip(cur_pos[1] + drift[1], -0.4, 0.4),
                np.clip(cur_pos[2] + drift[2], 0.2, 0.8),
            ]
            p.resetBasePositionAndOrientation(
                oid, new_pos, cur_orn, physicsClientId=client_id
            )
            state["position"] = new_pos

    def _create_occluder(
        self, client_id: int, pos: List[float], size: float, color: List[float]
    ) -> int:
        """在 pos 处创建一个无质量的可视化遮挡方块。"""
        half = size / 2.0
        col_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[half, half, half],
            physicsClientId=client_id,
        )
        vis_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[half, half, half],
            rgbaColor=color,
            physicsClientId=client_id,
        )
        body_id = p.createMultiBody(
            baseMass=0,                   # 质量=0：静止，不参与碰撞响应
            baseCollisionShapeIndex=-1,    # 不参与碰撞检测
            baseVisualShapeIndex=vis_shape,
            basePosition=pos,
            physicsClientId=client_id,
        )
        return body_id

    def _remove_all(self, client_id: int):
        for oid in self._occluder_ids:
            try:
                p.removeBody(oid, physicsClientId=client_id)
            except Exception:
                pass
        self._occluder_ids = []

    def get_state(self) -> Dict:
        """返回当前遮挡状态，用于因果标注（非因果特征）。"""
        return {
            "num_occluders":    len(self._occluder_states),
            "occlusion_ratio":  float(self._occlusion_ratio),
            "occluder_states":  self._occluder_states,
        }
