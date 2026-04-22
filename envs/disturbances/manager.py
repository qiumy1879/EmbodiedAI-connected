"""
DisturbanceManager — 干扰因子统一管理器
协调多个干扰模块，提供统一的 reset/step/get_state 接口。
"""

from typing import Dict, List
from .lighting  import LightingDisturbance
from .occlusion import OcclusionDisturbance


class DisturbanceManager:
    """
    统一管理所有干扰模块，支持动态启用/禁用。
    """

    def __init__(self, config: dict):
        self.cfg = config
        self._modules: List = []

        dcfg = config.get("disturbances", {})

        if dcfg.get("lighting", {}).get("enabled", True):
            self._modules.append(LightingDisturbance(config))

        if dcfg.get("occlusion", {}).get("enabled", True):
            self._modules.append(OcclusionDisturbance(config))

    # ------------------------------------------------------------------

    def reset(self, client_id: int):
        """每 episode 开始时重置所有干扰模块。"""
        for m in self._modules:
            m.reset(client_id)

    def step(self, client_id: int, robot_id: int, obj_id: int):
        """每仿真步更新所有干扰模块。"""
        for m in self._modules:
            m.step(client_id, robot_id, obj_id)

    def get_state(self) -> Dict:
        """聚合所有模块的状态，返回统一字典（用于因果标注）。"""
        state = {}
        for m in self._modules:
            state.update(m.get_state())
        return state

    def add_module(self, module):
        """动态插入自定义干扰模块（需实现 reset/step/get_state）。"""
        self._modules.append(module)
