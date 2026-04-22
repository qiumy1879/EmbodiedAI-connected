"""
causal_labeler.py — 因果/非因果特征标注器

标注逻辑：
  - 因果特征   : 与任务完成直接相关的状态（关节角、末端位姿、物体位姿、接触状态）
  - 非因果特征 : 与任务无关的环境干扰（光照、遮挡、背景）
  - label 判定 : 根据非因果特征的干扰强度综合判断帧的"污染程度"
"""

import numpy as np
from typing import Dict, Tuple


class CausalLabeler:
    """
    对每一帧的观测和环境信息进行因果标注。
    返回 (causal_features, noncausal_features, label)
    其中 label ∈ {"causal", "mixed", "noncausal"}
    """

    # 干扰强度阈值
    LIGHT_DISTURBANCE_THRESH  = 0.3   # 光照偏离基准的比例
    OCCLUSION_THRESH          = 0.15  # 遮挡比率阈值
    MIXED_LABEL_THRESHOLD     = 1     # 超过几个非因果特征激活 -> mixed
    NONCAUSAL_LABEL_THRESHOLD = 2     # 超过几个 -> noncausal

    def __init__(self, config: dict):
        self.cfg = config

    def label(
        self,
        obs:  Dict,
        info: Dict,
    ) -> Tuple[Dict, Dict, str]:
        """
        Parameters
        ----------
        obs  : RobotEnv._get_obs() 的返回值
        info : RobotEnv._get_info() 的返回值（含干扰状态）

        Returns
        -------
        causal_features    : 可序列化的因果特征字典
        noncausal_features : 可序列化的非因果特征字典
        label              : "causal" | "mixed" | "noncausal"
        """
        causal     = self._extract_causal(obs)
        noncausal  = self._extract_noncausal(info)
        label      = self._determine_label(noncausal)
        return causal, noncausal, label

    # ------------------------------------------------------------------
    # 因果特征提取
    # ------------------------------------------------------------------

    def _extract_causal(self, obs: Dict) -> Dict:
        """提取与任务直接相关的状态特征。"""
        feats = {}

        # 机器人关节状态
        feats["joint_positions"]  = obs["joint_positions"].tolist()
        feats["joint_velocities"] = obs["joint_velocities"].tolist()

        # 末端执行器位姿
        feats["ee_position"]    = obs["ee_position"].tolist()
        feats["ee_orientation"] = obs["ee_orientation"].tolist()

        # 目标物体位姿
        feats["object_position"]    = obs["object_position"].tolist()
        feats["object_orientation"] = obs["object_orientation"].tolist()

        # 末端到物体的距离（派生因果特征）
        ee  = np.array(obs["ee_position"])
        obj = np.array(obs["object_position"])
        feats["ee_to_object_dist"] = float(np.linalg.norm(ee - obj))

        # 接触状态（简化：距离 < 0.05m 视为接触）
        feats["in_contact"] = bool(feats["ee_to_object_dist"] < 0.05)

        return feats

    # ------------------------------------------------------------------
    # 非因果特征提取
    # ------------------------------------------------------------------

    def _extract_noncausal(self, info: Dict) -> Dict:
        """提取与任务无关的干扰特征。"""
        feats = {}

        # 光照（非因果干扰）
        feats["lighting_mode"]      = info.get("lighting_mode", "none")
        feats["lighting_intensity"] = float(info.get("lighting_intensity", 1.0))
        feats["lighting_direction"] = info.get("lighting_direction", [1, 1, 1])

        # 遮挡（非因果干扰）
        feats["num_occluders"]   = int(info.get("num_occluders", 0))
        feats["occlusion_ratio"] = float(info.get("occlusion_ratio", 0.0))

        return feats

    # ------------------------------------------------------------------
    # 标签判定
    # ------------------------------------------------------------------

    def _determine_label(self, noncausal: Dict) -> str:
        """
        根据非因果特征的激活数量决定帧标签：
          0 个干扰激活  -> "causal"    (干净样本)
          1 个干扰激活  -> "mixed"     (轻度污染)
          2+ 个干扰激活 -> "noncausal" (强干扰)
        """
        activated = 0

        # 光照扰动检测
        light_dev = abs(noncausal["lighting_intensity"] - 1.0)
        if light_dev > self.LIGHT_DISTURBANCE_THRESH:
            activated += 1

        if noncausal["lighting_mode"] not in ("none", ""):
            activated += 1

        # 遮挡检测
        if noncausal["occlusion_ratio"] > self.OCCLUSION_THRESH:
            activated += 1

        if noncausal["num_occluders"] > 0:
            activated += 1

        if activated == 0:
            return "causal"
        elif activated <= self.MIXED_LABEL_THRESHOLD:
            return "mixed"
        else:
            return "noncausal"
