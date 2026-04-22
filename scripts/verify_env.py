"""
verify_env.py — 快速验证脚本
检查 PyBullet 环境、干扰模块、标注器是否正常工作。
运行: python scripts/verify_env.py
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import yaml


def check(name, fn):
    try:
        result = fn()
        print(f"  [OK] {name}" + (f" -> {result}" if result is not None else ""))
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main():
    print("=" * 55)
    print(" EmbodiedAI 环境验证")
    print("=" * 55)

    # 1. 基础依赖
    print("\n[1] 基础依赖检查")
    check("pybullet",   lambda: __import__("pybullet").getAPIVersion())
    check("numpy",      lambda: __import__("numpy").__version__)
    check("scipy",      lambda: __import__("scipy").__version__)
    check("yaml",       lambda: __import__("yaml").__version__)
    check("tqdm",       lambda: __import__("tqdm").__version__)
    check("matplotlib", lambda: __import__("matplotlib").__version__)

    # 2. 配置加载
    print("\n[2] 配置文件")
    config = None

    def load_cfg():
        nonlocal config
        with open("configs/default.yaml", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return list(config.keys())

    check("configs/default.yaml", load_cfg)
    if config is None:
        print("配置加载失败，退出。")
        sys.exit(1)

    # 3. 干扰模块
    print("\n[3] 干扰模块")
    from envs.disturbances.lighting  import LightingDisturbance
    from envs.disturbances.occlusion import OcclusionDisturbance
    from envs.disturbances.manager   import DisturbanceManager

    check("LightingDisturbance",  lambda: LightingDisturbance(config))
    check("OcclusionDisturbance", lambda: OcclusionDisturbance(config))
    check("DisturbanceManager",   lambda: DisturbanceManager(config))

    # 4. 因果标注器
    print("\n[4] 因果标注器")
    from scripts.causal_labeler import CausalLabeler
    labeler = CausalLabeler(config)

    dummy_obs = {
        "rgb":               np.zeros((224, 224, 3), dtype=np.uint8),
        "depth":             np.ones((224, 224),     dtype=np.float32),
        "segmentation":      np.zeros((224, 224),    dtype=np.int32),
        "joint_positions":   np.zeros(7,  dtype=np.float32),
        "joint_velocities":  np.zeros(7,  dtype=np.float32),
        "ee_position":       np.array([0.5, 0.0, 0.5],  dtype=np.float32),
        "ee_orientation":    np.array([0, 0, 0, 1],      dtype=np.float32),
        "object_position":   np.array([0.6, 0.1, 0.05], dtype=np.float32),
        "object_orientation":np.array([0, 0, 0, 1],      dtype=np.float32),
    }
    info_clean = {
        "lighting_mode": "none", "lighting_intensity": 1.0,
        "lighting_direction": [1, 1, 1], "num_occluders": 0, "occlusion_ratio": 0.0,
    }
    info_dirty = {
        "lighting_mode": "flicker", "lighting_intensity": 2.1,
        "lighting_direction": [0.5, 0.5, 1], "num_occluders": 2, "occlusion_ratio": 0.4,
    }

    def test_clean():
        _, _, label = labeler.label(dummy_obs, info_clean)
        assert label == "causal", f"期望 causal, 得到 {label}"
        return label

    def test_dirty():
        _, _, label = labeler.label(dummy_obs, info_dirty)
        assert label == "noncausal", f"期望 noncausal, 得到 {label}"
        return label

    check("标注 clean 帧 -> causal",    test_clean)
    check("标注 dirty 帧 -> noncausal", test_dirty)

    # 5. PyBullet 仿真环境
    print("\n[5] PyBullet 仿真环境 (DIRECT 模式)")
    from envs.robot_env import RobotEnv

    def test_env():
        dist = DisturbanceManager(config)
        env  = RobotEnv(config, use_gui=False, disturbance_manager=dist)
        env.connect()
        obs  = env.reset(seed=0)
        act  = np.random.uniform(-0.3, 0.3, size=env.n_actions).astype(np.float32)
        obs2, reward, done, info = env.step(act)
        env.disconnect()
        assert obs2["rgb"].shape == (224, 224, 3), "RGB shape 错误"
        return f"rgb={obs2['rgb'].shape}  reward={reward:.4f}  n_joints={env.n_actions}"

    check("RobotEnv reset+step", test_env)

    print("\n" + "=" * 55)
    print(" 验证完成")
    print("=" * 55)


if __name__ == "__main__":
    main()
