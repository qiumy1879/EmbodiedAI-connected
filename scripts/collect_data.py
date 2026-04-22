"""
collect_data.py — 带因果标注的训练数据采集脚本

运行示例：
    conda activate embodiedAI
    python scripts/collect_data.py --config configs/default.yaml --episodes 200
"""

import argparse
import json
import os
import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm

os.environ.setdefault("MPLBACKEND", "Agg")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.robot_env import RobotEnv
from envs.disturbances.manager import DisturbanceManager
from scripts.causal_labeler import CausalLabeler


def parse_args():
    ap = argparse.ArgumentParser(description="EmbodiedAI 数据采集")
    ap.add_argument("--config",   default="configs/default.yaml")
    ap.add_argument("--episodes", type=int, default=None, help="覆盖配置中的 num_episodes")
    ap.add_argument("--output",   default=None,           help="覆盖输出目录")
    ap.add_argument("--gui",      action="store_true",    help="启用 PyBullet GUI")
    ap.add_argument("--seed",     type=int, default=None)
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_episode(output_dir: Path, ep_id: int, frames: list):
    """将一个 episode 的所有帧保存为 npz + json。"""
    ep_dir = output_dir / f"episode_{ep_id:04d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # 图像数据（numpy 压缩格式）
    rgbs   = np.stack([f["rgb"]          for f in frames])  # (T, H, W, 3)
    depths = np.stack([f["depth"]         for f in frames]) # (T, H, W)
    segs   = np.stack([f["segmentation"]  for f in frames]) # (T, H, W)
    np.savez_compressed(
        ep_dir / "images.npz",
        rgb=rgbs, depth=depths, segmentation=segs,
    )

    # 结构化标注（JSON）
    annotations = []
    for t, frame in enumerate(frames):
        annotations.append({
            "step":               t,
            "causal_features":    frame["causal_features"],
            "noncausal_features": frame["noncausal_features"],
            "label":              frame["label"],   # "causal" | "mixed" | "noncausal"
            "reward":             frame["reward"],
        })

    with open(ep_dir / "annotations.json", "w", encoding="utf-8") as f:
        json.dump({"episode_id": ep_id, "frames": annotations}, f, indent=2)


def collect_episode(
    env: RobotEnv,
    labeler: CausalLabeler,
    steps: int,
    ep_seed: int,
) -> list:
    """运行一个 episode，返回帧列表。"""
    obs = env.reset(seed=ep_seed)
    frames = []

    for _ in range(steps):
        # 随机策略（后续可替换为 RL agent）
        action = np.random.uniform(-0.5, 0.5, size=env.n_actions).astype(np.float32)
        obs, reward, done, info = env.step(action)

        # 因果标注
        causal_feats, noncausal_feats, label = labeler.label(obs, info)

        frames.append({
            "rgb":               obs["rgb"],
            "depth":             obs["depth"],
            "segmentation":      obs["segmentation"],
            "causal_features":   causal_feats,
            "noncausal_features": noncausal_feats,
            "label":             label,
            "reward":            float(reward),
        })

        if done:
            break

    return frames


def main():
    args   = parse_args()
    config = load_config(args.config)
    ccfg   = config["collection"]

    n_episodes = args.episodes or ccfg["num_episodes"]
    steps      = ccfg["steps_per_episode"]
    seed       = args.seed or ccfg.get("seed", 42)
    output_dir = Path(args.output or ccfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[collect_data] episodes={n_episodes}  steps={steps}  seed={seed}")
    print(f"[collect_data] output -> {output_dir.resolve()}")

    disturbances = DisturbanceManager(config)
    labeler      = CausalLabeler(config)
    env          = RobotEnv(config, use_gui=args.gui, disturbance_manager=disturbances)

    env.connect()
    np.random.seed(seed)

    stats = {"causal": 0, "mixed": 0, "noncausal": 0, "total_frames": 0}

    try:
        for ep in tqdm(range(n_episodes), desc="Collecting"):
            ep_seed = seed + ep
            frames  = collect_episode(env, labeler, steps, ep_seed)
            save_episode(output_dir, ep, frames)

            for f in frames:
                stats[f["label"]] += 1
                stats["total_frames"] += 1

    finally:
        env.disconnect()

    # 保存采集统计
    with open(output_dir / "collection_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\n[collect_data] 采集完成!")
    print(f"  总帧数    : {stats['total_frames']}")
    print(f"  因果帧    : {stats['causal']}")
    print(f"  混合帧    : {stats['mixed']}")
    print(f"  非因果帧  : {stats['noncausal']}")


if __name__ == "__main__":
    main()
