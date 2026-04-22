"""
debug_render.py — 无 GUI 可视化调试（DIRECT 模式截图）

不需要 OpenGL 窗口，直接把仿真画面保存为 PNG。

运行:
    conda activate embodiedAI
    cd d:\Desktop\EmbodiedAI
    python scripts/debug_render.py
"""

import sys
import os
import numpy as np
import yaml
from pathlib import Path

sys.path.insert(0, ".")
os.environ["MPLBACKEND"] = "Agg"

import pybullet as p
import pybullet_data
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def load_config():
    with open("configs/default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def render_frame(cid, W=224, H=224, fov=60,
                 cam_dist=1.2, cam_yaw=45, cam_pitch=-30,
                 cam_target=(0.5, 0.0, 0.3)):
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cam_target,
        distance=cam_dist, yaw=cam_yaw,
        pitch=cam_pitch, roll=0, upAxisIndex=2,
        physicsClientId=cid,
    )
    proj = p.computeProjectionMatrixFOV(
        fov=fov, aspect=W/H, nearVal=0.01, farVal=10.0,
        physicsClientId=cid,
    )
    _, _, rgb_raw, depth_raw, seg_raw = p.getCameraImage(
        W, H, view, proj,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=cid,
    )
    rgb   = np.array(rgb_raw,   dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
    depth = np.array(depth_raw, dtype=np.float32).reshape(H, W)
    seg   = np.array(seg_raw,   dtype=np.int32).reshape(H, W)
    near, far = 0.01, 10.0
    depth = far * near / (far - (far - near) * depth)
    return rgb, depth, seg


def save_grid(frames_data, output_path):
    n = len(frames_data)
    fig = plt.figure(figsize=(16, 4 * n))
    gs  = gridspec.GridSpec(n, 4, figure=fig)
    for i, fd in enumerate(frames_data):
        rgb, depth, seg, title = fd["rgb"], fd["depth"], fd["seg"], fd["title"]
        ax = fig.add_subplot(gs[i, 0]); ax.imshow(rgb);                  ax.set_title(f"{title} RGB");         ax.axis("off")
        ax = fig.add_subplot(gs[i, 1]); ax.imshow(depth, cmap="plasma"); ax.set_title(f"{title} Depth");       ax.axis("off")
        ax = fig.add_subplot(gs[i, 2]); ax.imshow(seg,   cmap="tab20");  ax.set_title(f"{title} Segmentation");ax.axis("off")
        ax = fig.add_subplot(gs[i, 3])
        valid = depth[depth < 9.0].flatten()
        ax.hist(valid, bins=50, color="steelblue", edgecolor="none")
        ax.set_title(f"{title} Depth Hist"); ax.set_xlabel("depth (m)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  saved: {output_path}")


def _writer_thread_func(q, out_dir, save_png_grid):
    frames = []
    while True:
        item = q.get()
        if item is None:
            break
        name, data = item
        if name.endswith('.npz'):
            np.savez_compressed(out_dir / name, **data)
        elif name.endswith('.png'):
            # single image
            from imageio import imwrite
            imwrite(str(out_dir / name), data)
        else:
            # accumulate for grid
            frames.append(data)
    # optionally save grid
    if save_png_grid and frames:
        save_grid(frames, out_dir / "debug_scenes.png")


def main():
    import argparse
    from queue import Queue
    import threading

    ap = argparse.ArgumentParser(description="Headless debug renderer (DIRECT, tiny renderer)")
    ap.add_argument("--out", default="data/debug", help="output directory")
    ap.add_argument("--save-grid", action="store_true", help="save combined grid PNG")
    ap.add_argument("--no-save", action="store_true", help="don't write files (dry run)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    config = load_config()
    sc = config["scene"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # writer thread
    q = Queue()
    writer = None
    if not args.no_save:
        writer = threading.Thread(target=_writer_thread_func, args=(q, out, args.save_grid), daemon=True)
        writer.start()

    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF(sc["robot_urdf"], basePosition=[0, 0, 0], useFixedBase=True)
    cube = p.loadURDF(sc["object_urdf"], basePosition=[0.55, 0.1, 0.05])
    ctrl = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] != p.JOINT_FIXED]
    print(f"可控关节: {len(ctrl)} 个")

    np.random.seed(args.seed)

    # scene 1: normal
    for _ in range(30):
        p.stepSimulation(physicsClientId=cid)
    rgb1, dep1, seg1 = render_frame(cid)
    print("场景1 正常场景 OK")

    # scene 2: occluders
    for i in range(3):
        vs = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06] * 3,
                                  rgbaColor=[1.0, 0.3 * i, 0.0, 0.9], physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1,
                          baseVisualShapeIndex=vs,
                          basePosition=[0.4 + i * 0.1, 0.0, 0.35], physicsClientId=cid)
    for _ in range(10):
        p.stepSimulation(physicsClientId=cid)
    rgb2, dep2, seg2 = render_frame(cid)
    print("场景2 遮挡物 OK")

    # scene 3: top view
    rgb3, dep3, seg3 = render_frame(cid, cam_pitch=-89, cam_dist=1.0)
    print("场景3 顶视图 OK")

    # scene 4: arm moved
    for jid in ctrl:
        p.resetJointState(robot, jid, np.random.uniform(-0.8, 0.8), physicsClientId=cid)
    for _ in range(60):
        p.stepSimulation(physicsClientId=cid)
    rgb4, dep4, seg4 = render_frame(cid)
    print("场景4 机械臂运动 OK")

    p.disconnect(cid)

    frames = [
        {"rgb": rgb1, "depth": dep1, "seg": seg1, "title": "1.Normal"},
        {"rgb": rgb2, "depth": dep2, "seg": seg2, "title": "2.Occlusion"},
        {"rgb": rgb3, "depth": dep3, "seg": seg3, "title": "3.TopView"},
        {"rgb": rgb4, "depth": dep4, "seg": dep4, "title": "4.ArmMoved"},
    ]

    if args.no_save:
        print("完成 (dry run, 未写入文件)")
        return

    # push results to writer thread: save combined npz and request grid
    q.put(("debug_signals.npz", {
        "rgb1": frames[0]["rgb"], "depth1": frames[0]["depth"], "seg1": frames[0]["seg"],
        "rgb2": frames[1]["rgb"], "depth2": frames[1]["depth"], "seg2": frames[1]["seg"],
        "rgb3": frames[2]["rgb"], "depth3": frames[2]["depth"], "seg3": frames[2]["seg"],
        "rgb4": frames[3]["rgb"], "depth4": frames[3]["depth"], "seg4": frames[3]["seg"],
    }))

    # send frames to grid saver
    for f in frames:
        q.put(("frame", f))

    # stop writer
    q.put(None)
    writer.join(timeout=5)

    print("\n完成! 输出目录:")
    print(f"  {out.resolve()}")


if __name__ == "__main__":
    main()
