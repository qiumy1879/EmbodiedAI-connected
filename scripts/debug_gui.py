"""
debug_gui.py — PyBullet GUI 调试脚本

必须在系统终端（PowerShell / CMD）中运行，不能在 Cursor 内置终端运行：

    conda activate embodiedAI
    cd d:\Desktop\EmbodiedAI
    python scripts/debug_gui.py

按 Q 或关闭窗口退出。
"""

import sys
import time
import numpy as np
import pybullet as p
import pybullet_data
import yaml

sys.path.insert(0, ".")


def load_config(path="configs/default.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    sc = config["scene"]

    print("[debug_gui] 连接 PyBullet GUI ...")
    cid = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    # 相机视角
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.5, 0.0, 0.3],
    )

    # 关闭默认的 GUI 面板（更干净）
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

    # 加载场景
    plane  = p.loadURDF("plane.urdf")
    robot  = p.loadURDF(sc["robot_urdf"], basePosition=[0, 0, 0], useFixedBase=True)
    cube   = p.loadURDF(sc["object_urdf"], basePosition=[0.55, 0.1, 0.05])

    n_joints = p.getNumJoints(robot)
    ctrl_joints = [
        j for j in range(n_joints)
        if p.getJointInfo(robot, j)[2] != p.JOINT_FIXED
    ]
    print(f"[debug_gui] 机器人关节数: {n_joints}, 可控关节: {len(ctrl_joints)}")

    # ---- 调试滑块：手动控制每个关节 ----
    sliders = []
    for jid in ctrl_joints:
        name = p.getJointInfo(robot, jid)[1].decode()
        sid  = p.addUserDebugParameter(name, -2.0, 2.0, 0.0)
        sliders.append((jid, sid))

    # ---- 干扰演示：光照强度滑块 ----
    light_slider = p.addUserDebugParameter("LightIntensity", 0.0, 3.0, 1.0)

    # ---- 遮挡演示：随机遮挡物 ----
    occluder_ids = []
    for _ in range(2):
        vs = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.05, 0.05, 0.05],
            rgbaColor=[np.random.rand(), np.random.rand(), np.random.rand(), 0.7],
        )
        oid = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vs,
            basePosition=[
                np.random.uniform(0.3, 0.7),
                np.random.uniform(-0.2, 0.2),
                np.random.uniform(0.3, 0.6),
            ],
        )
        occluder_ids.append(oid)

    print("[debug_gui] 场景已加载。拖动滑块控制关节和光照。按 Ctrl+C 退出。")
    print("[debug_gui] 注意: 请在系统 PowerShell 窗口中运行此脚本。")

    step = 0
    try:
        while True:
            # 读取关节滑块
            for jid, sid in sliders:
                target = p.readUserDebugParameter(sid)
                p.setJointMotorControl2(
                    robot, jid,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=target,
                    force=500,
                )

            # 遮挡物漂移
            for oid in occluder_ids:
                pos, orn = p.getBasePositionAndOrientation(oid)
                drift = np.random.normal(0, 0.002, 3)
                new_pos = [
                    float(np.clip(pos[0] + drift[0], 0.2, 0.8)),
                    float(np.clip(pos[1] + drift[1], -0.3, 0.3)),
                    float(np.clip(pos[2] + drift[2], 0.2, 0.7)),
                ]
                p.resetBasePositionAndOrientation(oid, new_pos, orn)

            p.stepSimulation()

            # 每 240 步打印一次状态
            if step % 240 == 0:
                cube_pos, _ = p.getBasePositionAndOrientation(cube)
                print(f"  step={step:6d}  cube_pos={[round(v,3) for v in cube_pos]}")

            step += 1
            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("\n[debug_gui] 退出。")
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
