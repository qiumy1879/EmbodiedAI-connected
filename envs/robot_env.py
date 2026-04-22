"""
RobotEnv — PyBullet 基础仿真环境
支持 RGB/Depth/SegMask 渲染，以及可插拔的干扰模块。
"""

import time
import numpy as np
import pybullet as p
import pybullet_data
from typing import Dict, Optional, Tuple


class RobotEnv:
    """
    基于 PyBullet 的具身智能基础环境。
    提供：关节控制、相机渲染、状态观测、干扰注入接口。
    """

    # 相机默认参数
    CAM_TARGET   = [0.5, 0.0, 0.3]
    CAM_DISTANCE = 1.2
    CAM_YAW      = 45
    CAM_PITCH    = -30

    def __init__(
        self,
        config: dict,
        use_gui: bool = False,
        disturbance_manager=None,
    ):
        self.cfg   = config
        self.gui   = use_gui
        self.dist  = disturbance_manager   # 干扰管理器（可为 None）

        self.W = config["simulation"]["render_width"]
        self.H = config["simulation"]["render_height"]
        self.fov = config["simulation"]["camera_fov"]
        self.dt  = config["simulation"]["timestep"]

        self._client   = None
        self._robot_id = None
        self._obj_id   = None
        self._plane_id = None
        self._n_joints = 0
        self._controllable_joints = []

        # 光照状态（因果标注用）
        self._light_direction = [1, 1, 1]
        self._light_color     = [1, 1, 1]

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def connect(self):
        """启动物理引擎。"""
        mode = p.GUI if self.gui else p.DIRECT
        self._client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self._client)
        p.setTimeStep(self.dt, physicsClientId=self._client)
        gx, gy, gz = self.cfg["simulation"]["gravity"]
        p.setGravity(gx, gy, gz, physicsClientId=self._client)

    def disconnect(self):
        if self._client is not None:
            p.disconnect(self._client)
            self._client = None

    def reset(self, seed: Optional[int] = None) -> Dict:
        """重置场景，返回初始观测。"""
        if seed is not None:
            np.random.seed(seed)

        p.resetSimulation(physicsClientId=self._client)
        p.setGravity(*self.cfg["simulation"]["gravity"], physicsClientId=self._client)
        p.setTimeStep(self.dt, physicsClientId=self._client)

        self._load_scene()

        # 通知干扰管理器重置
        if self.dist is not None:
            self.dist.reset(self._client)

        # 稳定几步
        for _ in range(10):
            p.stepSimulation(physicsClientId=self._client)

        return self._get_obs()

    # ------------------------------------------------------------------
    # 场景加载
    # ------------------------------------------------------------------

    def _load_scene(self):
        """加载地面、机器人、目标物体。"""
        sc = self.cfg["scene"]
        cid = self._client

        self._plane_id = p.loadURDF(sc["plane_urdf"],  physicsClientId=cid)

        # Kuka iiwa 机械臂
        self._robot_id = p.loadURDF(
            sc["robot_urdf"],
            basePosition=[0, 0, 0],
            useFixedBase=True,
            physicsClientId=cid,
        )

        # 统计可控关节
        self._n_joints = p.getNumJoints(self._robot_id, physicsClientId=cid)
        self._controllable_joints = [
            j for j in range(self._n_joints)
            if p.getJointInfo(self._robot_id, j, physicsClientId=cid)[2] != p.JOINT_FIXED
        ]

        # 随机初始关节角
        for jid in self._controllable_joints:
            angle = np.random.uniform(-0.5, 0.5)
            p.resetJointState(self._robot_id, jid, angle, physicsClientId=cid)

        # 目标物体（小立方体）
        obj_x = np.random.uniform(0.4, 0.7)
        obj_y = np.random.uniform(-0.2, 0.2)
        self._obj_id = p.loadURDF(
            sc["object_urdf"],
            basePosition=[obj_x, obj_y, 0.05],
            physicsClientId=cid,
        )

    # ------------------------------------------------------------------
    # 动作 & 仿真步进
    # ------------------------------------------------------------------

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        执行一步控制。
        action: 目标关节角数组，shape=(n_controllable_joints,)
        返回: (obs, reward, done, info)
        """
        cid = self._client

        # 关节 PD 控制
        for idx, jid in enumerate(self._controllable_joints):
            if idx < len(action):
                p.setJointMotorControl2(
                    self._robot_id, jid,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=action[idx],
                    force=500,
                    physicsClientId=cid,
                )

        # 应用干扰（每步）
        if self.dist is not None:
            self.dist.step(self._client, self._robot_id, self._obj_id)

        p.stepSimulation(physicsClientId=cid)

        obs  = self._get_obs()
        info = self._get_info()
        reward = self._compute_reward()
        done   = False

        return obs, reward, done, info

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _get_obs(self) -> Dict:
        """返回多模态观测字典。"""
        rgb, depth, seg = self._render_camera()
        joints = self._get_joint_states()
        ee     = self._get_ee_pose()
        obj    = self._get_object_pose()

        return {
            "rgb":               rgb,        # (H, W, 3)  uint8
            "depth":             depth,       # (H, W)     float32
            "segmentation":      seg,         # (H, W)     int32
            "joint_positions":   joints["positions"],
            "joint_velocities":  joints["velocities"],
            "ee_position":       ee["position"],
            "ee_orientation":    ee["orientation"],
            "object_position":   obj["position"],
            "object_orientation":obj["orientation"],
        }

    def _get_info(self) -> Dict:
        """返回用于因果标注的扩展信息（含干扰状态）。"""
        info = {
            "light_direction": list(self._light_direction),
            "light_color":     list(self._light_color),
        }
        if self.dist is not None:
            info.update(self.dist.get_state())
        return info

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------

    def _render_camera(self):
        """渲染 RGB、深度、语义分割图。"""
        cid = self._client

        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self.CAM_TARGET,
            distance=self.CAM_DISTANCE,
            yaw=self.CAM_YAW,
            pitch=self.CAM_PITCH,
            roll=0,
            upAxisIndex=2,
            physicsClientId=cid,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=self.W / self.H,
            nearVal=0.01,
            farVal=10.0,
            physicsClientId=cid,
        )

        _, _, rgb_raw, depth_raw, seg_raw = p.getCameraImage(
            width=self.W,
            height=self.H,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=cid,
        )

        rgb   = np.array(rgb_raw,   dtype=np.uint8).reshape(self.H, self.W, 4)[:, :, :3]
        depth = np.array(depth_raw, dtype=np.float32).reshape(self.H, self.W)
        seg   = np.array(seg_raw,   dtype=np.int32).reshape(self.H, self.W)

        # 将 depth buffer 转换为真实深度 (m)
        near, far = 0.01, 10.0
        depth = far * near / (far - (far - near) * depth)

        return rgb, depth, seg

    # ------------------------------------------------------------------
    # 状态辅助函数
    # ------------------------------------------------------------------

    def _get_joint_states(self) -> Dict:
        cid = self._client
        states = [p.getJointState(self._robot_id, j, physicsClientId=cid)
                  for j in self._controllable_joints]
        positions  = np.array([s[0] for s in states], dtype=np.float32)
        velocities = np.array([s[1] for s in states], dtype=np.float32)
        return {"positions": positions, "velocities": velocities}

    def _get_ee_pose(self) -> Dict:
        """末端执行器位姿（最后一个可控关节的 link state）。"""
        cid = self._client
        last_link = self._controllable_joints[-1] if self._controllable_joints else 0
        ls = p.getLinkState(self._robot_id, last_link, physicsClientId=cid)
        return {
            "position":    np.array(ls[4], dtype=np.float32),
            "orientation": np.array(ls[5], dtype=np.float32),  # quaternion
        }

    def _get_object_pose(self) -> Dict:
        cid = self._client
        pos, orn = p.getBasePositionAndOrientation(self._obj_id, physicsClientId=cid)
        return {
            "position":    np.array(pos, dtype=np.float32),
            "orientation": np.array(orn, dtype=np.float32),
        }

    def _compute_reward(self) -> float:
        """简单奖励：末端执行器与目标物体的负距离。"""
        ee  = self._get_ee_pose()["position"]
        obj = self._get_object_pose()["position"]
        return -float(np.linalg.norm(ee - obj))

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def n_actions(self) -> int:
        return len(self._controllable_joints)

    @property
    def client_id(self) -> int:
        return self._client
