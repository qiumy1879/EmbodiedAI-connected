"""
stream_render.py — 在无 GUI 的情况下通过 HTTP 实时预览仿真画面

用法示例:
  conda activate embodiedAI
  python scripts/stream_render.py --host 0.0.0.0 --port 5000 --width 640 --height 480

在浏览器中打开 http://localhost:5000/ 以查看实时画面（MJPEG）。

依赖: Flask, Pillow
  pip install flask pillow
"""

import argparse
import threading
import time
import math
import io
from pathlib import Path

from flask import Flask, Response, render_template_string

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image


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
        fov=fov, aspect=W / H, nearVal=0.01, farVal=10.0,
        physicsClientId=cid,
    )
    _, _, rgb_raw, depth_raw, seg_raw = p.getCameraImage(
        W, H, view, proj,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=cid,
    )
    rgb = np.array(rgb_raw, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
    return rgb


HTML = """
<!doctype html>
<html>
  <head>
    <title>EmbodiedAI Stream</title>
  </head>
  <body>
    <h3>EmbodiedAI 仿真实时画面</h3>
    <img src="/video_feed" style="max-width:100%;height:auto;" />
  </body>
</html>
"""


def start_pybullet_loop(cfg, frame_holder, stop_event):
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(cfg.timestep)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF(cfg.robot_urdf, basePosition=[0, 0, 0], useFixedBase=True)
    p.loadURDF(cfg.object_urdf, basePosition=[0.55, 0.1, 0.05])

    # identify controllable joints
    joint_indices = []
    for j in range(p.getNumJoints(robot, physicsClientId=cid)):
        info = p.getJointInfo(robot, j, physicsClientId=cid)
        jointType = info[2]
        # revolute/prismatic joints (not fixed)
        if jointType != p.JOINT_FIXED:
            joint_indices.append(j)

    start_time = time.time()

    # Warmup
    for _ in range(30):
        p.stepSimulation(physicsClientId=cid)

    try:
        while not stop_event.is_set():
            # apply simple sinusoidal position commands to joints
            t = time.time() - start_time
            for idx, j in enumerate(joint_indices):
                target = cfg.motion_amp * math.sin(2 * math.pi * cfg.motion_freq * t + idx * 0.3)
                p.setJointMotorControl2(robot, j, p.POSITION_CONTROL, targetPosition=target, force=200)

            # step simulation a few times to advance
            for _ in range(cfg.steps_per_frame):
                p.stepSimulation(physicsClientId=cid)

            img = render_frame(cid, W=cfg.width, H=cfg.height,
                               fov=cfg.fov, cam_dist=cfg.cam_dist,
                               cam_yaw=cfg.cam_yaw, cam_pitch=cfg.cam_pitch,
                               cam_target=cfg.cam_target)
            # store latest frame
            frame_holder['frame'] = img
            time.sleep(cfg.interval)
    finally:
        p.disconnect(cid)


def gen_mjpeg(frame_holder, stop_event):
    while not stop_event.is_set():
        frame = frame_holder.get('frame')
        if frame is None:
            time.sleep(0.01)
            continue
        im = Image.fromarray(frame)
        buf = io.BytesIO()
        im.save(buf, format='JPEG')
        jpg = buf.getvalue()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5000)
    ap.add_argument('--width', type=int, default=400)
    ap.add_argument('--height', type=int, default=300)
    ap.add_argument('--fov', type=float, default=60.0)
    ap.add_argument('--cam-dist', type=float, default=1.2)
    ap.add_argument('--cam-yaw', type=float, default=45.0)
    ap.add_argument('--cam-pitch', type=float, default=-30.0)
    ap.add_argument('--steps-per-frame', type=int, default=2)
    ap.add_argument('--interval', type=float, default=0.033, help='seconds between frames (~30fps)')
    ap.add_argument('--motion-amp', type=float, default=0.5, help='joint motion amplitude (rad)')
    ap.add_argument('--motion-freq', type=float, default=0.2, help='joint motion frequency (Hz)')
    args = ap.parse_args()

    # cfg object
    class Cfg:
        pass

    cfg = Cfg()
    cfg.width = args.width
    cfg.height = args.height
    cfg.fov = args.fov
    cfg.cam_dist = args.cam_dist
    cfg.cam_yaw = args.cam_yaw
    cfg.cam_pitch = args.cam_pitch
    cfg.cam_target = (0.5, 0.0, 0.3)
    cfg.steps_per_frame = args.steps_per_frame
    cfg.interval = args.interval
    cfg.motion_amp = args.motion_amp
    cfg.motion_freq = args.motion_freq
    cfg.timestep = 1.0 / 240.0
    # urdf paths relative to pybullet search path
    cfg.robot_urdf = 'kuka_iiwa/model.urdf'
    cfg.object_urdf = 'cube_small.urdf'
    cfg.width = args.width
    cfg.height = args.height

    frame_holder = {'frame': None}
    stop_event = threading.Event()

    t = threading.Thread(target=start_pybullet_loop, args=(cfg, frame_holder, stop_event), daemon=True)
    t.start()

    app = Flask(__name__)

    @app.route('/')
    def index():
        return render_template_string(HTML)

    @app.route('/video_feed')
    def video_feed():
        return Response(gen_mjpeg(frame_holder, stop_event), mimetype='multipart/x-mixed-replace; boundary=frame')

    try:
        print(f"Starting stream on http://{args.host}:{args.port}/")
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        stop_event.set()


if __name__ == '__main__':
    main()
