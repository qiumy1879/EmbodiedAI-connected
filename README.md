# EmbodiedAI — 具身智能研究平台

本项目是一个面向**具身智能（Embodied AI）**的研究与实验平台，基于 PyBullet 物理引擎，结合深度学习与强化学习，探索智能体在仿真环境中的感知、规划与控制能力。

---
---

## 环境配置

### 前置要求

- [Miniforge](https://github.com/conda-forge/miniforge) 或 Anaconda
- Python 3.10
- Windows 10 / Ubuntu 20.04+

### 快速创建 Conda 环境

```bash
conda env create -f environment.yml
conda activate embodiedAI
```

环境文件已包含多数常用依赖（`pybullet`、`numpy`、`pillow` 等）。若要运行额外脚本（如流式预览与数据采集），请确保安装 `flask` 与 `tqdm`（已包含）。

### 可选（pip）扩展包

部分包建议通过 `pip` 安装（在 Conda 环境内）：

```bash
pip install stable-baselines3 gymnasium open3d roboticstoolbox-python
```

### 验证安装

```python
import pybullet as p
import numpy as np
print("PyBullet version:", p.getAPIVersion())
print("环境配置成功！")
```

---
```python
import pybullet as p
import numpy as np
print("PyBullet version:", p.getAPIVersion())
print("环境配置成功！")
```

---

## 依赖库说明

| 库 | 版本 | 用途 |
|---|---|---|
| `pybullet` | 3.25 | 物理仿真引擎（刚体、关节、碰撞） |
| `numpy` | 2.2.5 | 数值计算、矩阵运算 |
| `scipy` | 1.15.3 | 科学计算、优化算法 |
| `pandas` | 2.3.3 | 数据管理与分析 |
| `matplotlib` | 3.10.8 | 数据可视化、轨迹绘图 |
| `scikit-learn` | 1.7.2 | 机器学习算法 |
| `pillow` / `imageio` | - | 图像处理、视频帧读写 |
| `jupyterlab` | 4.5.3 | 交互式实验笔记本 |
| `pyqt` | 6.10.2 | GUI 支持（PyBullet 可视化窗口） |
| `tqdm` | 4.67.3 | 训练进度显示 |

---

## 项目结构（当前）

```
EmbodiedAI/
├── envs/               # 仿真环境与任务定义（RobotEnv 等）
├── agents/             # 智能体策略（rl/ ...）
├── assets/             # URDF 模型、纹理资源
├── notebooks/          # Jupyter 实验笔记
├── scripts/            # 运行 / 采集 / 可视化脚本（见下文）
├── configs/            # 配置文件（默认配置: configs/default.yaml）
├── data/               # 采集的数据（raw/ processed/）
├── environment.yml     # Conda 环境配置
└── README.md
```

---

## 快速开始

### 启动 PyBullet 仿真（Hello World）

```python
import pybullet as p
import pybullet_data
import time

# 启动 GUI 模式
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# 加载地面和机器人
p.loadURDF("plane.urdf")
robot = p.loadURDF("r2d2.urdf", [0, 0, 0.5])

# 运行仿真
for _ in range(500):
    p.stepSimulation()
    time.sleep(1./240.)

p.disconnect()
```

### 启动 JupyterLab

```bash
conda activate embodiedAI
jupyter lab
```

---

## 项目进展

- `envs/robot_env.py`：已实现基础仿真环境与接口（`reset()`, `step()` 等）。
- `envs/disturbances/`：扰动管理模块（光照、遮挡等）已部分实现。
- `scripts/collect_data.py`：支持按配置采集带因果标注的数据并保存为 `episode_xxxx` 目录（包含 `images.npz` + `annotations.json`）。
- `scripts/stream_render.py`：提供无 GUI 时的 HTTP MJPEG 流预览接口（基于 Flask），可在浏览器实时查看仿真画面。

## 关键脚本与使用示例

- 数据采集：

    ```bash
    conda activate embodiedAI
    python scripts/collect_data.py --config configs/default.yaml --episodes 200 --output data/raw
    # 可加 --gui 启动 PyBullet GUI 以便调试
    ```

- 实时画面流（无 GUI）：

    ```bash
    conda activate embodiedAI
    python scripts/stream_render.py --host 0.0.0.0 --port 5000 --width 640 --height 480
    # 在浏览器中打开 http://localhost:5000/ 查看 MJPEG 实时流
    ```

- 验证环境：使用 `scripts/verify_env.py`（检查依赖与基本功能）。

## 数据目录说明

- `data/raw/episode_XXXX/`：每个 episode 包含 `images.npz`（rgb/depth/segmentation）与 `annotations.json`（因果标签与帧级信息）。

---

## 待安装（可选，按需添加）

根据项目进展，后续可考虑安装：

```bash
# 强化学习框架
pip install stable-baselines3 gymnasium

# 深度学习（GPU 版本）
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# 机器人学
pip install roboticstoolbox-python

# 点云处理
pip install open3d
```

---

## 参考资源

- [PyBullet 官方文档](https://pybullet.org/wordpress/)
- [PyBullet Quickstart Guide](https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA)
- [Gymnasium (OpenAI Gym 继任者)](https://gymnasium.farama.org/)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)

---

## License

MIT License
