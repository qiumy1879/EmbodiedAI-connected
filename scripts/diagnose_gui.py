"""
diagnose_gui.py — PyBullet GUI 问题诊断
在 Miniforge Prompt 中运行:
    conda activate embodiedAI
    cd d:\Desktop\EmbodiedAI
    python scripts/diagnose_gui.py
"""
import sys
import os

print("=" * 50)
print("PyBullet GUI 诊断")
print("=" * 50)

# 1. Python 信息
print(f"\nPython: {sys.version}")
print(f"平台:   {sys.platform}")
print(f"前缀:   {sys.prefix}")

# 2. 显示器 / 显卡
print("\n[1] 检查显示环境")
try:
    import ctypes
    user32 = ctypes.windll.user32
    w = user32.GetSystemMetrics(0)
    h = user32.GetSystemMetrics(1)
    print(f"  屏幕分辨率: {w} x {h}")
except Exception as e:
    print(f"  获取屏幕信息失败: {e}")

# 3. OpenGL
print("\n[2] 检查 OpenGL")
try:
    from OpenGL.GL import glGetString, GL_VERSION, GL_RENDERER, GL_VENDOR
    # 需要先创建上下文，跳过
    print("  pyopengl 可导入 (OK)")
except ImportError:
    print("  pyopengl 未安装 -> 尝试: pip install pyopengl")
except Exception as e:
    print(f"  OpenGL 异常: {e}")

# 4. PyBullet DIRECT 模式
print("\n[3] PyBullet DIRECT 模式")
try:
    import pybullet as p
    cid = p.connect(p.DIRECT)
    print(f"  DIRECT 连接成功, client={cid}")
    p.disconnect(cid)
except Exception as e:
    print(f"  DIRECT 失败: {e}")

# 5. PyBullet GUI 模式（带超时保护）
print("\n[4] PyBullet GUI 模式 (3秒超时)")
try:
    import threading
    import time
    result = {"cid": None, "error": None}

    def try_gui():
        try:
            import pybullet as p
            cid = p.connect(p.GUI)
            result["cid"] = cid
            time.sleep(1)
            p.disconnect(cid)
        except Exception as e:
            result["error"] = str(e)

    t = threading.Thread(target=try_gui, daemon=True)
    t.start()
    t.join(timeout=5)

    if result["cid"] is not None:
        print(f"  GUI 连接成功! client={result['cid']}")
    elif result["error"]:
        print(f"  GUI 失败: {result['error']}")
    else:
        print("  GUI 超时 (5s) -> 窗口卡死，OpenGL上下文无法在子线程创建")
        print("  解决方案: 见下方建议")
except Exception as e:
    print(f"  测试异常: {e}")

# 6. EGL / 离屏渲染
print("\n[5] 检查离屏渲染选项")
try:
    import pybullet as p
    # 尝试 EGL (Linux only)
    print("  注: EGL 渲染仅 Linux 支持")
    print("  Windows 替代方案: p.GUI_SERVER 或 p.SHARED_MEMORY")
except Exception as e:
    print(f"  {e}")

# 7. 驱动信息
print("\n[6] GPU / 驱动信息")
try:
    import subprocess
    result2 = subprocess.run(
        ["wmic", "path", "win32_VideoController", "get", "name,DriverVersion"],
        capture_output=True, text=True, timeout=5
    )
    print(result2.stdout.strip())
except Exception as e:
    print(f"  获取GPU信息失败: {e}")

print("\n" + "=" * 50)
print("诊断完成")
print("=" * 50)
print("""
常见解决方案：
  A) 如果 GUI 超时:
     -> 必须在主线程运行，不能用 subprocess/thread
     -> 在 Miniforge Prompt 直接运行: python scripts/debug_gui.py

  B) 如果报 OpenGL 错误:
     -> pip install pyopengl pyopengl-accelerate

  C) 如果是远程桌面/虚拟机:
     -> 启用 3D 加速，或改用 p.DIRECT + 截图方式调试

  D) 驱动问题:
     -> 更新显卡驱动
     -> conda install -c conda-forge freeglut
""")
