# Nero Hand Tracking MVP

## 功能

- 从 `Intel RealSense D435` 读取对齐后的彩色图和深度图
- 使用 `MediaPipe Hands` 检测单手
- `握拳 3 秒` 标定手势原点
- `张开手` 时根据手掌 3D 位移控制 `Nero` 末端 `x/y/z`
- 其他手势暂停跟随

## 依赖

- Python 3.10+
- `opencv-python`
- `mediapipe`
- `numpy`
- `pyrealsense2`
- `pyAgxArm`
- Windows 下可用的 `agx_cando` 驱动环境

## 运行

```powershell
python .\run_hand_tracking_mvp.py
```

## 稳定版

如果你更在意“少抖动、少抽动、动作更稳”，可以运行稳定版：

```powershell
python .\run_hand_tracking_mvp_stable.py
```

稳定版会保留原来的机械臂速度百分比，但会通过更强的手掌位置滤波、更大的死区、更小的单步位移和更低的命令刷新频率来换取更平稳的跟随效果。

## 交互

- `FIST` 保持 3 秒：记录手势原点
- `OPEN_HAND`：开始跟随
- 其他手势：暂停下发位置命令
- `q`：退出程序

## 当前限制

- 当前只做末端平移，不做姿态跟随
- 当前只保留夹爪接口，不包含夹爪硬件实现
- `NeroFW.V111` 下控制频率有限，平滑度取决于 `move_p()` 的响应
