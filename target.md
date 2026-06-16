## 描述
这个文件描述了当前的需求以及一些项目背景
## 背景
使用的机械臂是nero，版本是v111，开发环境是windows，
初始化参考以下代码：
from pyAgxArm import create_agx_arm_config, ArmModel, NeroFW,AgxArmFactory
cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V111, channel="0",interface="agx_cando")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
robot.set_speed_percent(40)

## 资料 
D:\robot_arm\nero_api.md 下是机械臂的api 参考，你可以通过调用里面的api来控制机械臂

<!-- ## 目标
D:\robot_arm\handpose_det 这个项目里是用手势控制piper机械臂，但是是在linux下的ros实现的，我现在需要在windows下面复现，同时使用的机械臂型号是nero，相机是realsense d435，现在你先看下这个项目，告诉我他实现的效果，已经如果要完成我的目标，工作量大吗，容易搞吗 -->