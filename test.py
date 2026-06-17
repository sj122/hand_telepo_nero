from pyAgxArm import create_agx_arm_config, ArmModel, NeroFW,AgxArmFactory
import time
cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V111, channel="0",interface="agx_cando")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
#  [-0.02579, -0.412767, 0.15734599999999999, -0.8317541083304176, 0.4792674125976429, -1.3094332713087458]
while True:
    fp = robot.get_flange_pose()
    if fp is not None:
        print(fp.msg)
        print(fp.hz, fp.timestamp)
#robot.set_speed_percent(10)
pose=robot.get_flange_pose()
print("当前位姿：", pose.msg)
# pose.msg[0]-=0.1
# robot.move_p(pose.msg)
# # while True:
# #     tcp = robot.get_tcp_pose()
# #     if tcp is not None:
# #             print(tcp.msg)
# #             print(tcp.hz, tcp.timestamp)
# #     time.sleep(0.02)
# # 等待运动结束（带 5s 超时）
# time.sleep(0.5)
# start_t = time.monotonic()
# while True:
#     status = robot.get_arm_status()
#     if status is not None and status.msg.motion_status == 0:
#         print("已到达目标位置")
#         break
#     if time.monotonic() - start_t > 5.0:
#         print("等待运动结束超时（5s）")
#         break
#     time.sleep(0.1)