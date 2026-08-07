#!/usr/bin/env python3
"""
多无人机 PX4 SITL Gazebo 仿真启动文件。
一键启动所有 PX4 实例 + MicroXRCEAgent，替代手动开多个终端窗口。

用法:
    ros2 launch formation_change sitl_multi_drone.launch.py

配置:
    修改下方 DRONE_IDS 和 SPAWN_POSES 即可。
    只启动一个 MicroXRCEAgent（udp4 -p 8888），PX4 多实例通过不同 namespace 区分。
"""
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction


# ================================================================
# 配置区域 — 在此修改无人机列表和初始位置
# ================================================================
DRONE_IDS = [1, 2, 4, 5, 6, 7]

SPAWN_POSES = {
    1: (0, 0),
    2: (2, 0),
    4: (0, 2),
    5: (2, 2),
    6: (0, 4),
    7: (2, 4),
}

PX4_DIR = os.path.expanduser('~/PX4-Autopilot')
PX4_BIN = os.path.join(PX4_DIR, 'build/px4_sitl_default/bin/px4')
# ================================================================


def generate_launch_description():
    ld = LaunchDescription()
    base_env = os.environ.copy()
    # base_env = {
    #     'HOME': os.path.expanduser('~'),
    #     'PATH': os.environ.get('PATH', ''),
    #     'SHELL': os.environ.get('SHELL', '/bin/bash'),
    #     # 显示相关
    #     'DISPLAY': os.environ.get('DISPLAY', ''),
    #     'XAUTHORITY': os.environ.get('XAUTHORITY', ''),
    #     'WAYLAND_DISPLAY': os.environ.get('WAYLAND_DISPLAY', ''),
    #     'XDG_RUNTIME_DIR': os.environ.get('XDG_RUNTIME_DIR', ''),
    #     'QT_QPA_PLATFORM': os.environ.get('QT_QPA_PLATFORM', ''),
    #     'GDK_BACKEND': os.environ.get('GDK_BACKEND', ''),
    #     # ROS domain id
    #     'ROS_DOMAIN_ID': os.environ.get('ROS_DOMAIN_ID', ''),

    #     'GALLIUM_DRIVER': 'd3d12',                # WSL2 下通用 GPU 加速
    #     '__GLX_VENDOR_LIBRARY_NAME': 'nvidia',    # 强制使用 NVIDIA 驱动（如果你有）
    #     'QT_X11_NO_MITSHM': '1',                  # 防止 X11 共享内存问题
    #     'GZ_RENDERING_ENGINE_GUESS': 'ogre2',     # 若需指定渲染引擎
    # }

    # ---- MicroXRCEAgent（只需一个，监听 8888） ----
    agent = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        env=base_env,
        name='uxrce_agent',
        output='screen',
        shell=False,
    )
    ld.add_action(agent)

    # ---- 各 PX4 实例 ----
    for i, drone_id in enumerate(DRONE_IDS):
        pose = SPAWN_POSES.get(drone_id, (0, 0))

        env = dict(base_env)
        env['PX4_SYS_AUTOSTART'] = '4001'
        env['PX4_SIM_MODEL'] = 'gz_x500'
        env['PX4_GZ_MODEL_POSE'] = f'{pose[0]},{pose[1]}'

        # 后续实例附加到已有 Gazebo
        if i > 0:
            env['PX4_GZ_STANDALONE'] = '1'

        px4_process = ExecuteProcess(
            cmd=[PX4_BIN, '-i', str(drone_id)],
            env=env,
            name=f'px4_sitl_{drone_id}',
            output='screen',
            shell=False,
        )

        if i == 0:
            ld.add_action(TimerAction(period=2.0, actions=[px4_process]))
        else:
            delay = 6.0 + i * 1.5
            ld.add_action(TimerAction(period=delay, actions=[px4_process]))

    return ld
