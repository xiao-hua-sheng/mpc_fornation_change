#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import Int32, Float64, String
import math
import numpy as np
import threading
import sys
import select
import os
import termios
import tty

from .drone_interface import DroneInterface
from .formation_strategy import TriangleFormation, RadialFormation, VFormation, CircleFormation
from .mpc_controller import MpcController
from .leader_controller import LeaderController
from .formation_sync import FormationSyncManager
from .path_planner import PathPlanner
from .formation_matcher import FormationMatcher
from .trajectory_recorder import TrajectoryRecorder


class DroneNode(Node):
    # 类级别保存 /dev/tty 的原始属性，用于最后的兜底恢复
    _tty_fd = None
    _tty_old_settings = None

    def __init__(self):
        super().__init__('drone_node')

        # 参数声明
        self.declare_parameter('drone_id', 1)
        self.declare_parameter('role', 'follower')
        self.declare_parameter('leader_id', 1)
        self.declare_parameter('flight_height', 8.0)
        self.declare_parameter('formation_lateral', 3.0)
        self.declare_parameter('formation_longitudinal', 3.0)

        # MPC 控制器参数
        self.declare_parameter('mpc_horizon', 20)
        self.declare_parameter('mpc_dt', 0.05)
        self.declare_parameter('mpc_max_velocity', 5.0)
        self.declare_parameter('mpc_max_acceleration', 2.0)
        self.declare_parameter('mpc_pos_weight', 20.0)
        self.declare_parameter('mpc_acc_weight', 0.5)
        self.declare_parameter('mpc_terminal_pos_weight', 50.0)
        self.declare_parameter('mpc_terminal_vel_weight', 20.0)
        self.declare_parameter('mpc_vel_weight', 10.0)

        self.declare_parameter('max_leader_speed', 2.0)
        self.declare_parameter('path_type', 'square')
        self.declare_parameter('path_size', 50.0)
        self.declare_parameter('total_drones', 3)
        self.declare_parameter('drone_ids', [1, 2, 3])  # 所有无人机 ID 列表
        self.declare_parameter('formation_circle_radius', 6.0)
        self.declare_parameter('yaw_filter_alpha', 0.6)
        self.declare_parameter('velocity_filter_alpha', 0.5)
        # 阵型切换参数
        self.declare_parameter('formation_type', 'radial')
        self.declare_parameter('formation_radius', 6.0)
        self.declare_parameter('formation_angle_range', 120.0)
        self.declare_parameter('formation_direction', 'rear')
        
        self.declare_parameter('formation_v_angle', 45.0)
        self.declare_parameter('formation_v_distance', 3.0)
        self.declare_parameter('transition_duration', 2.0)

        # 世界坐标偏移：PX4 EKF 以各自 arming 点为原点，
        # 加上此偏移后统一到 Gazebo 世界坐标系，使跨机坐标计算有意义
        self.declare_parameter('spawn_offset_x', 0.0)
        self.declare_parameter('spawn_offset_y', 0.0)
        self.declare_parameter('spawn_offset_z', 0.0)

        # 获取参数
        self.drone_id = self.get_parameter('drone_id').value
        self.role = self.get_parameter('role').value
        self.leader_id = self.get_parameter('leader_id').value
        self.flight_height = self.get_parameter('flight_height').value
        formation_lateral = self.get_parameter('formation_lateral').value
        formation_longitudinal = self.get_parameter('formation_longitudinal').value

        # MPC 参数
        mpc_horizon = self.get_parameter('mpc_horizon').value
        mpc_dt = self.get_parameter('mpc_dt').value
        mpc_max_velocity = self.get_parameter('mpc_max_velocity').value
        mpc_max_acceleration = self.get_parameter('mpc_max_acceleration').value
        mpc_pos_weight = self.get_parameter('mpc_pos_weight').value
        mpc_acc_weight = self.get_parameter('mpc_acc_weight').value
        mpc_terminal_pos_weight = self.get_parameter('mpc_terminal_pos_weight').value
        mpc_terminal_vel_weight = self.get_parameter('mpc_terminal_vel_weight').value
        mpc_vel_weight = self.get_parameter('mpc_vel_weight').value

        self.max_leader_speed = self.get_parameter('max_leader_speed').value
        path_type = self.get_parameter('path_type').value
        path_size = self.get_parameter('path_size').value
        self.total_drones = self.get_parameter('total_drones').value
        # drone_ids 列表：用于正确订阅其他无人机的位置
        drone_ids_param = self.get_parameter('drone_ids').value
        if isinstance(drone_ids_param, list):
            self.drone_ids = [int(x) for x in drone_ids_param]
        else:
            # 兼容旧配置：如果没传列表，用 range 生成
            self.drone_ids = list(range(1, self.total_drones + 1))
        yaw_filter_alpha = self.get_parameter('yaw_filter_alpha').value
        velocity_filter_alpha = self.get_parameter('velocity_filter_alpha').value
        # 阵型切换参数
        formation_type = self.get_parameter('formation_type').value
        formation_radius = self.get_parameter('formation_radius').value
        formation_angle_range = self.get_parameter('formation_angle_range').value
        formation_direction = self.get_parameter('formation_direction').value
        formation_v_angle = self.get_parameter('formation_v_angle').value
        formation_v_distance = self.get_parameter('formation_v_distance').value
        formation_circle_radius = self.get_parameter('formation_circle_radius').value
        self.transition_duration = self.get_parameter('transition_duration').value
        # 世界坐标偏移（PX4 EKF 原点 → Gazebo 世界原点）
        self._spawn_offset_x = self.get_parameter('spawn_offset_x').value
        self._spawn_offset_y = self.get_parameter('spawn_offset_y').value
        self._spawn_offset_z = self.get_parameter('spawn_offset_z').value

        # 命名空间处理
        namespace = self.get_namespace()
        if namespace == '/':
            namespace = ''
        if '_' in namespace:
            sys_id = int(namespace.split('_')[-1])
        else:
            sys_id = self.drone_id

        # 底层通信接口
        self.drone = DroneInterface(self, f"Drone{self.drone_id}", namespace, sys_id)

        # 轨迹记录
        self.recorder = TrajectoryRecorder(self, self.drone_id, self.role, log_dir="trajectory_logs")

        # 保存阵型参数（用于动态切换）
        self._formation_lateral = formation_lateral
        self._formation_longitudinal = formation_longitudinal
        self._formation_radius = formation_radius
        self._formation_angle_range = formation_angle_range
        self._formation_direction = formation_direction
        self._formation_v_angle = formation_v_angle
        self._formation_v_distance = formation_v_distance
        self._formation_circle_radius = formation_circle_radius

        # ------------------- 核心控制器初始化 -------------------
        # 领航机控制器（仅当 role == 'leader' 时创建）
        self.leader_ctrl = None
        if self.role == 'leader':
            if path_type == 'hover':
                # 悬停模式：不创建路径跟随器，稍后在起飞后设置悬停位置
                self.leader_ctrl = None
                self._hover_target_set = False
                self.get_logger().info("Leader in HOVER mode — will hold position after takeoff")
            else:
                if path_type == 'square':
                    waypoints = PathPlanner.square(path_size, self.flight_height, start_at_origin=False)
                elif path_type == 'triangle':
                    waypoints = PathPlanner.triangle(path_size, self.flight_height, start_at_origin=False)
                else:
                    self.get_logger().warn(f"Unknown path type {path_type}, using square")
                    waypoints = PathPlanner.square(path_size, self.flight_height, start_at_origin=False)
                max_step = self.max_leader_speed * 0.05
                self.leader_ctrl = LeaderController(waypoints, tolerance=0.8, max_step=max_step)
                self.get_logger().info(f"Leader path loaded with {len(waypoints)} waypoints")

            if self.leader_ctrl is not None:
                waypoints = self.leader_ctrl.path_follower.waypoints
                self.recorder.record_waypoints(waypoints)

        # 僚机控制器（仅当 role == 'follower' 时创建）
        self.mpc_ctrl = None
        if self.role == 'follower':
            self.mpc_ctrl = MpcController(
                horizon=mpc_horizon,
                dt=mpc_dt,
                max_velocity=mpc_max_velocity,
                max_acceleration=mpc_max_acceleration,
                pos_weight=mpc_pos_weight,
                acc_weight=mpc_acc_weight,
                vel_weight=mpc_vel_weight,
                terminal_pos_weight=mpc_terminal_pos_weight,
                terminal_vel_weight=mpc_terminal_vel_weight,
            )

        # 起飞同步管理器
        self.sync_mgr = FormationSyncManager(self.total_drones, self.drone_id, self.flight_height)

        # ------------------- ROS 通信 -------------------
        self.ready_pub = self.create_publisher(Int32, '/formation/takeoff_ready', 10)
        self.ready_sub = self.create_subscription(Int32, '/formation/takeoff_ready', self.ready_callback, 10)
        self.ready_published = False

        # 阵型切换命令 topic（leader 发布，所有节点订阅）
        self.formation_switch_pub = self.create_publisher(String, '/formation/switch', 10)
        self.formation_switch_sub = self.create_subscription(
            String, '/formation/switch', self._formation_switch_callback, 10
        )

        # 位置共享
        self.position_pub = self.create_publisher(Point, f'/formation/drone{self.drone_id}/position', 10)
        self.other_positions = {}
        self.other_positions_prev = {}  # 上一周期位置，用于速度估算
        for did in self.drone_ids:
            if did != self.drone_id:
                topic = f'/formation/drone{did}/position'
                self.create_subscription(Point, topic, lambda msg, d=did: self.other_callback(msg, d), 10)

        # 长机共享航向方向和 EKF 速度
        if self.role == 'leader':
            self.leader_yaw_pub = self.create_publisher(Float64, '/formation/leader_yaw', 10)
            self.leader_vel_pub = self.create_publisher(Point, '/formation/leader_velocity', 10)
            self.last_yaw = 0.0

        if self.role == 'follower':
            self.leader_yaw = 0.0
            self.leader_yaw_sub = self.create_subscription(Float64, '/formation/leader_yaw', self.leader_yaw_callback, 10)
            self.yaw_filter_alpha = yaw_filter_alpha

            # 长机 EKF 速度（PX4 原生，噪声 ~0.05 m/s）
            # 优先使用此速度代替位置差分估计，消除 ~1.18 m/s 的噪声源
            self.leader_ekf_velocity = (0.0, 0.0, 0.0)
            self.leader_ekf_received = False
            self.leader_vel_sub = self.create_subscription(
                Point, '/formation/leader_velocity', self._leader_velocity_callback, 10)

            # 位置差分作为 fallback（保留用于 EKF 速度不可用时的降级）
            self.leader_velocity = (0.0, 0.0, 0.0)
            self.leader_pos_prev = None
            self.velocity_filter_alpha = velocity_filter_alpha

            # 僚机自身惯性速度：使用 PX4 EKF 速度代替位置差分
            # EKF 速度噪声 ~0.05m/s，位置差分噪声 ~2.5m/s（0.05m/0.02s）
            # MPC 输出 cmd_v = v0 + a0*dt + leader_vel，v0 噪声直接污染速度指令
            self.own_inertial_velocity = (0.0, 0.0, 0.0)
            self.other_followers_velocity = {}  # drone_id -> (vx, vy, vz)
            self.other_positions_prev = {}

        # ------------------- 状态机变量 -------------------
        self.state = 0
        self.offboard_sent_time = None
        self.arm_sent_time = None
        self.flight_target_z = -abs(self.flight_height)
        self.loop_counter = 0

        # 独立 heartbeat timer：0.1s (10Hz) 保活，解耦控制计算延迟
        self._use_velocity_mode = False
        self._use_acceleration_mode = False
        self.heartbeat_timer = self.create_timer(0.1, self._heartbeat_loop)

        # 阵型位置与无人机匹配策略
        self.matcher = FormationMatcher()

        # 根据参数创建初始阵型策略
        self._create_formation_strategy(formation_type)

        # ------------------- 阵型切换过渡状态 -------------------
        self._current_offsets = None       # 当前有效的偏移列表（过渡期间实时插值）
        self._transition_progress = 0.0    # 过渡进度 0.0 ~ 1.0
        self._transition_start_offsets = None  # 过渡开始时的偏移
        self._transition_target_offsets = None # 过渡目标偏移
        self._in_transition = False        # 是否正在过渡

        # ------------------- 键盘输入线程（仅 leader 节点） -------------------
        self._key_queue = []
        self._key_lock = threading.Lock()
        if self.role == 'leader':
            self._keyboard_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
            self._keyboard_thread.start()
            self.get_logger().info("Keyboard listener started. Commands: 1=Radial, 2=Triangle, 3=V, 4=Circle, q=Land")

        self.timer = self.create_timer(0.02, self.control_loop)
        self.drone.wait_for_position()

    # ---------- 阵型策略创建 ----------
    def _create_formation_strategy(self, formation_type: str):
        """根据阵型类型创建阵型策略"""
        if formation_type == 'radial':
            self.formation_strategy = RadialFormation(
                radius=self._formation_radius,
                angle_range_deg=self._formation_angle_range,
                direction=self._formation_direction
            )
        elif formation_type == 'triangle':
            self.formation_strategy = TriangleFormation(
                lateral_distance=self._formation_lateral,
                longitudinal_distance=self._formation_longitudinal
            )
        elif formation_type == 'v':
            self.formation_strategy = VFormation(
                angle_deg=self._formation_v_angle,
                distance=self._formation_v_distance
            )
        elif formation_type == 'circle':
            self.formation_strategy = CircleFormation(
                radius=self._formation_circle_radius
            )
        else:
            self.get_logger().warn(f"Unknown formation type '{formation_type}', using radial")
            self.formation_strategy = RadialFormation(
                radius=self._formation_radius,
                angle_range_deg=self._formation_angle_range,
                direction=self._formation_direction
            )

    # ---------- 键盘输入线程 ----------
    def _keyboard_listener(self):
        """在独立线程中监听键盘输入（从 /dev/tty 读取，绕过 launch 的 stdin 重定向）"""
        tty_fd = None
        old_settings = None
        try:
            tty_fd = os.open('/dev/tty', os.O_RDONLY | os.O_NONBLOCK)
            # 临时设置终端为 cbreak 模式（无回显，逐字符读取）
            old_settings = termios.tcgetattr(tty_fd)
            tty.setcbreak(tty_fd)
            # 保存到类变量，用于兜底恢复
            DroneNode._tty_fd = tty_fd
            DroneNode._tty_old_settings = old_settings
        except OSError as e:
            self.get_logger().warn(f"Cannot open /dev/tty: {e}, keyboard input disabled")
            return

        try:
            while rclpy.ok():
                r, _, _ = select.select([tty_fd], [], [], 0.2)
                if r:
                    try:
                        data = os.read(tty_fd, 1)
                        if data:
                            ch = data.decode('utf-8', errors='ignore')
                            if ch:
                                # 将按键放入队列，由主循环线程安全地处理
                                with self._key_lock:
                                    self._key_queue.append(ch)
                    except Exception:
                        pass
        finally:
            # 在线程退出前恢复终端属性
            if old_settings is not None:
                try:
                    termios.tcsetattr(tty_fd, termios.TCSADRAIN, old_settings)
                except Exception:
                    pass
            if tty_fd is not None:
                try:
                    os.close(tty_fd)
                    DroneNode._tty_fd = None
                    DroneNode._tty_old_settings = None
                except Exception:
                    pass

    def _process_key_queue(self):
        """在主 ROS 线程中处理键盘输入队列"""
        with self._key_lock:
            if not self._key_queue:
                return
            keys = self._key_queue[:]
            self._key_queue.clear()
        for ch in keys:
            self._handle_key(ch)

    def _handle_key(self, ch: str):
        """处理键盘输入，发布阵型切换命令到 ROS topic"""
        formation_type = None
        if ch == '1':
            formation_type = 'radial'
        elif ch == '2':
            formation_type = 'triangle'
        elif ch == '3':
            formation_type = 'v'
        elif ch == '4':
            formation_type = 'circle'
        elif ch == 'q':
            self.get_logger().info(">>> Landing command received (q) <<<")
            self.state = 7
            return

        if formation_type is not None:
            self.get_logger().info(f">>> Publishing formation switch to: {formation_type} <<<")
            msg = String()
            msg.data = formation_type
            self.formation_switch_pub.publish(msg)

    def _formation_switch_callback(self, msg: String):
        """接收阵型切换命令（所有节点）"""
        formation_type = msg.data
        self.get_logger().info(f">>> Received formation switch: {formation_type} <<<")
        self._start_formation_transition(formation_type)

    def _start_formation_transition(self, target_type: str):
        """启动阵型过渡（由 leader 触发，所有 follower 通过阵型同步执行）"""
        # 创建目标阵型
        self._create_formation_strategy(target_type)

        # 僚机节点各自独立执行过渡，过渡状态在每个节点的 _follower_control 中管理
        # 这里只记录日志，实际过渡由 _follower_control 中的逻辑处理
        self.get_logger().info(f"Formation transition target set to: {target_type}")

    # ---------- 回调函数 ----------
    def ready_callback(self, msg: Int32):
        all_ready = self.sync_mgr.add_ready(msg.data)
        if all_ready and not self.ready_published:
            self.get_logger().info("All drones ready, taking off now!")

    def other_callback(self, msg: Point, drone_id: int):
        # 保存上一周期位置（用于速度估算）
        if drone_id in self.other_positions:
            self.other_positions_prev[drone_id] = self.other_positions[drone_id]
        self.other_positions[drone_id] = (msg.x, msg.y, msg.z)

    def publish_own_position(self):
        msg = Point()
        # 发布 PX4 NED 世界坐标（统一坐标系，所有无人机共享同一 NED 世界系）
        msg.x = self.drone.position.x + self._spawn_offset_x
        msg.y = self.drone.position.y + self._spawn_offset_y
        msg.z = self.drone.position.z
        self.position_pub.publish(msg)

    def leader_yaw_callback(self, msg: Float64):
        # 低通滤波，alpha 可配置（默认提升到 0.6 以减少滞后）
        alpha = getattr(self, 'yaw_filter_alpha', 0.6)
        new_yaw = msg.data
        if hasattr(self, 'leader_yaw'):
            self.leader_yaw = alpha * new_yaw + (1 - alpha) * self.leader_yaw
        else:
            self.leader_yaw = new_yaw

    def _leader_velocity_callback(self, msg: Point):
        """接收长机发布的 PX4 EKF 速度（噪声 ~0.05 m/s，远优于位置差分）"""
        self.leader_ekf_velocity = (msg.x, msg.y, msg.z)
        self.leader_ekf_received = True

    # ---------- 速度估算辅助方法 ----------
    def _estimate_leader_velocity(self):
        """估计长机全局速度：优先使用 EKF 速度，fallback 到位置差分

        长机发布 PX4 EKF 速度（噪声 ~0.05 m/s），远优于位置差分估计
        （原始噪声 ~3.5 m/s，低通滤波后仍有 ~1.18 m/s）。
        EKF 速度可用时直接使用，消除最大的噪声源。
        """
        # 优先使用长机发布的 EKF 速度
        if self.leader_ekf_received:
            self.leader_velocity = self.leader_ekf_velocity
            self.leader_pos_prev = None
            return

        # fallback: 位置差分（用于 EKF 速度不可用时的降级）
        if self.leader_id not in self.other_positions:
            self.leader_velocity = (0.0, 0.0, 0.0)
            self.leader_pos_prev = None
            return

        current_pos = self.other_positions[self.leader_id]
        if self.leader_pos_prev is not None:
            raw_vx = (current_pos[0] - self.leader_pos_prev[0]) / 0.02
            raw_vy = (current_pos[1] - self.leader_pos_prev[1]) / 0.02
            raw_vz = (current_pos[2] - self.leader_pos_prev[2]) / 0.02

            alpha = self.velocity_filter_alpha
            self.leader_velocity = (
                alpha * raw_vx + (1 - alpha) * self.leader_velocity[0],
                alpha * raw_vy + (1 - alpha) * self.leader_velocity[1],
                alpha * raw_vz + (1 - alpha) * self.leader_velocity[2]
            )
        self.leader_pos_prev = current_pos

    def _estimate_own_inertial_velocity(self):
        """使用 PX4 EKF 速度计算惯性系速度。

        惯性系速度 = 自身全局速度 - 长机全局速度。
        PX4 EKF 速度噪声 ~0.05 m/s，远优于位置差分。
        始终做减法（不做阈值判断），保持坐标系一致。
        """
        own_global_vx = self.drone.position.vx
        own_global_vy = self.drone.position.vy
        own_global_vz = self.drone.position.vz

        lvx, lvy, lvz = self.leader_velocity
        self.own_inertial_velocity = (
            own_global_vx - lvx,
            own_global_vy - lvy,
            own_global_vz - lvz,
        )

    def _estimate_other_follower_velocities(self, leader_global):
        """估算其他僚机的惯性速度（位置差分，仅用于碰撞规避预测）"""
        for did, pos in self.other_positions.items():
            if did == self.leader_id or did == self.drone_id:
                continue
            inertial = (pos[0] - leader_global[0], pos[1] - leader_global[1], pos[2] - leader_global[2])
            if did in self.other_positions_prev:
                prev = self.other_positions_prev[did]
                prev_inertial = (prev[0] - leader_global[0], prev[1] - leader_global[1], prev[2] - leader_global[2])
                raw_vx = (inertial[0] - prev_inertial[0]) / 0.02
                raw_vy = (inertial[1] - prev_inertial[1]) / 0.02
                raw_vz = (inertial[2] - prev_inertial[2]) / 0.02
                alpha = self.velocity_filter_alpha
                if did in self.other_followers_velocity:
                    prev_v = self.other_followers_velocity[did]
                    self.other_followers_velocity[did] = (
                        alpha * raw_vx + (1 - alpha) * prev_v[0],
                        alpha * raw_vy + (1 - alpha) * prev_v[1],
                        alpha * raw_vz + (1 - alpha) * prev_v[2]
                    )
                else:
                    self.other_followers_velocity[did] = (raw_vx, raw_vy, raw_vz)

    # ---------- 独立 heartbeat 保活 ----------
    def _heartbeat_loop(self):
        """独立 10Hz timer 回调，确保 offboard heartbeat 永不超时"""
        self.drone.publish_offboard_heartbeat(
            use_velocity=self._use_velocity_mode,
            use_acceleration=self._use_acceleration_mode)

    # ---------- 主控制循环 ----------
    def control_loop(self):
        # 处理键盘输入队列
        self._process_key_queue()

        self.publish_own_position()
        # 记录实际位置：PX4 NED 世界坐标（本地 NED + spawn 偏移 NED）
        self.recorder.record_actual(
            self.drone.position.x + self._spawn_offset_x,
            self.drone.position.y + self._spawn_offset_y,
            self.drone.position.z)

        if self.state == 7:  # 降落状态
            self._use_velocity_mode = False
            self.drone.update_control(self.drone.position.x, self.drone.position.y,
                                      self.drone.position.z, use_velocity=False)
            return

        # 每两个周期执行一次状态机
        if self.loop_counter % 2 == 0:
            self._state_machine()
        self.loop_counter += 1

        # 设置 heartbeat 模式标志（由独立 timer 负责发送）
        if self.state == 6 and self.role == 'follower':
            self._use_acceleration_mode = False
            self._use_velocity_mode = True
        else:
            self._use_acceleration_mode = False
            self._use_velocity_mode = False

        # 根据状态执行具体控制
        if self.state == 5:   # 起飞
            self.drone.update_control(self.drone.position.x, self.drone.position.y,
                                      self.flight_target_z, use_velocity=False)
        elif self.state == 6: # 编队飞行
            if self.role == 'leader':
                self._leader_control()
            else:
                self._follower_control()
        else:
            self.drone.update_control(self.drone.position.x, self.drone.position.y,
                                      self.drone.position.z, use_velocity=False)

    # ---------- 状态机 ----------
    def _state_machine(self):
        if self.state == 0:
            if self.drone.is_ready_to_arm():
                self.state = 1
                self.get_logger().info("EKF ready, sending offboard request")
            return

        if self.state == 1:
            self.drone.engage_offboard_mode()
            self.offboard_sent_time = self.get_clock().now()
            self.state = 2
            return

        if self.state == 2:
            if self.drone.is_offboard_mode_active():
                self.state = 3
                self.get_logger().info("Offboard mode active, sending arm command")
            elif (self.get_clock().now() - self.offboard_sent_time).nanoseconds / 1e9 > 3.0:
                self.get_logger().warn("Offboard timeout, retrying")
                self.state = 1
            return

        if self.state == 3:
            self.drone.arm()
            self.arm_sent_time = self.get_clock().now()
            self.state = 4
            return

        if self.state == 4:
            # 检查 offboard 模式是否仍活跃（可能在 ARM 后意外丢失）
            if not self.drone.is_offboard_mode_active():
                self.get_logger().warn("Offboard mode lost after arm, re-requesting")
                self.state = 1
                return

            if not self.drone.is_armed():
                if (self.get_clock().now() - self.arm_sent_time).nanoseconds / 1e9 > 5.0:
                    self.get_logger().warn("Arm timeout, retrying")
                    self.state = 3
                return

            if not self.ready_published:
                msg = Int32()
                msg.data = self.drone_id
                self.ready_pub.publish(msg)
                self.ready_published = True
                self._ready_wait_start = self.get_clock().now()
                self.get_logger().info(f"Drone {self.drone_id} ready for takeoff")

            if self.sync_mgr.all_ready_for_takeoff():
                self.state = 5
                self.get_logger().info("Entering takeoff state (all ready)")
            else:
                # 超时降级：等待超时后如果已就绪数量达到 majority，也起飞
                elapsed = (self.get_clock().now() - self._ready_wait_start).nanoseconds / 1e9
                timeout = 15.0  # 15 秒超时
                ready_count = self.sync_mgr.ready_count()
                if elapsed > timeout and ready_count >= max(2, self.total_drones // 2):
                    self.get_logger().warn(
                        f"Takeoff timeout ({timeout}s), "
                        f"proceeding with {ready_count}/{self.total_drones} ready"
                    )
                    self.state = 5
                elif not hasattr(self, '_ready_log_time') or elapsed - self._ready_log_time > 3.0:
                    self._ready_log_time = elapsed
                    self.get_logger().info(
                        f"Waiting for all drones ready... ({ready_count}/{self.total_drones}, {elapsed:.1f}s)"
                    )
            return

        if self.state == 5:
            if abs(self.drone.position.z - self.flight_target_z) < 0.2:
                self.state = 6
                self.get_logger().info("Reached flight altitude, starting formation flight")
            return

    # ---------- 领航机控制 ----------
    def _leader_control(self):
        if abs(self.drone.position.z - self.flight_target_z) > 0.2:
            self.drone.update_control(self.drone.position.x, self.drone.position.y,
                                      self.flight_target_z, use_velocity=False)
            return

        if not self.sync_mgr.check_height_ready(self.other_positions, self.drone.position.z):
            self.drone.update_control(self.drone.position.x, self.drone.position.y,
                                      self.flight_target_z, use_velocity=False)
            return

        # 计算当前航向（基于速度方向，始终用统一 NED 世界坐标位置差分）
        curr_x = self.drone.position.x + self._spawn_offset_x
        curr_y = self.drone.position.y + self._spawn_offset_y
        is_hover = (self.leader_ctrl is not None and getattr(self.leader_ctrl, 'hover_mode', False))
        if is_hover:
            # hover 模式下锁定航向，避免 GPS 噪声导致阵型旋转抖动
            if not hasattr(self, 'last_yaw'):
                self.last_yaw = 0.0
            yaw = self.last_yaw
        else:
            if hasattr(self, 'last_leader_pos'):
                dx = curr_x - self.last_leader_pos[0]
                dy = curr_y - self.last_leader_pos[1]
                if math.hypot(dx, dy) > 0.05:
                    yaw = math.atan2(dy, dx)
                else:
                    yaw = self.last_yaw if hasattr(self, 'last_yaw') else 0.0
            else:
                yaw = 0.0
            self.last_yaw = yaw
        self.last_leader_pos = (curr_x, curr_y)
 
        msg = Float64()
        msg.data = yaw
        self.leader_yaw_pub.publish(msg)

        vel_msg = Point()
        vel_msg.x = self.drone.position.vx
        vel_msg.y = self.drone.position.vy
        vel_msg.z = self.drone.position.vz
        self.leader_vel_pub.publish(vel_msg)

        # 悬停模式：首次进入时设置悬停目标
        if self.leader_ctrl is None:
            if not self._hover_target_set:
                hover_pos = [self.drone.position.x, self.drone.position.y, self.flight_target_z]
                self.leader_ctrl = LeaderController(
                    waypoints=[], tolerance=0.8, max_step=1.0,
                    hover_position=hover_pos
                )
                self._hover_target_set = True
                self.get_logger().info(f"Hover target set at: {hover_pos}")

        # 执行路径跟随（或悬停）
        if self.leader_ctrl is None:
            return
        current_pos = (self.drone.position.x, self.drone.position.y, self.drone.position.z)
        target = self.leader_ctrl.update(current_pos)
        if target is not None:
            self.recorder.record_leader_target(target[0], target[1], target[2])
            self.drone.update_control(target[0], target[1], target[2], use_velocity=False)
        else:
            self.get_logger().info("Leader finished path, landing")
            self.state = 7
            self.drone.land()

    # ---------- 僚机控制 ----------
    def _follower_control(self):
        # 1. 检查长机位置是否存在
        if self.leader_id not in self.other_positions:
            self.drone.update_control(0.0, 0.0, 0.0, use_velocity=True)
            return

        leader_global = self.other_positions[self.leader_id]

        # 2. 估计长机速度（用于惯性速度计算）
        self._estimate_leader_velocity()

        # 3. 当前无人机的惯性坐标（相对长机，统一 NED 世界坐标系）
        # 自身本地 NED + spawn 偏移 NED = 自身世界 NED
        # other_positions 中已存的是世界 NED（发布时加了 NED 偏移）
        self_world_x = self.drone.position.x + self._spawn_offset_x
        self_world_y = self.drone.position.y + self._spawn_offset_y
        self_world_z = self.drone.position.z
        current_inertial = (
            self_world_x - leader_global[0],
            self_world_y - leader_global[1],
            self_world_z - leader_global[2]
        )

        # 4. 收集所有僚机的惯性坐标（只包含已知位置的僚机）
        # 使用 self.drone_ids 构建，但对未就绪的僚机给一个远处标记位置
        # 这样偏移量数量始终匹配，同时避免"幽灵匹配"导致撞机
        all_followers_inertial = {}
        for did in self.drone_ids:
            if did == self.leader_id:
                continue
            if did == self.drone_id:
                all_followers_inertial[did] = current_inertial
            elif did in self.other_positions:
                pos = self.other_positions[did]
                # 如果该僚机已经起飞（z 已偏离地面），纳入匹配
                follower_altitude_reached = abs(pos[2]) > 1.0  # z 在 NED 中向下，起飞后 z 负值
                if follower_altitude_reached:
                    all_followers_inertial[did] = (
                        pos[0] - leader_global[0],
                        pos[1] - leader_global[1],
                        pos[2] - leader_global[2]
                    )
                else:
                    # 未起身的僚机：标记为远处，不被匹配到阵型核心区域
                    all_followers_inertial[did] = (1000.0, 1000.0, 1000.0)
            else:
                # 未收到位置：远处标记
                all_followers_inertial[did] = (1000.0, 1000.0, 1000.0)

        num_followers = len(all_followers_inertial)

        # 5. 估算惯性速度（自速度 - 长机速度）
        self._estimate_own_inertial_velocity()

        # 6. 获取机体坐标系下的偏移列表（带平滑过渡）
        body_offsets = self._get_smoothed_offsets(num_followers)

        # 7. 使用长机速度航向（即时）进行阵型旋转
        lvx, lvy, _ = self.leader_velocity
        speed = math.hypot(lvx, lvy)
        if speed > 2.0:
            raw_yaw = math.atan2(lvy, lvx)
            if not hasattr(self, '_formation_yaw'):
                self._formation_yaw = raw_yaw
            self._formation_yaw = self.yaw_filter_alpha * raw_yaw + (1 - self.yaw_filter_alpha) * self._formation_yaw
            formation_yaw = self._formation_yaw
        else:
            formation_yaw = getattr(self, 'leader_yaw', 0.0)

        sin_yaw = math.sin(formation_yaw)
        cos_yaw = math.cos(formation_yaw)

        # 所有期望位置与当前航向进行旋转
        inertial_offsets = []
        for dx_body, dy_body, dz_body in body_offsets:
            dx_inert = dx_body * cos_yaw - dy_body * sin_yaw
            dy_inert = dx_body * sin_yaw + dy_body * cos_yaw
            inertial_offsets.append((dx_inert, dy_inert, dz_body))

        # 8. 贪心匹配（带滞后保护）
        assignment = self.matcher.match_positions_inertial(all_followers_inertial, inertial_offsets)

        my_target_offset = assignment.get(self.drone_id)
        if my_target_offset is None:
            self.get_logger().warn(f"Drone {self.drone_id} not assigned any offset")
            self.drone.update_control(0.0, 0.0, 0.0, use_velocity=True)
            return

        # 计算并记录全局期望位置
        desired_global_x = leader_global[0] + my_target_offset[0]
        desired_global_y = leader_global[1] + my_target_offset[1]
        desired_global_z = leader_global[2] + my_target_offset[2]
        self.recorder.record_desired(desired_global_x, desired_global_y, desired_global_z)

        # 9. 调用 MPC 控制器（输出速度指令）
        current_state = np.array([
            current_inertial[0], current_inertial[1], current_inertial[2],
            self.own_inertial_velocity[0], self.own_inertial_velocity[1], self.own_inertial_velocity[2],
        ])
        target_state = np.array([
            my_target_offset[0], my_target_offset[1], my_target_offset[2],
            0.0, 0.0, 0.0,  # 目标在惯性系中静止（与长机保持相对静止）
        ])

        vx, vy, vz = self.mpc_ctrl.compute_control(
            current_state=current_state,
            target_state=target_state,
            leader_velocity=self.leader_velocity,
        )

        # ---- 编队缓入：起飞后前 N 秒限制速度上限，防止突然满速撞机 ----
        if not hasattr(self, '_formation_entry_time'):
            self._formation_entry_time = self.get_clock().now()
        entry_elapsed = (self.get_clock().now() - self._formation_entry_time).nanoseconds / 1e9
        ramp_duration = 5.0  # 5 秒缓入窗口
        if entry_elapsed < ramp_duration:
            ratio = entry_elapsed / ramp_duration  # 0 → 1
            speed_limit = max(0.5, self.mpc_ctrl.v_max * ratio)  # 最低 0.5 m/s
            v_mag = math.hypot(vx, vy, vz)
            if v_mag > speed_limit:
                scale = speed_limit / v_mag
                vx *= scale
                vy *= scale
                vz *= scale

        # 安全限幅：速度指令不超过物理极限
        v_mag = math.hypot(vx, vy, vz)
        if v_mag > self.mpc_ctrl.v_max:
            scale = self.mpc_ctrl.v_max / v_mag
            vx *= scale
            vy *= scale
            vz *= scale

        # 诊断日志 (每 2 秒一次)
        if self.loop_counter % 100 == 0:
            lvx, lvy, lvz = self.leader_velocity
            self.get_logger().info(
                f"[MPC] p=({current_inertial[0]:.1f},{current_inertial[1]:.1f},{current_inertial[2]:.1f}) "
                f"v=({self.own_inertial_velocity[0]:.2f},{self.own_inertial_velocity[1]:.2f},{self.own_inertial_velocity[2]:.2f}) "
                f"tgt=({my_target_offset[0]:.1f},{my_target_offset[1]:.1f},{my_target_offset[2]:.1f}) "
                f"cmd=({vx:.2f},{vy:.2f},{vz:.2f}) "
                f"ldr_vel=({lvx:.2f},{lvy:.2f},{lvz:.2f})"
            )

        # 10. 发布速度控制指令
        self.drone.update_control(vx, vy, vz, use_velocity=True)

    # ---------- 阵型平滑过渡 ----------
    def _get_smoothed_offsets(self, num_followers: int):
        """
        获取平滑处理后的机体偏移列表。
        如果正在过渡中，返回插值偏移；否则直接返回阵型策略的偏移。
        """
        # 获取当前阵型策略的目标偏移
        target_offsets = self.formation_strategy.get_offsets_for_followers(num_followers)

        # 检查是否需要启动新过渡
        if (self._transition_target_offsets is None or
                len(self._transition_target_offsets) != len(target_offsets)):
            # 第一次或僚机数量变化：直接使用目标偏移，不过渡
            self._current_offsets = target_offsets
            self._transition_target_offsets = target_offsets
            self._transition_start_offsets = None
            self._transition_progress = 0.0
            self._in_transition = False
            return self._current_offsets

        # 检查目标偏移是否发生变化（阵型是否切换了）
        offsets_changed = False
        if self._transition_target_offsets != target_offsets:
            offsets_changed = True

        if offsets_changed and not self._in_transition:
            # 启动新过渡
            self._transition_start_offsets = list(self._transition_target_offsets)
            self._transition_target_offsets = target_offsets
            self._transition_progress = 0.0
            self._in_transition = True
            self.get_logger().info(
                f"Formation transition started: {len(target_offsets)} offsets, "
                f"duration={self.transition_duration}s"
            )
        elif offsets_changed and self._in_transition:
            # 过渡期间再次切换：以当前插值位置为新的起点
            self._transition_start_offsets = list(self._current_offsets)
            self._transition_target_offsets = target_offsets
            self._transition_progress = 0.0
            self.get_logger().info(
                f"Formation transition re-targeted: {len(target_offsets)} offsets"
            )

        if self._in_transition:
            # 推进过渡进度
            self._transition_progress += 0.02 / self.transition_duration  # dt=0.02s
            if self._transition_progress >= 1.0:
                # 过渡完成
                self._transition_progress = 1.0
                self._in_transition = False
                self._current_offsets = target_offsets
                self.matcher.reset()  # 过渡完成后重新匹配，各僚机已接近新阵型位置
                self.get_logger().info("Formation transition completed")
            else:
                # 线性插值
                p = self._transition_progress
                self._current_offsets = []
                for i in range(len(target_offsets)):
                    sx, sy, sz = self._transition_start_offsets[i]
                    tx, ty, tz = self._transition_target_offsets[i]
                    cx = sx + (tx - sx) * p
                    cy = sy + (ty - sy) * p
                    cz = sz + (tz - sz) * p
                    self._current_offsets.append((cx, cy, cz))
        else:
            self._current_offsets = target_offsets

        return self._current_offsets


def main(args=None):
    rclpy.init(args=args)
    node = DroneNode()

    # 兜底恢复终端属性的函数
    def _restore_tty():
        if DroneNode._tty_fd is not None and DroneNode._tty_old_settings is not None:
            try:
                termios.tcsetattr(DroneNode._tty_fd, termios.TCSADRAIN, DroneNode._tty_old_settings)
            except Exception:
                pass
            try:
                os.close(DroneNode._tty_fd)
            except Exception:
                pass
            DroneNode._tty_fd = None
            DroneNode._tty_old_settings = None

    # 注册 atexit 钩子作为最后兜底
    import atexit
    atexit.register(_restore_tty)

    # 注册 SIGINT/SIGTERM 的自定义处理器，确保在 ROS 处理之前先恢复终端
    import signal
    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)

    def _signal_handler(signum, frame):
        _restore_tty()
        # 恢复原始处理器并重新发送信号
        signal.signal(signum, original_sigint if signum == signal.SIGINT else original_sigterm)
        signal.raise_signal(signum)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down drone node.")
    finally:
        _restore_tty()
        if hasattr(node, 'recorder') and node.recorder is not None:
            node.recorder.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
