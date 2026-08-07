#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus


class DroneInterface:
    """单架无人机的底层通信与控制接口，支持位置模式和速度模式"""

    def __init__(self, node: Node, name: str, namespace: str, sys_id: int):
        self.node = node
        self.name = name
        self.namespace = namespace
        self.sys_id = sys_id

        self.position = VehicleLocalPosition()
        self.position.x = 0.0
        self.position.y = 0.0
        self.position.z = 0.0
        self.armed = False
        self.offboard_mode = False
        self.position_received = False

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 发布者
        self.offboard_control_mode_pub = node.create_publisher(
            OffboardControlMode, f'{namespace}/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_pub = node.create_publisher(
            TrajectorySetpoint, f'{namespace}/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_pub = node.create_publisher(
            VehicleCommand, f'{namespace}/fmu/in/vehicle_command', qos_profile)

        # 订阅者
        node.create_subscription(
            VehicleLocalPosition, f'{namespace}/fmu/out/vehicle_local_position_v1',
            self.vehicle_local_position_callback, qos_profile)
        node.create_subscription(
            VehicleStatus, f'{namespace}/fmu/out/vehicle_status_v4',
            self.vehicle_status_callback, qos_profile)

    def wait_for_position(self, timeout_sec=5.0):
        start = self.node.get_clock().now()
        while not self.position_received:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if (self.node.get_clock().now() - start).nanoseconds / 1e9 > timeout_sec:
                self.node.get_logger().warn(f"{self.name}: position not received after {timeout_sec}s")
                break

    # ---------- 回调 ----------
    def vehicle_local_position_callback(self, msg):
        self.position = msg
        self.position_received = True

    def vehicle_status_callback(self, msg):
        self.armed = (msg.arming_state == 2)
        self.offboard_mode = (msg.nav_state == 14)

    # ---------- 辅助方法 ----------
    def is_ready_to_arm(self) -> bool:
        return self.position_received

    def is_offboard_mode_active(self) -> bool:
        return self.offboard_mode

    def is_armed(self) -> bool:
        return self.armed

    # ---------- 核心方法 ----------
    def publish_offboard_heartbeat(self, use_velocity=False, use_acceleration=False):
        msg = OffboardControlMode()
        msg.position = (not use_velocity and not use_acceleration)
        msg.velocity = use_velocity
        msg.acceleration = use_acceleration
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.node.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_pub.publish(msg)

    def publish_position_setpoint(self, x: float, y: float, z: float):
        msg = TrajectorySetpoint()
        msg.position = [x, y, z]
        msg.yaw = 1.57079   # 固定偏航90度
        msg.timestamp = int(self.node.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_velocity_setpoint(self, vx: float, vy: float, vz: float):
        msg = TrajectorySetpoint()
        msg.velocity = [vx, vy, vz]
        msg.position = [float('nan'), float('nan'), float('nan')]
        msg.yaw = 1.57079
        msg.timestamp = int(self.node.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_acceleration_setpoint(self, ax: float, ay: float, az: float):
        msg = TrajectorySetpoint()
        msg.acceleration = [float(ax), float(ay), float(az)]
        msg.position = [float('nan'), float('nan'), float('nan')]
        msg.yaw = 1.57079
        msg.timestamp = int(self.node.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = self.sys_id + 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.node.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_pub.publish(msg)

    def arm(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.node.get_logger().info(f"{self.name}: ARM command sent")

    def engage_offboard_mode(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.node.get_logger().info(f"{self.name}: Offboard mode command sent")

    def land(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.node.get_logger().info(f"{self.name}: Land command sent")

    # ---------- 统一控制接口 ----------
    def update_control(self, target_x: float, target_y: float, target_z: float,
                       use_velocity=False, use_acceleration=False):
        """统一控制接口

        :param use_velocity: 使用速度模式 (TrajectorySetpoint.velocity)
        :param use_acceleration: 使用加速度模式 (TrajectorySetpoint.acceleration)
          （优先级: acceleration > velocity > position）
        """
        if use_acceleration:
            self.publish_offboard_heartbeat(use_velocity=False, use_acceleration=True)
            self.publish_acceleration_setpoint(target_x, target_y, target_z)
        elif use_velocity:
            self.publish_offboard_heartbeat(use_velocity=True, use_acceleration=False)
            self.publish_velocity_setpoint(target_x, target_y, target_z)
        else:
            self.publish_offboard_heartbeat(use_velocity=False, use_acceleration=False)
            self.publish_position_setpoint(target_x, target_y, target_z)