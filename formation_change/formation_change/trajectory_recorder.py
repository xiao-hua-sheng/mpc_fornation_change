#!/usr/bin/env python3
import csv
import os
import time
from typing import List, Tuple, Optional
from rclpy.node import Node

class TrajectoryRecorder:
    """
    轻量级轨迹记录器，支持按角色记录实际位置、期望位置、规划路径。
    每个无人机节点应实例化一个 recorder，传入 node 用于获取时钟。
    """
    def __init__(self, node: Node, drone_id: int, role: str, log_dir: str = "trajectory_logs"):
        self.node = node
        self.drone_id = drone_id
        self.role = role
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # 文件前缀: drone{id}_{role}
        self.prefix = f"drone{drone_id}_{role}"

        # 实际轨迹文件 (带时间戳)
        self.actual_file = open(os.path.join(log_dir, f"{self.prefix}_actual.csv"), 'w', newline='')
        self.actual_writer = csv.writer(self.actual_file)
        self.actual_writer.writerow(["timestamp_sec", "x", "y", "z"])

        # 期望轨迹文件 (仅僚机需要)
        self.desired_file = None
        self.desired_writer = None
        if role == "follower":
            self.desired_file = open(os.path.join(log_dir, f"{self.prefix}_desired.csv"), 'w', newline='')
            self.desired_writer = csv.writer(self.desired_file)
            self.desired_writer.writerow(["timestamp_sec", "x", "y", "z"])

        # 规划路径文件 (仅长机)
        self.waypoints_file = None
        self.waypoints_writer = None
        if role == "leader":
            self.waypoints_file = open(os.path.join(log_dir, f"{self.prefix}_waypoints.csv"), 'w', newline='')
            self.waypoints_writer = csv.writer(self.waypoints_file)
            self.waypoints_writer.writerow(["seq", "x", "y", "z"])

        # 为长机增加实时目标轨迹文件
        self.leader_target_file = None
        self.leader_target_writer = None
        if role == "leader":
            self.leader_target_file = open(os.path.join(log_dir, f"{self.prefix}_desired.csv"), 'w', newline='')
            self.leader_target_writer = csv.writer(self.leader_target_file)
            self.leader_target_writer.writerow(["timestamp_sec", "x", "y", "z"])

    def record_actual(self, x: float, y: float, z: float):
        """记录当前实际位置（全局坐标）"""
        t = self.node.get_clock().now().nanoseconds / 1e9
        self.actual_writer.writerow([t, x, y, z])
        self.actual_file.flush()   # 及时写入，避免丢失

    def record_desired(self, x: float, y: float, z: float):
        """记录期望位置（全局坐标，仅僚机调用）"""
        if self.desired_writer is None:
            return
        t = self.node.get_clock().now().nanoseconds / 1e9
        self.desired_writer.writerow([t, x, y, z])
        self.desired_file.flush()

    def record_waypoints(self, waypoints: List[List[float]]):
        """记录规划路径（仅长机调用一次）"""
        if self.waypoints_writer is None:
            return
        for i, wp in enumerate(waypoints):
            self.waypoints_writer.writerow([i, wp[0], wp[1], wp[2]])
        self.waypoints_file.flush()

    def record_leader_target(self, x: float, y: float, z: float):
        """记录长机实时目标点（每个控制周期更新的期望位置）"""
        if self.leader_target_writer is None:
            return
        t = self.node.get_clock().now().nanoseconds / 1e9
        self.leader_target_writer.writerow([t, x, y, z])
        self.leader_target_file.flush()

    def close(self):
        """关闭所有文件句柄"""
        self.actual_file.close()
        if self.desired_file:
            self.desired_file.close()
        if self.waypoints_file:
            self.waypoints_file.close()
        if self.leader_target_file:
            self.leader_target_file.close()