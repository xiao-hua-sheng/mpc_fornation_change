#!/usr/bin/env python3
from typing import Set, Dict, Tuple


class FormationSyncManager:
    """多机起飞同步与高度就绪检查"""

    def __init__(self, total_drones: int, my_id: int, flight_height: float):
        self.total_drones = total_drones
        self.my_id = my_id
        self.flight_target_z = -abs(flight_height)

        # 起飞就绪集合（已发布 ready 的无人机 ID）
        self.ready_set: Set[int] = set()
        self.all_ready = False

        # 用于检查所有僚机是否已到达目标高度
        self.formation_ready = False

    def add_ready(self, drone_id: int) -> bool:
        """记录无人机已准备起飞，返回当前是否全部就绪"""
        self.ready_set.add(drone_id)
        if not self.all_ready and len(self.ready_set) >= self.total_drones:
            self.all_ready = True
        return self.all_ready

    def all_ready_for_takeoff(self) -> bool:
        return self.all_ready

    def ready_count(self) -> int:
        """返回当前已就绪的无人机数量"""
        return len(self.ready_set)

    def check_height_ready(self,
                           other_positions: Dict[int, Tuple[float, float, float]],
                           current_z: float,
                           tolerance: float = 0.2) -> bool:
        """
        检查所有无人机是否都已到达目标高度
        :param other_positions: 其他无人机的位置字典 {id: (x,y,z)}
        :param current_z: 当前无人机的高度
        :param tolerance: 高度允许误差
        :return: 所有无人机（包括自身）是否到达目标高度
        """
        if self.formation_ready:
            return True

        # 检查自己
        if abs(current_z - self.flight_target_z) > tolerance:
            return False

        # 检查所有其他无人机
        for did, pos in other_positions.items():
            if abs(pos[2] - self.flight_target_z) > tolerance:
                return False

        self.formation_ready = True
        return True

    def is_formation_ready(self) -> bool:
        return self.formation_ready