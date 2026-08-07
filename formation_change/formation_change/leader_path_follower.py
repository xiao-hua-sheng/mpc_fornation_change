#!/usr/bin/env python3
from typing import List, Optional, Tuple
import math

class LeaderPathFollower:
    def __init__(self, waypoints: List[List[float]], tolerance: float = 0.5, max_step: float = 1.0):
        """
        max_step: 单次控制周期允许的最大移动距离（米），用于限制速度
        """
        self.waypoints = waypoints
        self.current_idx = 0
        self.tolerance = tolerance
        self.max_step = max_step
        self.finished = False

    def get_current_target(self, current_pos: Optional[Tuple[float, float, float]] = None) -> Optional[List[float]]:
        """
        返回当前目标点，如果提供了当前位置且距离大于 max_step，则返回沿方向截断后的点
        """
        if self.finished or self.current_idx >= len(self.waypoints):
            return None
        
        target = self.waypoints[self.current_idx]
        if current_pos is None:
            return target
        
        # 速度限制：计算从当前位置到目标点的向量，限制最大步长
        dx = target[0] - current_pos[0]
        dy = target[1] - current_pos[1]
        dz = target[2] - current_pos[2]
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
        if dist > self.max_step:
            # 截断
            ratio = self.max_step / dist
            limited_target = [
                current_pos[0] + dx * ratio,
                current_pos[1] + dy * ratio,
                current_pos[2] + dz * ratio
            ]
            return limited_target
        return target

    def update(self, current_pos: Tuple[float, float, float]) -> bool:
        if self.finished:
            return False
        target = self.waypoints[self.current_idx]
        dx = current_pos[0] - target[0]
        dy = current_pos[1] - target[1]
        dz = current_pos[2] - target[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq < self.tolerance * self.tolerance:
            self.current_idx += 1
            if self.current_idx >= len(self.waypoints):
                self.finished = True
                return False
            return True
        return False

    def is_finished(self) -> bool:
        return self.finished