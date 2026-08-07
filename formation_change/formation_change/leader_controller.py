#!/usr/bin/env python3
from typing import List, Optional, Tuple
import math

from .leader_path_follower import LeaderPathFollower


class LeaderController:
    """领航机控制器：管理路径跟随，输出目标位置（位置模式）"""

    def __init__(self, waypoints: List[List[float]], tolerance: float = 0.8,
                 max_step: float = 1.0, hover_position: Optional[List[float]] = None):
        """
        :param waypoints: 航点列表
        :param tolerance: 到达判定距离
        :param max_step: 单周期最大步长
        :param hover_position: 悬停模式下的固定目标位置 [x, y, z]。若提供则忽略 waypoints，始终返回此位置
        """
        self.hover_mode = hover_position is not None
        self.hover_position = hover_position
        if not self.hover_mode:
            self.path_follower = LeaderPathFollower(waypoints, tolerance, max_step)
        else:
            self.path_follower = None
        self.finished = False

    def update(self, current_pos: Tuple[float, float, float]) -> Optional[List[float]]:
        """
        更新领航机控制目标
        :param current_pos: 当前 (x, y, z)
        :return: 下一个目标点 [x, y, z]；若路径结束则返回 None
        """
        # 悬停模式：始终返回固定位置
        if self.hover_mode:
            return self.hover_position

        if self.finished:
            return None
        target = self.path_follower.get_current_target(current_pos)
        if target is None:
            self.finished = True
            return None
        self.path_follower.update(current_pos)
        return target

    def is_finished(self) -> bool:
        return self.finished