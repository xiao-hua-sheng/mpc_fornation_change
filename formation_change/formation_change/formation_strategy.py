#!/usr/bin/env python3
from typing import List, Tuple
import math


class FormationStrategy:
    def get_offsets(self, leader_pos: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
        raise NotImplementedError

    def get_offsets_for_followers(self, num_followers: int) -> List[Tuple[float, float, float]]:
        """根据僚机数量生成对应数量的偏移量（机体坐标系下的相对位置）"""
        raise NotImplementedError


class RadialFormation(FormationStrategy):
    """
    径向阵型：所有僚机分布在以长机为圆心的圆弧上。
    长机在前方，僚机在后方弧形上均匀分布。

    :param radius: 到长机的水平距离
    :param angle_range_deg: 扇形角度范围（度），0表示单点，360表示全圆
    :param direction: 'front'（前方）、'rear'（后方）、'both'（两侧）
    """
    def __init__(self, radius: float = 3.0, angle_range_deg: float = 120.0, direction: str = 'rear'):
        self.radius = radius
        self.angle_range = math.radians(angle_range_deg)
        self.direction = direction  # 'front', 'rear', 'both'

    def get_offsets_for_followers(self, num_followers: int) -> List[Tuple[float, float, float]]:
        offsets = []
        if num_followers == 0:
            return offsets

        # 以扇区中心角为基准，向两侧展开
        mid_angle_map = {
            'front': 0.0,
            'rear': math.pi,
            'both': 0.0,
        }
        mid_angle = mid_angle_map.get(self.direction, math.pi)
        start_angle = mid_angle - self.angle_range / 2
        end_angle = mid_angle + self.angle_range / 2

        for i in range(num_followers):
            if num_followers == 1:
                angle = mid_angle
            else:
                angle = start_angle + i * (end_angle - start_angle) / (num_followers - 1)
            dx = self.radius * math.cos(angle)
            dy = self.radius * math.sin(angle)
            offsets.append((dx, dy, 0.0))
        return offsets

    def get_offsets(self, leader_pos: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
        return self.get_offsets_for_followers(2)


class TriangleFormation(FormationStrategy):
    """
    三角阵型：长机在三角形顶点（前方），僚机沿等腰三角形的两腰排列。
    僚机按层（rank）分布在两腰上：第 k 层有左右各一架，奇数时最后一层只有一架。

    :param lateral_distance: 三角形底边半宽 (m)，即最后一层僚机的最大横向偏移
    :param longitudinal_distance: 顶点到底边的垂直距离 (m)，即最后一层僚机的纵向偏移
    """
    def __init__(self, lateral_distance: float = 2.0, longitudinal_distance: float = 2.0):
        self.lateral = lateral_distance
        self.longitudinal = longitudinal_distance

    def get_offsets_for_followers(self, num_followers: int) -> List[Tuple[float, float, float]]:
        offsets = []
        if num_followers == 0:
            return offsets

        if num_followers == 1:
            # 单机时置于正后方
            offsets.append((-self.longitudinal, 0.0, 0.0))
            return offsets

        # 按层排列：第 k 层（k=0..layers-1）在左右各放一架
        # 当 N 为奇数时，最后一层只放左侧一架
        layers = (num_followers + 1) // 2  # ceil(N/2)
        placed = 0
        for k in range(layers):
            t = (k + 1) / layers  # 沿腰线的比例，从 1/layers 到 1.0
            dx = -self.longitudinal * t
            dy = self.lateral * t

            # ROS body 帧: x=前, y=左手边
            # 左侧 (y>0)
            offsets.append((dx, dy, 0.0))
            placed += 1
            if placed >= num_followers:
                break

            # 右侧 (y<0)
            offsets.append((dx, -dy, 0.0))
            placed += 1
            if placed >= num_followers:
                break

        return offsets

    def get_offsets(self, leader_pos):
        return self.get_offsets_for_followers(2)


class VFormation(FormationStrategy):
    """
    V形阵型：长机在V字顶点（前方），僚机沿两条射线向后张开排列。
    僚机交替分配在左右两条射线上（左1, 右1, 左2, 右2, ...）。

    :param angle_deg: V字半张角（度），射线与前进方向的夹角
    :param distance: 沿射线分布的总距离 (m)，最远的僚机在射线上的距离
    """
    def __init__(self, angle_deg: float = 45.0, distance: float = 3.0):
        self.angle_rad = math.radians(angle_deg)
        self.distance = distance

    def get_offsets_for_followers(self, num_followers: int) -> List[Tuple[float, float, float]]:
        if num_followers == 0:
            return []

        if num_followers == 1:
            # 单机时置于正后方
            return [(-self.distance, 0.0, 0.0)]


        # 交替分配索引：左=[0,2,4,...] 右=[1,3,5,...]
        left_indices = []
        right_indices = []
        for i in range(num_followers):
            if i % 2 == 0:
                left_indices.append(i)
            else:
                right_indices.append(i)

        # 计算间距：在总距离 distance 内均匀分布
        max_rank = max(len(left_indices), len(right_indices))
        spacing = self.distance / max_rank if max_rank > 0 else self.distance

        result = [None] * num_followers

        # ROS body 帧: x=前, y=左手边。左臂 y>0, 右臂 y<0。
        for rank, idx in enumerate(left_indices):
            dist = spacing * (rank + 1)
            dx = -dist * math.cos(self.angle_rad)
            dy = dist * math.sin(self.angle_rad)   # y>0 = 左侧
            result[idx] = (dx, dy, 0.0)

        for rank, idx in enumerate(right_indices):
            dist = spacing * (rank + 1)
            dx = -dist * math.cos(self.angle_rad)
            dy = -dist * math.sin(self.angle_rad)  # y<0 = 右侧
            result[idx] = (dx, dy, 0.0)

        return result

    def get_offsets(self, leader_pos):
        return self.get_offsets_for_followers(2)


class CircleFormation(FormationStrategy):
    """
    圆形阵型：长机在圆心，僚机均匀分布在一个圆上。

    :param radius: 圆半径 (m)
    """
    def __init__(self, radius: float = 6.0):
        self.radius = radius

    def get_offsets_for_followers(self, num_followers: int) -> List[Tuple[float, float, float]]:
        if num_followers == 0:
            return []

        offsets = []
        for i in range(num_followers):
            angle = 2.0 * math.pi * i / num_followers
            dx = self.radius * math.cos(angle)
            dy = self.radius * math.sin(angle)
            offsets.append((dx, dy, 0.0))
        return offsets

    def get_offsets(self, leader_pos):
        return self.get_offsets_for_followers(2)
