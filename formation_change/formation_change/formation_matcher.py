#!/usr/bin/env python3
from typing import List, Tuple, Dict
import math


def _hungarian(cost_matrix: List[List[float]]) -> List[int]:
    """
    匈牙利算法求解最小化分配问题。

    :param cost_matrix: n×n 代价矩阵，cost_matrix[i][j] = 将无人机 i 分配给 offset j 的代价
    :return: assignment[j] = 分配给 offset j 的无人机索引 i
    """
    n = len(cost_matrix)
    if n == 0:
        return []
    if n == 1:
        return [0]

    # 复制并转为 float list
    cost = [list(row) for row in cost_matrix]

    # Step 1: 每行减去行最小值
    for i in range(n):
        min_val = min(cost[i])
        for j in range(n):
            cost[i][j] -= min_val

    # Step 2: 每列减去列最小值
    for j in range(n):
        min_val = min(cost[i][j] for i in range(n))
        for i in range(n):
            cost[i][j] -= min_val

    # 匹配状态
    match_j = [-1] * n   # offset j 匹配的无人机 i
    match_i = [-1] * n   # 无人机 i 匹配的 offset j
    max_match = 0

    # 初始贪心匹配加速
    for i in range(n):
        for j in range(n):
            if abs(cost[i][j]) < 1e-10 and match_j[j] == -1 and match_i[i] == -1:
                match_j[j] = i
                match_i[i] = j
                max_match += 1
                break

    while max_match < n:
        # 从每个未匹配的无人机尝试增广路径
        for start_i in range(n):
            if match_i[start_i] != -1:
                continue

            # BFS 找增广路径
            parent_j = [-1] * n
            queue = []
            slack = [float('inf')] * n
            slack_i = [-1] * n
            visited_i = [False] * n
            visited_j = [False] * n

            # 从 start_i 开始
            queue_i = [start_i]
            visited_i[start_i] = True
            found = False
            target_j = -1

            while not found:
                # 处理队列中的所有 i
                new_queue_i = []
                for i in queue_i:
                    for j in range(n):
                        if visited_j[j]:
                            continue
                        delta = cost[i][j]
                        if abs(delta) < 1e-10:
                            visited_j[j] = True
                            parent_j[j] = i
                            if match_j[j] == -1:
                                # 找到增广路径
                                found = True
                                target_j = j
                                break
                            next_i = match_j[j]
                            if not visited_i[next_i]:
                                visited_i[next_i] = True
                                new_queue_i.append(next_i)
                        elif delta < slack[j]:
                            slack[j] = delta
                            slack_i[j] = i
                    if found:
                        break
                if found:
                    break
                if not new_queue_i:
                    # 更新 slack，找最小 slack 值
                    min_slack = float('inf')
                    for j in range(n):
                        if not visited_j[j] and slack[j] < min_slack:
                            min_slack = slack[j]
                    # 调整矩阵
                    for i in range(n):
                        if visited_i[i]:
                            for j in range(n):
                                cost[i][j] -= min_slack
                    for j in range(n):
                        if visited_j[j]:
                            for i in range(n):
                                cost[i][j] += min_slack
                        elif slack[j] < float('inf'):
                            slack[j] -= min_slack
                    # 重新将 slack 中变为零的列加入
                    for j in range(n):
                        if not visited_j[j] and abs(slack[j]) < 1e-10:
                            visited_j[j] = True
                            parent_j[j] = slack_i[j]
                            if match_j[j] == -1:
                                found = True
                                target_j = j
                                break
                            next_i = match_j[j]
                            if not visited_i[next_i]:
                                visited_i[next_i] = True
                                new_queue_i.append(next_i)
                    if found:
                        break
                queue_i = new_queue_i

            if found:
                # 增广
                j = target_j
                while j != -1:
                    i = parent_j[j]
                    next_j = match_i[i]
                    match_j[j] = i
                    match_i[i] = j
                    j = next_j
                max_match += 1

    # 返回 assignment[j] = i
    return match_j


class FormationMatcher:
    """
    事件触发式阵型位置分配器（支持惯性坐标系），使用匈牙利算法做最优匹配。

    设计原则：
    - 首次进入编队时用匈牙利算法进行一次最优匹配，建立 drone_id -> offset_index 的映射
    - 匹配建立后直接按索引沿用，不再每周期重新计算距离和重分配
    - 仅在阵型切换 / 重置时重新触发匹配
    - 消除周期性匹配导致的收敛震荡（ping-pong 效应）
    """

    def __init__(self):
        self._last_assignment: Dict[int, int] = {}       # drone_id -> offset_index
        self._last_offsets: List[Tuple[float, float, float]] = []

    def match_positions_inertial(self,
                                 follower_inertial: Dict[int, Tuple[float, float, float]],
                                 formation_offsets: List[Tuple[float, float, float]]) -> Dict[int, Tuple[float, float, float]]:
        """
        在惯性坐标系下为每个僚机分配一个目标偏移量（即惯性目标位置）

        :param follower_inertial: {drone_id: (x, y, z)} 惯性坐标（相对长机）
        :param formation_offsets: 偏移列表 [(dx, dy, dz), ...] 长度等于僚机数量
        :return: {drone_id: (dx, dy, dz)} 每个僚机应追踪的偏移量（目标位置）
        """
        num_followers = len(follower_inertial)
        if num_followers == 0 or num_followers != len(formation_offsets):
            self._last_assignment = {}
            self._last_offsets = []
            return {}

        drone_ids = list(follower_inertial.keys())

        # ---- 已有匹配：直接按索引沿用 ----
        if self._last_assignment and len(self._last_offsets) == len(formation_offsets):
            assignment = {}
            new_last: Dict[int, int] = {}
            seen_indices: Dict[int, int] = {}  # index -> drone_id，检测重复

            for drone_id, idx in self._last_assignment.items():
                if drone_id in follower_inertial and idx < len(formation_offsets):
                    if idx in seen_indices:
                        # 检测到重复索引，降级为匈牙利重匹配
                        self._last_assignment = {}
                        self._last_offsets = []
                        return self._match_hungarian(follower_inertial, formation_offsets, drone_ids)
                    assignment[drone_id] = formation_offsets[idx]
                    new_last[drone_id] = idx
                    seen_indices[idx] = drone_id

            # 处理新出现的无人机
            unassigned_drones = [did for did in follower_inertial if did not in assignment]
            if unassigned_drones:
                used_offset = [False] * num_followers
                for idx in new_last.values():
                    used_offset[idx] = True
                drone_positions = [follower_inertial[pid] for pid in drone_ids]
                for drone_id in unassigned_drones:
                    drone_idx = drone_ids.index(drone_id)
                    dpos = drone_positions[drone_idx]
                    best_j = -1
                    best_dist = float('inf')
                    for j in range(num_followers):
                        if used_offset[j]:
                            continue
                        dist = math.hypot(dpos[0] - formation_offsets[j][0],
                                          dpos[1] - formation_offsets[j][1])
                        if dist < best_dist:
                            best_dist = dist
                            best_j = j
                    if best_j >= 0:
                        assignment[drone_id] = formation_offsets[best_j]
                        new_last[drone_id] = best_j
                        used_offset[best_j] = True

            # 最终验证：检查结果是否所有偏移量唯一
            result_offsets = list(assignment.values())
            if len(set(result_offsets)) != len(result_offsets):
                # 存在重复偏移 → 防御性降级为匈牙利重匹配
                self._last_assignment = {}
                self._last_offsets = []
                return self._match_hungarian(follower_inertial, formation_offsets, drone_ids)

            self._last_assignment = new_last
            self._last_offsets = formation_offsets
            return assignment

        # ---- 首次匹配（或 reset 后）：匈牙利算法 ----
        return self._match_hungarian(follower_inertial, formation_offsets, drone_ids)

    def _match_hungarian(self,
                         follower_inertial: Dict[int, Tuple[float, float, float]],
                         formation_offsets: List[Tuple[float, float, float]],
                         drone_ids: List[int]) -> Dict[int, Tuple[float, float, float]]:
        """用匈牙利算法计算最优分配"""
        n = len(drone_ids)
        drone_positions = [follower_inertial[pid] for pid in drone_ids]

        # 构建代价矩阵（水平距离）
        cost_matrix = []
        for dpos in drone_positions:
            row = []
            for off in formation_offsets:
                d = math.hypot(dpos[0] - off[0], dpos[1] - off[1])
                row.append(d)
            cost_matrix.append(row)

        # 匈牙利算法求解
        match_j = _hungarian(cost_matrix)  # match_j[j] = drone_index i

        # 构建结果
        assignment = {}
        new_last: Dict[int, int] = {}
        for j, i in enumerate(match_j):
            if i < n:
                drone_id = drone_ids[i]
                assignment[drone_id] = formation_offsets[j]
                new_last[drone_id] = j

        self._last_assignment = new_last
        self._last_offsets = formation_offsets
        return assignment

    def reset(self):
        """重置匹配状态（编队切换 / 重构时调用），下次匹配将重新匈牙利分配"""
        self._last_assignment = {}
        self._last_offsets = []
