#!/usr/bin/env python3
"""
MPC (Model Predictive Control) 编队控制器

基于双积分器模型，在长机为原点的惯性坐标系下，预测僚机未来轨迹，
通过在线优化求解最优加速度序列，输出速度指令给 PX4 飞控。

模型:
  p_{k+1} = p_k + v_k * dt + 0.5 * a_k * dt²
  v_{k+1} = v_k + a_k * dt

代价函数:
  J = Σ||p_k - p_ref||²_Qp + Σ||a_k||²_R + ||p_N - p_ref||²_Qfp + ||v_N||²_Qfv + J_col

约束:
  |v_k| ≤ v_max,  |a_k| ≤ a_max  (硬约束)
  |p_k - p_j,k| ≥ d_safe          (软约束, 梯度修正)
"""

import numpy as np
from typing import List, Tuple


class MpcController:
    """双积分器 MPC 控制器，纯 NumPy 实现，零外部依赖"""

    def __init__(
        self,
        horizon: int = 10,
        dt: float = 0.1,
        max_velocity: float = 5.0,
        max_acceleration: float = 3.0,
        pos_weight: float = 10.0,
        acc_weight: float = 1.0,
        vel_weight: float = 2.0,
        terminal_pos_weight: float = 20.0,                                                                              
        terminal_vel_weight: float = 10.0,
        collision_weight: float = 50.0,
        safety_distance: float = 3.0,
        collision_iters: int = 3,
    ):
        self.N = horizon
        self.dt = dt
        self.v_max = max_velocity
        self.a_max = max_acceleration
        self.w_collision = collision_weight
        self.d_safe = safety_distance
        self.collision_iters = collision_iters

        self._precompute_matrices(
            pos_weight, acc_weight, vel_weight, terminal_pos_weight, terminal_vel_weight
        )

    # ------------------------------------------------------------------
    # 预计算批量 QP 矩阵
    # ------------------------------------------------------------------
    def _precompute_matrices(
        self,
        q_pos: float,                          
        r_acc: float,
        q_vel: float,
        qf_pos: float,
        qf_vel: float,
    ):
        """构建并预计算 H⁻¹ 矩阵（常量，与当前状态无关）"""
        N = self.N
        dt = self.dt

        # --- B_p: N×N, 加速度到位置的映射 ---
        # p_k = ... + Σ_{i=0}^{k-1} (k-i-0.5)*dt² * a_i
        B_p = np.zeros((N, N))
        for k in range(1, N + 1):
            for i in range(k):
                B_p[k - 1, i] = (k - i - 0.5) * dt * dt

        # --- Q_p: N×N 对角, 位置代价 ---
        Q_p = np.diag([q_pos] * (N - 1) + [qf_pos])

        # --- R: N×N 对角, 加速度惩罚 ---
        R = np.diag([r_acc] * N)

        # --- L: 加速度累积到速度的映射 (v_k = v_0 + dt * Σ_{i<k} a_i) ---
        L = np.tril(np.ones((N, N)))

        # --- 终端速度代价 ---
        # v_N = v_0 + dt * Σ a_i  →  Uᵀ * (qf_vel * dt² * ones·onesᵀ) * U
        ones = np.ones((N, 1))
        J_N = ones @ ones.T  # N×N all-ones

        # Hessian: H = B_pᵀ Q_p B_p + R + q_vel * dt² * LᵀL + qf_vel * dt² * J_N
        self.H = B_p.T @ Q_p @ B_p + R + q_vel * dt * dt * L.T @ L + qf_vel * dt * dt * J_N
        self.H_inv = np.linalg.inv(self.H)

        # --- 用于构造 g 向量的常量部分 ---
        # g = B_pᵀ Q_p (A_p_p * p_0 + A_p_v * v_0 - P_ref)
        #   + q_vel * v_0 * dt * Lᵀ·1 + qf_vel * v_0 * dt * ones
        self._M_g_pos = B_p.T @ Q_p  # N×N
        k_idx = np.arange(1, N + 1).reshape(N, 1)
        self._A_p_v = k_idx * dt  # N×1
        self._g_vel_ones = (q_vel * dt * L.T @ ones) + (qf_vel * dt * ones)  # N×1

        # 碰撞梯度中需要的 B_p 转置切片
        self._B_p = B_p

    # ------------------------------------------------------------------
    # 无约束解析解
    # ------------------------------------------------------------------
    def _solve_unconstrained(
        self,
        p0: float,
        v0: float,
        p_ref: float,
    ) -> np.ndarray:
        """
        单轴无约束 QP 解析解，返回加速度序列 U (N×1)。
        J = Uᵀ H U + 2 gᵀ U,  最优: U = -H⁻¹ g
        """
        N = self.N
        # P_ref: N×1 都等于 p_ref
        P_ref = np.full((N, 1), p_ref)
        # A_p_p * p_0 + A_p_v * v_0
        pred = np.ones((N, 1)) * p0 + self._A_p_v * v0
        # g = B_pᵀ Q_p (pred - P_ref) + v0 * (q_vel*dt*Lᵀ·1 + qf_vel*dt*1)
        g = self._M_g_pos @ (pred - P_ref) + self._g_vel_ones * v0
        return -self.H_inv @ g  # N×1

    # ------------------------------------------------------------------
    # 加速度 → 速度 正向模拟
    # ------------------------------------------------------------------
    def _simulate_velocity(self, v0: float, U: np.ndarray) -> np.ndarray:
        """从加速度序列计算速度序列 V (N×1)，v_k = v_0 + dt * Σ_{i=0}^{k-1} a_i"""
        N = self.N
        V = np.zeros((N, 1))
        cumsum = 0.0
        for k in range(N):
            cumsum += U[k, 0]
            V[k, 0] = v0 + self.dt * cumsum
        return V

    def _simulate_position(self, p0: float, v0: float, U: np.ndarray) -> np.ndarray:
        """从加速度序列计算位置序列 P (N×1)"""
        N = self.N
        P = np.zeros((N, 1))
        v = v0
        p = p0
        for k in range(N):
            a = U[k, 0]
            v = v + a * self.dt
            p = p + v * self.dt
            P[k, 0] = p
        return P

    # ------------------------------------------------------------------
    # 约束投影
    # ------------------------------------------------------------------
    def _apply_constraints(self, U: np.ndarray, v0: float) -> np.ndarray:
        """对加速度序列施加加速度和速度约束（逐步前向投影）"""
        N = self.N
        U_out = U.copy()
        v = v0
        for k in range(N):
            # 加速度限幅
            U_out[k, 0] = np.clip(U_out[k, 0], -self.a_max, self.a_max)
            # 前向一步
            v_next = v + U_out[k, 0] * self.dt
            # 速度限幅：如果超限，修正加速度使速度恰好不超限
            if v_next > self.v_max:
                U_out[k, 0] = (self.v_max - v) / self.dt
                v_next = self.v_max
            elif v_next < -self.v_max:
                U_out[k, 0] = (-self.v_max - v) / self.dt
                v_next = -self.v_max
            v = v_next
        return U_out

    # ------------------------------------------------------------------
    # 碰撞梯度修正
    # ------------------------------------------------------------------
    def _collision_gradient(
        self,
        U_x: np.ndarray,
        U_y: np.ndarray,
        U_z: np.ndarray,
        p0: Tuple[float, float, float],
        v0: Tuple[float, float, float],
        others: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算碰撞惩罚项 J_col 对 U_x, U_y, U_z 的梯度。

        J_col = w * Σ_{k=1}^{N} Σ_{j} max(0, d_safe² - ||p_k - p_j_k||²)²

        ∂J_col/∂a_i_x = w * Σ_k Σ_j 4 * (d² - d_safe²) * (p_i_x - p_j_x) * ∂p_i_x/∂a_i_x
        (仅当 d² < d_safe² 时非零)
        """
        N = self.N
        p0_x, p0_y, p0_z = p0
        v0_x, v0_y, v0_z = v0

        # 预测自身位置
        P_x = self._simulate_position(p0_x, v0_x, U_x)
        P_y = self._simulate_position(p0_y, v0_y, U_y)
        P_z = self._simulate_position(p0_z, v0_z, U_z)

        grad_x = np.zeros((N, 1))
        grad_y = np.zeros((N, 1))
        grad_z = np.zeros((N, 1))

        d_safe2 = self.d_safe * self.d_safe

        for other_pos, other_vel in others:
            # 外推其他僚机位置（假设匀速）
            P_j_x = other_pos[0] + other_vel[0] * self.dt * np.arange(1, N + 1)
            P_j_y = other_pos[1] + other_vel[1] * self.dt * np.arange(1, N + 1)
            P_j_z = other_pos[2] + other_vel[2] * self.dt * np.arange(1, N + 1)

            dx = P_x.flatten() - P_j_x
            dy = P_y.flatten() - P_j_y
            dz = P_z.flatten() - P_j_z
            d2 = dx * dx + dy * dy + dz * dz

            # 仅在 d² < d_safe² 时有效
            active = d2 < d_safe2
            if not np.any(active):
                continue

            factor = 4.0 * self.w_collision * (d2 - d_safe2)  # 负值

            for k in range(N):
                if not active[k]:
                    continue
                fk = factor[k]
                # ∂p_x_k / ∂a_x_i = B_p[k, i], 同理 y, z
                # 但 B_p[k, i] 仅在 i <= k 时非零
                for i in range(k + 1):
                    B_p_ki = self._B_p[k, i]
                    grad_x[i, 0] += fk * dx[k] * B_p_ki
                    grad_y[i, 0] += fk * dy[k] * B_p_ki
                    grad_z[i, 0] += fk * dz[k] * B_p_ki

        return grad_x, grad_y, grad_z

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def compute_control(
        self,
        current_pos: Tuple[float, float, float],
        current_vel: Tuple[float, float, float],
        target_pos: Tuple[float, float, float],
        other_followers: List[
            Tuple[
                Tuple[float, float, float],  # pos (x, y, z)
                Tuple[float, float, float],  # vel (vx, vy, vz)
            ]
        ],
        leader_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[float, float, float]:
        """
        计算速度控制指令（全局坐标系）。

        :param current_pos:  当前惯性位置 (相对长机)
        :param current_vel:  当前惯性速度 (相对长机)
        :param target_pos:   目标惯性位置 (阵型偏移)
        :param other_followers: 其他僚机状态列表 [(pos, vel), ...]
        :param leader_velocity: 长机全局速度，用于前馈叠加
        :return: 全局速度指令 (vx, vy, vz) m/s
        """
        p0_x, p0_y, p0_z = current_pos
        v0_x, v0_y, v0_z = current_vel
        tgt_x, tgt_y, tgt_z = target_pos

        # --- Step 1: 各轴独立求解无约束最优加速度序列 ---
        U_x = self._solve_unconstrained(p0_x, v0_x, tgt_x)
        U_y = self._solve_unconstrained(p0_y, v0_y, tgt_y)
        U_z = self._solve_unconstrained(p0_z, v0_z, tgt_z)

        # --- Step 2: 加速度 & 速度约束投影 ---
        U_x = self._apply_constraints(U_x, v0_x)
        U_y = self._apply_constraints(U_y, v0_y)
        U_z = self._apply_constraints(U_z, v0_z)

        # --- Step 3: 碰撞规避梯度修正 ---
        if other_followers and self.collision_iters > 0:
            lr = 0.1  # 梯度步长
            for _ in range(self.collision_iters):
                gx, gy, gz = self._collision_gradient(
                    U_x, U_y, U_z, current_pos, current_vel, other_followers
                )
                U_x = U_x - lr * gx
                U_y = U_y - lr * gy
                U_z = U_z - lr * gz
                U_x = self._apply_constraints(U_x, v0_x)
                U_y = self._apply_constraints(U_y, v0_y)
                U_z = self._apply_constraints(U_z, v0_z)

        # --- 取第一步加速度，转换为速度指令 ---
        # v_cmd = v_current + a_0 * dt   (惯性系速度)
        cmd_vx_inertial = v0_x + U_x[0, 0] * self.dt
        cmd_vy_inertial = v0_y + U_y[0, 0] * self.dt
        cmd_vz_inertial = v0_z + U_z[0, 0] * self.dt

        # 转换为全局速度 = 惯性速度 + 长机速度（前馈）
        cmd_vx = cmd_vx_inertial + leader_velocity[0]
        cmd_vy = cmd_vy_inertial + leader_velocity[1]
        cmd_vz = cmd_vz_inertial + leader_velocity[2]

        return cmd_vx, cmd_vy, cmd_vz
