#!/usr/bin/env python3
"""
MPC 编队控制器 — 双积分器 QP 建模 + OSQP 求解，输出加速度指令

坐标系统一使用 PX4 NED: x=北, y=东, z=下。
所有输入/输出均为该坐标系下的量，不做符号翻转。

状态空间模型 (零阶保持离散化):
  S_k = [x, y, z, vx, vy, vz]^T ∈ R⁶
  a_k = [ax, ay, az]^T ∈ R³

  S_{k+1} = A·S_k + B·a_k

QP 形式:
  min  ½ Uᵀ H U + gᵀ U
  s.t. a_min ≤ a_k ≤ a_max      (加速度硬约束)
       v_min ≤ v_k ≤ v_max      (速度硬约束，每周期更新)

控制输出: a0 ∈ R³ 直接作为加速度指令
"""

import numpy as np
from typing import Tuple
from scipy import sparse
import osqp


class MpcController:
    """双积分器 MPC 控制器 — 标准 QP 建模，OSQP 求解，输出加速度指令"""

    def __init__(
        self,
        horizon: int = 20,
        dt: float = 0.05,
        max_velocity: float = 3.0,
        max_acceleration: float = 2.0,
        pos_weight: float = 20.0,
        vel_weight: float = 10.0,
        acc_weight: float = 0.5,
        terminal_pos_weight: float = 50.0,
        terminal_vel_weight: float = 20.0,
    ):
        self.N = horizon
        self.dt = dt
        self.v_max = max_velocity
        self.a_max = max_acceleration

        # ---- 1. 动力学矩阵 ----
        self._A, self._B = self._build_dynamics(dt)

        # ---- 2. 预测矩阵 A_bar, B_bar ----
        self._A_bar, self._B_bar = self._build_prediction_matrices()

        # ---- 3. 速度行提取矩阵 ----
        self._B_bar_vel = self._extract_velocity_B_bar()

        # ---- 4. 代价函数矩阵 H 和 Q_bar ----
        H, self._Q_bar = self._build_hessian_and_Q(
            pos_weight, vel_weight, acc_weight,
            terminal_pos_weight, terminal_vel_weight)

        # ---- 5. 初始化 OSQP ----
        self._setup_osqp(H)

        # ---- 6. 回退比例-微分控制器增益 ----
        self._kp = pos_weight / max(acc_weight, 1e-3) * 3.0
        self._kd = vel_weight / max(acc_weight, 1e-3) * 3.0

    # ==================================================================
    # 动力学矩阵
    # ==================================================================
    @staticmethod
    def _build_dynamics(dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """构建 A(6×6), B(6×3) — 零阶保持离散化双积分器"""
        A = np.eye(6)
        A[0, 3] = dt
        A[1, 4] = dt
        A[2, 5] = dt

        B = np.zeros((6, 3))
        B[0, 0] = 0.5 * dt * dt
        B[1, 1] = 0.5 * dt * dt
        B[2, 2] = 0.5 * dt * dt
        B[3, 0] = dt
        B[4, 1] = dt
        B[5, 2] = dt

        return A, B

    # ==================================================================
    # 预测矩阵
    # ==================================================================
    def _build_prediction_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """构建 S_stack = A_bar·S_0 + B_bar·U,  S_stack ∈ R^{6N}, U ∈ R^{3N}"""
        N = self.N
        A, B = self._A, self._B
        n_s, n_u = 6, 3

        A_bar = np.zeros((N * n_s, n_s))
        B_bar = np.zeros((N * n_s, N * n_u))

        A_pow = np.eye(n_s)
        for k in range(N):
            A_pow = A_pow @ A
            A_bar[k * n_s:(k + 1) * n_s, :] = A_pow

        for k in range(N):
            for i in range(k + 1):
                blk = np.linalg.matrix_power(A, k - i) @ B
                B_bar[k * n_s:(k + 1) * n_s, i * n_u:(i + 1) * n_u] = blk

        return A_bar, B_bar

    # ==================================================================
    # 速度行提取
    # ==================================================================
    def _extract_velocity_B_bar(self) -> np.ndarray:
        """从 B_bar 中提取速度行: V_stack = A_bar_vel·S_0 + B_bar_vel·U ∈ R^{3N}"""
        N = self.N
        B_bar_vel = np.zeros((3 * N, 3 * N))
        for k in range(N):
            src_start = k * 6 + 3  # 速度分量起始行
            B_bar_vel[k * 3:(k + 1) * 3, :] = self._B_bar[src_start:src_start + 3, :]
        return B_bar_vel

    # ==================================================================
    # Hessian 矩阵 + Q_bar
    # ==================================================================
    def _build_hessian_and_Q(self, q_pos, q_vel, r_acc, qf_pos, qf_vel) -> Tuple[np.ndarray, np.ndarray]:
        """构建 H = B_barᵀ·Q_bar·B_bar + R_bar ∈ R^{3N×3N}

        J = Σ_{k=0}^{N-2} ‖S_k - S_ref‖²_Q + ‖S_{N-1} - S_ref‖²_Qf + Σ ‖a_k‖²_R

        :return: (H, Q_bar)
        """
        N = self.N
        n_s, n_u = 6, 3

        Q_step = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        Q_term = np.diag([qf_pos, qf_pos, qf_pos, qf_vel, qf_vel, qf_vel])
        R_step = np.diag([r_acc, r_acc, r_acc])

        Q_bar = np.zeros((N * n_s, N * n_s))
        for k in range(N - 1):
            Q_bar[k * n_s:(k + 1) * n_s, k * n_s:(k + 1) * n_s] = Q_step
        Q_bar[(N - 1) * n_s:N * n_s, (N - 1) * n_s:N * n_s] = Q_term

        R_bar = np.zeros((N * n_u, N * n_u))
        for k in range(N):
            R_bar[k * n_u:(k + 1) * n_u, k * n_u:(k + 1) * n_u] = R_step

        H = self._B_bar.T @ Q_bar @ self._B_bar + R_bar
        # 确保对称正定（数值精度）
        H = 0.5 * (H + H.T)
        return H, Q_bar

    # ==================================================================
    # OSQP 初始化
    # ==================================================================
    def _setup_osqp(self, H: np.ndarray):
        """构建约束矩阵并初始化 OSQP"""
        N = self.N
        n_u_total = N * 3

        # A_constraint = [I; B_bar_vel] ∈ R^{6N × 3N}
        A_acc = np.eye(n_u_total)
        A_vel = self._B_bar_vel
        A_constraint = np.vstack([A_acc, A_vel])

        # 初始边界: 加速度固定, 速度待更新
        lb = np.concatenate([
            np.full(n_u_total, -self.a_max),
            np.full(n_u_total, -np.inf),
        ])
        ub = np.concatenate([
            np.full(n_u_total, self.a_max),
            np.full(n_u_total, np.inf),
        ])

        self._osqp = osqp.OSQP()
        self._osqp.setup(
            P=sparse.csc_matrix(H),
            q=np.zeros(n_u_total),
            A=sparse.csc_matrix(A_constraint),
            l=lb,
            u=ub,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=500,
            polish=False,
            warm_start=True,
        )

    # ==================================================================
    # 梯度构建
    # ==================================================================
    def _build_gradient(self, S0: np.ndarray, S_ref: np.ndarray) -> np.ndarray:
        """g = B_barᵀ·Q_bar·(A_bar·S_0 - S_ref_stack) ∈ R^{3N}"""
        S_pred_free = self._A_bar @ S0  # 6N
        S_ref_stack = np.tile(S_ref, self.N)  # 6N
        g = self._B_bar.T @ self._Q_bar @ (S_pred_free - S_ref_stack)
        return g

    # ==================================================================
    # 速度约束边界更新
    # ==================================================================
    def _update_velocity_bounds(self, S0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算速度约束的上下界

        v_k = A_bar_vel·S_0 + B_bar_vel·U
        约束: -v_max ≤ v_k ≤ v_max
        → -v_max - A_bar_vel·S_0 ≤ B_bar_vel·U ≤ v_max - A_bar_vel·S_0
        """
        N = self.N
        n_u_total = N * 3

        A_bar_vel = np.zeros((n_u_total, 6))
        for k in range(N):
            A_bar_vel[k * 3:(k + 1) * 3, :] = self._A_bar[k * 6 + 3:k * 6 + 6, :]

        offset = A_bar_vel @ S0  # 3N
        lb_vel = -self.v_max - offset
        ub_vel = self.v_max - offset
        return lb_vel, ub_vel

    # ==================================================================
    # 比例-微分回退控制器（输出加速度）
    # ==================================================================
    def _pd_fallback(self, S0: np.ndarray, S_ref: np.ndarray) -> np.ndarray:
        """当 OSQP 不收敛时，使用 PD 控制器输出加速度"""
        px, py, pz = S0[0], S0[1], S0[2]
        vx, vy, vz = S0[3], S0[4], S0[5] if len(S0) > 3 else (0.0, 0.0, 0.0)
        rx, ry, rz = S_ref[0], S_ref[1], S_ref[2]
        rvx, rvy, rvz = S_ref[3], S_ref[4], S_ref[5]

        ax = self._kp * (rx - px) + self._kd * (rvx - vx)
        ay = self._kp * (ry - py) + self._kd * (rvy - vy)
        az = self._kp * (rz - pz) + self._kd * (rvz - vz)

        a = np.array([ax, ay, az])
        a = np.clip(a, -self.a_max, self.a_max)
        return a

    # ==================================================================
    # 主入口 — 输出速度指令（从 QP 预测轨迹中段提取）
    # ==================================================================
    def compute_control(
        self,
        current_state: np.ndarray,       # [px, py, pz, vx, vy, vz] 惯性系
        target_state: np.ndarray,        # [px, py, pz, vx, vy, vz] 惯性系目标
        leader_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[float, float, float]:
        """
        计算全局速度控制指令。

        QP 求解最优加速度序列，然后从预测轨迹中段提取平滑速度指令。
        避免直接使用 a0 导致的 bang-bang 振荡。

        :param current_state: 惯性系当前状态 [px, py, pz, vx, vy, vz]
        :param target_state:  惯性系目标状态 [px, py, pz, vx, vy, vz]
        :param leader_velocity: 长机全局速度 (vx, vy, vz)，用于前馈
        :return: 全局速度指令 (vx_cmd, vy_cmd, vz_cmd) m/s
        """
        S0 = np.asarray(current_state, dtype=np.float64).ravel()
        S_ref = np.asarray(target_state, dtype=np.float64).ravel()

        # Step 1: 构建梯度
        g = self._build_gradient(S0, S_ref)

        # Step 2: 更新速度约束边界
        lb_vel, ub_vel = self._update_velocity_bounds(S0)
        N = self.N
        n_u_total = N * 3
        lb_full = np.concatenate([np.full(n_u_total, -self.a_max), lb_vel])
        ub_full = np.concatenate([np.full(n_u_total, self.a_max), ub_vel])

        # Step 3: 求解 QP
        self._osqp.update(q=g, l=lb_full, u=ub_full)
        res = self._osqp.solve()

        # Step 4: 从 QP 预测轨迹提取速度指令
        # 取预测轨迹前半段的平均速度（步 k=step_ahead），比 v0+a0*dt 更平滑
        # step_ahead 太小 → 近似 a0*dt 的 bang-bang；太大 → 响应迟钝
        if res.info.status_val in (1, 2):
            U = res.x
            # 预测完整状态轨迹: S_stack = A_bar·S_0 + B_bar·U ∈ R^{6N}
            S_pred = self._A_bar @ S0 + self._B_bar @ U

            # 取第 step_ahead 步的预测位置和速度
            step_ahead = min(N // 3, 10)  # horizon 的前 1/3，最多 10 步
            k = step_ahead - 1  # 0-based index
            idx = k * 6
            pred_pos = S_pred[idx:idx + 3]
            pred_vel = S_pred[idx + 3:idx + 6]

            # 速度指令 = 预测速度（QP 规划的中段速度）
            v_cmd_inertial = pred_vel.copy()
            # 额外限幅：不超过从当前位置以 v_max 直接趋近目标的速度
            pos_err = S_ref[0:3] - S0[0:3]
            dist = np.linalg.norm(pos_err)
            if dist > 0.01:
                # 距离越小，允许的最大速度越小（线性缩放）
                max_speed = min(self.v_max, dist * 1.5)
                v_mag = np.linalg.norm(v_cmd_inertial)
                if v_mag > max_speed:
                    v_cmd_inertial = v_cmd_inertial / v_mag * max_speed
            # 全局限幅
            v_cmd_inertial = np.clip(v_cmd_inertial, -self.v_max, self.v_max)
        else:
            # Fallback: PD 控制器输出速度
            a_fb = self._pd_fallback(S0, S_ref)
            v_cmd_inertial = S0[3:6] + a_fb * self.dt
            v_cmd_inertial = np.clip(v_cmd_inertial, -self.v_max, self.v_max)

        # Step 5: 前馈叠加 — 惯性速度 + 长机速度 = 全局速度指令
        lvx, lvy, lvz = leader_velocity
        vx_cmd = float(v_cmd_inertial[0] + lvx)
        vy_cmd = float(v_cmd_inertial[1] + lvy)
        vz_cmd = float(v_cmd_inertial[2] + lvz)

        # 再次限幅
        v_mag = np.sqrt(vx_cmd**2 + vy_cmd**2 + vz_cmd**2)
        if v_mag > self.v_max:
            scale = self.v_max / v_mag
            vx_cmd *= scale
            vy_cmd *= scale
            vz_cmd *= scale

        return vx_cmd, vy_cmd, vz_cmd
