#!/usr/bin/env python3
"""
MPC 编队控制器 — 标准 QP 建模 + OSQP 求解

状态空间模型 (匀加速离散化):
  S_{k+1} = A·S_k + B·a_k
  S_k = [x, y, z, vx, vy, vz]^T ∈ R⁶
  a_k = [ax, ay, az]^T ∈ R³

A = [[1,0,0, dt,0, 0 ],
     [0,1,0, 0, dt,0 ],
     [0,0,1, 0, 0, dt],
     [0,0,0, 1, 0, 0 ],
     [0,0,0, 0, 1, 0 ],
     [0,0,0, 0, 0, 1 ]]

B = [[0.5dt², 0,      0     ],
     [0,      0.5dt², 0     ],
     [0,      0,      0.5dt²],
     [dt,     0,      0     ],
     [0,      dt,     0     ],
     [0,      0,      dt    ]]

QP 形式:
  min  ½ Uᵀ H U + gᵀ U
  s.t. -a_max ≤ a_k_axis ≤ a_max  (硬约束)
       J_vel + J_col           (软约束，在代价函数中)
"""

import numpy as np
from typing import List, Tuple
from scipy import sparse
import osqp


class MpcController:
    """双积分器 MPC 控制器，标准 QP 建模，OSQP 求解"""

    def __init__(
        self,
        horizon: int = 50,
        dt: float = 0.05,
        max_velocity: float = 5.0,
        max_acceleration: float = 3.0,
        pos_weight: float = 10.0,
        acc_weight: float = 1.0,
        vel_weight: float = 5.0,
        terminal_pos_weight: float = 20.0,
        terminal_vel_weight: float = 20.0,
        collision_weight: float = 50.0,
        safety_distance: float = 3.0,
        collision_iters: int = 3,
    ):
        self.N = horizon          # 预测步数
        self.dt = dt              # 离散时间步长
        self.v_max = max_velocity
        self.a_max = max_acceleration
        self.w_collision = collision_weight
        self.d_safe = safety_distance
        self.collision_iters = collision_iters

        # ---- 模块 1: 物理建模 (动力学矩阵) ----
        self._A, self._B = self._build_dynamics(dt)
        # ---- 模块 2: 预测矩阵 ----
        self._A_bar, self._B_bar = self._build_prediction_matrices()
        # ---- 模块 3: 代价函数矩阵 ----
        H, self._Q_bar = self._build_cost_matrices(
            pos_weight, acc_weight, vel_weight, terminal_pos_weight, terminal_vel_weight
        )
        # ---- 模块 4: 约束构建 + OSQP 求解器初始化 ----
        self._setup_osqp(H)

    # ==================================================================
    # 模块 1: 物理建模 — 连续时间双积分器 → 零阶保持离散化
    # ==================================================================
    @staticmethod
    def _build_dynamics(dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """构建离散时间状态空间矩阵 A(6×6), B(6×3)

        S_{k+1} = A·S_k + B·a_k

        假设 a_k 在一个控制周期内为常数（零阶保持），
        位置/速度满足匀加速运动。
        """
        A = np.eye(6)
        A[0, 3] = dt   # x += vx·dt
        A[1, 4] = dt   # y += vy·dt
        A[2, 5] = dt   # z += vz·dt

        B = np.zeros((6, 3))
        # 位置增量: 0.5·dt²·a
        B[0, 0] = 0.5 * dt * dt  # Δx = 0.5·ax·dt²
        B[1, 1] = 0.5 * dt * dt  # Δy = 0.5·ay·dt²
        B[2, 2] = 0.5 * dt * dt  # Δz = 0.5·az·dt²
        # 速度增量: dt·a
        B[3, 0] = dt  # Δvx = ax·dt
        B[4, 1] = dt  # Δvy = ay·dt
        B[5, 2] = dt  # Δvz = az·dt

        return A, B

    # ==================================================================
    # 模块 2: 预测矩阵 — 将 N 步轨迹表示为决策变量 U 的线性函数
    # ==================================================================
    def _build_prediction_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """构建 S_stack = A_bar·S_0 + B_bar·U

        其中 S_stack = [S_1; S_2; ...; S_N] ∈ R^{6N}
             U        = [a_0; a_1; ...; a_{N-1}] ∈ R^{3N}

        :return: A_bar (6N×6), B_bar (6N×3N)
        """
        N = self.N
        A, B = self._A, self._B
        n_s = 6   # 状态维度
        n_u = 3   # 输入维度

        A_bar = np.zeros((N * n_s, n_s))
        B_bar = np.zeros((N * n_s, N * n_u))

        # A_bar[k] = A^{k+1}
        A_power = np.eye(n_s)
        for k in range(N):
            A_power = A_power @ A
            A_bar[k * n_s:(k + 1) * n_s, :] = A_power

        # B_bar[k, i] = A^{k-i}·B  (仅当 i ≤ k)
        for k in range(N):
            for i in range(k + 1):
                B_block = np.linalg.matrix_power(A, k - i) @ B
                B_bar[k * n_s:(k + 1) * n_s, i * n_u:(i + 1) * n_u] = B_block

        return A_bar, B_bar

    # ==================================================================
    # 模块 3: 代价函数 — J = Σ||S_k-S_ref||²_Q + Σ||a_k||²_R + 终端代价
    # ==================================================================
    def _build_cost_matrices(
        self,
        q_pos: float,
        r_acc: float,
        q_vel: float,
        qf_pos: float,
        qf_vel: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """构建 QP 的 Hessian 矩阵 H 和加权矩阵 Q_bar

        J = (S_stack - S_ref)^T Q_bar (S_stack - S_ref) + U^T R_bar U
          = U^T (B_bar^T Q_bar B_bar + R_bar) U + 2·g₀^T·U + const

        其中 H = B_bar^T Q_bar B_bar + R_bar
             g = B_bar^T Q_bar (A_bar·S_0 - S_ref)

        :return: H (3N×3N), Q_bar (6N×6N)
        """
        N = self.N
        n_s = 6
        n_u = 3
        n_s_total = N * n_s
        n_u_total = N * n_u

        # 单步状态权重: diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        Q_step = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])

        # 终端状态权重: diag([qf_pos, qf_pos, qf_pos, qf_vel, qf_vel, qf_vel])
        Q_terminal = np.diag([qf_pos, qf_pos, qf_pos, qf_vel, qf_vel, qf_vel])

        # Q_bar: 6N×6N 块对角
        Q_bar = np.zeros((n_s_total, n_s_total))
        for k in range(N - 1):
            Q_bar[k * n_s:(k + 1) * n_s, k * n_s:(k + 1) * n_s] = Q_step
        # 最后一步用终端权重
        Q_bar[(N - 1) * n_s:N * n_s, (N - 1) * n_s:N * n_s] = Q_terminal

        # R_bar: 3N×3N 块对角 (每步加速度惩罚)
        R_step = np.diag([r_acc, r_acc, r_acc])
        R_bar = np.zeros((n_u_total, n_u_total))
        for k in range(N):
            R_bar[k * n_u:(k + 1) * n_u, k * n_u:(k + 1) * n_u] = R_step

        # H = B_bar^T Q_bar B_bar + R_bar
        H = self._B_bar.T @ Q_bar @ self._B_bar + R_bar

        return H, Q_bar

    # ==================================================================
    # 模块 4: 约束构建 + OSQP 求解器初始化
    # ==================================================================
    def _setup_osqp(self, H: np.ndarray):
        """构建盒约束并初始化 OSQP 求解器

        硬约束: -a_max ≤ a_k_axis ≤ a_max  (3N 个盒约束)
        """
        N = self.N
        n_u_total = N * 3  # 3N 个加速度变量

        # 盒约束
        lb = np.full(n_u_total, -self.a_max)
        ub = np.full(n_u_total, self.a_max)

        # OSQP 建立问题 (H 和约束不随时间变化)
        self._osqp = osqp.OSQP()
        self._osqp.setup(
            P=sparse.csc_matrix(H),
            q=np.zeros(n_u_total),
            A=sparse.eye(n_u_total, format='csc'),
            l=lb,
            u=ub,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=500,
            polish=False,   # 关闭 polish 避免终端日志刷屏
        )

    # ==================================================================
    # 梯度构造: g = B_bar^T·Q_bar·(A_bar·S_0 - S_ref)
    # ==================================================================
    def _build_gradient(
        self,
        S0: np.ndarray,           # 6D 初始状态
        S_ref: np.ndarray,        # 6D 目标状态 [px,py,pz,0,0,0]
    ) -> np.ndarray:
        """计算 QP 的线性项 g ∈ R^{3N}"""
        # 预测初始状态的自由演化
        S_pred_free = self._A_bar @ S0  # 6N

        # 参考轨迹: 所有步都是同一个目标状态
        N = self.N
        n_s = 6
        S_ref_stack = np.tile(S_ref, N)  # 6N

        # g = B_bar^T @ Q_bar @ (S_pred_free - S_ref_stack)
        g = self._B_bar.T @ self._Q_bar @ (S_pred_free - S_ref_stack)
        return g

    # ==================================================================
    # 碰撞梯度修正 (轴耦合，非二次，用梯度下降)
    # ==================================================================
    def _collision_gradient(
        self,
        U: np.ndarray,            # 3N 决策变量
        S0: np.ndarray,           # 6D 初始状态
        others: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    ) -> np.ndarray:
        """计算碰撞代价 J_col 对 U 的梯度 (∂J_col/∂U ∈ R^{3N})

        J_col = w·Σ_k Σ_j max(0, d_safe² - ||p_k - p_{j,k}||²)²
        """
        N = self.N
        n_u = 3

        # 预测自身轨迹
        S_stack = self._A_bar @ S0 + self._B_bar @ U  # 6N
        P_self = np.zeros((N, 3))  # 自身位置 N×3
        for k in range(N):
            P_self[k, 0] = S_stack[k * 6 + 0]
            P_self[k, 1] = S_stack[k * 6 + 1]
            P_self[k, 2] = S_stack[k * 6 + 2]

        grad = np.zeros(N * n_u)
        d_safe2 = self.d_safe * self.d_safe

        for other_pos, other_vel in others:
            # 外推其他僚机位置 (假设匀速)
            P_other = np.zeros((N, 3))
            for k in range(N):
                P_other[k, 0] = other_pos[0] + other_vel[0] * self.dt * (k + 1)
                P_other[k, 1] = other_pos[1] + other_vel[1] * self.dt * (k + 1)
                P_other[k, 2] = other_pos[2] + other_vel[2] * self.dt * (k + 1)

            dx = P_self[:, 0] - P_other[:, 0]
            dy = P_self[:, 1] - P_other[:, 1]
            dz = P_self[:, 2] - P_other[:, 2]
            d2 = dx * dx + dy * dy + dz * dz

            active = d2 < d_safe2
            if not np.any(active):
                continue

            factor = 4.0 * self.w_collision * (d2 - d_safe2)  # < 0

            for k in range(N):
                if not active[k]:
                    continue
                f = factor[k]
                # ∂J/∂p_x_k = f · (p_x_k - p_x_j_k)  = f · dx[k]
                dJ_dpk = np.array([f * dx[k], f * dy[k], f * dz[k]])  # 3D

                # ∂p_k / ∂U: p_k 受 a_i (i≤k) 影响
                # ∂p_k / ∂a_i = B_bar[6k:6k+3, 3i:3i+3]  (位置部分)
                for i in range(k + 1):
                    B_ki = self._B_bar[k * 6:k * 6 + 3, i * 3:(i + 1) * 3]  # 3×3
                    grad[i * 3:(i + 1) * 3] += B_ki.T @ dJ_dpk

        return grad

    # ==================================================================
    # 主入口: 求解 QP，输出速度指令
    # ==================================================================
    def compute_control(
        self,
        current_pos: Tuple[float, float, float],
        current_vel: Tuple[float, float, float],
        target_pos: Tuple[float, float, float],
        other_followers: List[Tuple[
            Tuple[float, float, float],
            Tuple[float, float, float],
        ]],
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
        # 构建初始状态 S0 和目标状态 S_ref
        S0 = np.array([
            current_pos[0], current_pos[1], current_pos[2],
            current_vel[0], current_vel[1], current_vel[2],
        ])
        S_ref = np.array([
            target_pos[0], target_pos[1], target_pos[2],
            0.0, 0.0, 0.0,  # 目标速度为 0
        ])

        # Step 1: 构建梯度并求解 QP
        g = self._build_gradient(S0, S_ref)

        # 更新 OSQP 的线性项 (热启动)
        self._osqp.update(q=g)
        res = self._osqp.solve()

        if res.info.status_val not in (1, 2):
            # OSQP 不收敛 → 回退: 盒约束下的解析解
            U = np.linalg.solve(
                self._B_bar.T @ self._Q_bar @ self._B_bar
                + np.eye(3 * self.N) * 1e-6,  # 正则化防奇异
                -g,
            )
            U = np.clip(U, -self.a_max, self.a_max)
        else:
            U = res.x  # 3N 维

        # Step 2: 碰撞规避梯度修正 (软约束)
        if other_followers and self.collision_iters > 0:
            lr = 0.1
            for _ in range(self.collision_iters):
                g_col = self._collision_gradient(U, S0, other_followers)
                U = np.clip(U - lr * g_col, -self.a_max, self.a_max)

        # Step 3: 取第一步加速度，转换为速度指令
        # a_0 = [ax, ay, az]
        a0 = U[0:3]

        # 惯性系速度指令 = v_current + a_0·dt
        cmd_v_inertial = np.array([
            current_vel[0] + a0[0] * self.dt,
            current_vel[1] + a0[1] * self.dt,
            current_vel[2] + a0[2] * self.dt,
        ])

        # 全局速度指令 = 惯性速度 + 长机速度 (前馈)
        cmd_v_global = cmd_v_inertial + np.array(leader_velocity)

        return float(cmd_v_global[0]), float(cmd_v_global[1]), float(cmd_v_global[2])
