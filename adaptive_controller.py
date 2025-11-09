import numpy as np
import networkx as nx

class AdaptiveController:
    """基于成本函数最小化的多尺度自适应控制器 - 对齐论文式(8)的 Nc 与 C_eff"""

    def __init__(self, power_grid_model, modal_analyzer=None):
        self.grid = power_grid_model
        self.modal_analyzer = modal_analyzer
        
        # 优化控制参数
        self.psi = 0.01
        self.l_max = 2
        self.E_max = 50.0

        ########################
        self.static_gain = -0.1
        ########################

        # 多尺度权重
        self.omega_l = 0.3
        self.omega_c = 0.4
        self.omega_g = 0.3
        
        # 时间权重参数（在 precompute_spectral_properties 中计算）
        self.beta = None
        self.sigma = None

        self.xi = 0.01
        
        # 窗口外的小常值控制（保持不变）
        self.pre_critical_control = -0.1 
        
        # 历史记录
        self.history = {
            'time': [],
            'Md': [],
            'control_energy': [],
            'control_signals': [],
            'entropy': [],
            'control_phase': []
        }
        
        # 谱/时间刻度
        self.eigenvalues_H = None
        self.eigenvectors_H = None
        self.eigenvalues_L = None
        self.eigenvectors_L = None
        self.tau_l = None
        self.tau_c = None
        self.t_star = None

        # 多尺度空间权重（按需实时计算）
        self.spatial_weights = None

        # 故障相关
        self.fault_start_time = None
        self.fault_end_time = None
        self.fault_entropy_values = []
        
        # 预计算谱特性
        self.precompute_spectral_properties()

        # 自适应控制激活窗口（单位：秒）
        self.adapt_window = 20.0     # tau_c 前后各 20s 生效（时间点保持不变）
        self.sigma_w = 40.0          # 保留字段，仅为向后兼容；不再用于 w(t)

        # 预计算 C_eff 的基线（无故障）
        self._Ceff_baseline = self._compute_ceff_from_adjacency(self.grid.adjacency)

    # ------- 图/中心性辅助 -------

    def _build_graph_from_adjacency(self, adjacency):
        """由邻接矩阵构造加权无向图（对称视为无向）。"""
        n = adjacency.shape[0]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        rows, cols = np.where(adjacency > 0)
        for i, j in zip(rows, cols):
            if i < j:  # 避免重复加边
                G.add_edge(int(i), int(j), weight=float(adjacency[i, j]))
        return G

    def _compute_ceff_from_adjacency(self, adjacency):
        """
        计算全局尺度有效中心性 C_eff(i)。
        这里采用 Katz centrality（可视为可实现的全局可达性指标），
        并自动选择 alpha < 1/ρ(A) 以保证收敛。
        """
        G = self._build_graph_from_adjacency(adjacency)
        # 光谱半径估计
        try:
            eigs = np.linalg.eigvals(adjacency)
            rho = max(1e-9, float(np.max(np.abs(eigs))))
        except Exception:
            rho = 1.0
        alpha = 0.9 / rho  # 保证 alpha * ρ(A) < 1
        # Katz 中心性（归一化）
        ce = nx.katz_centrality_numpy(G, alpha=alpha, beta=1.0, normalized=True, weight='weight')
        # 转为 numpy 向量，按节点索引顺序
        n = adjacency.shape[0]
        vec = np.zeros(n, dtype=float)
        for i in range(n):
            vec[i] = float(ce.get(i, 0.0))
        return vec

    def _effective_adjacency_with_fault(self, lam=0.0, fault_info=None):
        """
        构造受故障影响的“有效邻接”矩阵，用于计算 ΔC_eff。
        约定：若存在故障节点 i*，则将其相连边权按 1/(1+λ) 缩放（其余不变）。
        —— 该做法将全局连通/传播能力变化映射到 C_eff 的相对变化 Δ。
        """
        A = np.array(self.grid.adjacency, dtype=float, copy=True)
        if fault_info is None or 'node' not in fault_info:
            return A
        i_star = int(fault_info['node'])
        scale = 1.0 / max(1.0 + float(lam), 1e-9)
        # 缩放与故障节点相关的边
        A[i_star, :] *= scale
        A[:, i_star] *= scale
        # 保持对称性（数值安全）
        A = 0.5 * (A + A.T)
        return A

    # ------- 谱/时间参数 -------
    def precompute_spectral_properties(self):
        sp = self.grid.get_spectral_properties()

        # H 的谱（优先从模型拿）
        self.eigenvalues_H  = sp.get('eigenvalues_H', None)
        self.eigenvectors_H = sp.get('eigenvectors_H', None)
        if (self.eigenvalues_H is None) or (self.eigenvectors_H is None):
            try:
                evals_H, evecs_H = np.linalg.eig(self.grid.H)
                self.eigenvalues_H, self.eigenvectors_H = evals_H, evecs_H
            except Exception:
                self.eigenvalues_H, self.eigenvectors_H = None, None

        # L 的谱（若模型未提供则自算；L 对称，优先用 eigh）
        self.eigenvalues_L  = sp.get('eigenvalues_L', None)
        self.eigenvectors_L = sp.get('eigenvectors_L', None)
        if (self.eigenvalues_L is None) or (self.eigenvectors_L is None):
            try:
                evals_L, evecs_L = np.linalg.eigh(self.grid.L)
                self.eigenvalues_L, self.eigenvectors_L = evals_L, evecs_L
            except Exception:
                self.eigenvalues_L, self.eigenvectors_L = None, None

        self.tau_l  = sp['tau_l']
        self.tau_c  = sp['tau_c']
        self.t_star = sp['t_star']

        # 统一 σ：来自 τ_c 与 τ_l（保证正值）
        self.sigma = max((self.tau_c - self.tau_l) / 3.0, 1e-9)
        self.beta  = self.compute_optimal_beta()
        # spatial_weights 改为在需要时（含故障信息与 λ）计算

    # ------- g_i 计算（包含 Nc 与 ΔC_eff）-------
    def compute_spatial_weights(self, fault_info=None, lam=0.0):
        """
        计算多尺度空间权重 g_i：
          g_i = ω_l * log2(k_i+1)
              + ω_c * ∑_{m=2}^{N_c} |e_m(i)|^2
              + ω_g * ΔC_eff(i),
        并做 ||g||_2 = sqrt(n) 的归一化。

        关键：无故障/未进入自适应控制时，临界谱项使用 **L 的特征向量**；
             有故障（fault_info 非空）或处于自适应阶段时，使用 **H 的特征向量**。
        """
        n = self.grid.N
        g_i = np.zeros(n, dtype=float)

        # --- local: 度 ---
        degrees = np.sum(self.grid.adjacency, axis=1)
        local_term = self.omega_l * np.log2(degrees + 1.0)

        # --- critical: 由前 Nc 个非零模态能量累积（跳过特征向量索引0） ---
        # 选择谱基
        use_H_basis = (fault_info is not None)
        evecs = self.eigenvectors_H if use_H_basis else self.eigenvectors_L

        crit = np.zeros(n, dtype=float)
        if evecs is not None and evecs.shape[1] >= 2:
            N_c = min(int(np.log2(n)) + 1, evecs.shape[1])  # O(log n)
            for m in range(1, N_c):  # 从索引1开始（跳过零模）
                crit += np.square(evecs[:, m])
        critical_term = self.omega_c * crit

        # --- global: ΔC_eff ---
        C0 = self._Ceff_baseline
        A_eff = self._effective_adjacency_with_fault(lam=lam, fault_info=fault_info)
        Cf = self._compute_ceff_from_adjacency(A_eff)
        delta_ceff = Cf - C0
        global_term = self.omega_g * delta_ceff

        g_i = local_term + critical_term + global_term

        # --- 归一化：||g||_2 = sqrt(n) ---
        g_norm = float(np.linalg.norm(g_i))
        if g_norm > 0:
            g_i = g_i * np.sqrt(n) / g_norm
        return g_i

    # ------- 时间权重 -------
    def compute_time_weight(self, t):
        """论文式的高斯时间权重（全时刻有效，w(t)≥1）。"""
        return 1 + self.beta * np.exp(-(t - self.tau_c)**2 / (2 * self.sigma**2))

    def compute_time_weight_windowed(self, t):
        """
        兼容接口但行为修正：不再“窗口外置零”，而是直接返回论文式 w(t)。
        —— 这样 w(t) 与 I_w 的 σ 保持一致，且全时刻 ≥ 1；
        —— 窗口控制仅通过 α(t) 在 compute_control() 中实现平滑切换。
        """
        return self.compute_time_weight(t)

    # ===== 窗口内使用“钟形”SmoothStep门控 α(t)，两端为0，中点为1 =====
    def _alpha_windowed(self, t):
        """
        α(t) = bell_smoothstep(s),  s = (t - t0) / (t1 - t0)
        仅用于在 compute_control() 中把“常值控制”与“自适应控制”平滑插值；
        不影响 w(t) 的定义与取值。
        """
        t0 = self.tau_c - self.adapt_window
        t1 = self.tau_c + self.adapt_window
        if t <= t0 or t >= t1:
            return 0.0
        s = (t - t0) / max(t1 - t0, 1e-9)
        if s <= 0.5:
            u = 2.0 * s
            return 3.0 * u * u - 2.0 * u * u * u
        else:
            u = 2.0 * (1.0 - s)
            return 3.0 * u * u - 2.0 * u * u * u

    # ------- 成本/度量 -------
    def compute_functional_diversity(self, state, t):
        """
        Md(t) = S^f(t) - S^0(t)，同一时刻对照。
        注意：ModalAnalyzer.compute_instantaneous_entropy 只需 time_point。
        """
        if self.modal_analyzer is not None:
            current_entropy = self.modal_analyzer.compute_instantaneous_entropy(t)
            baseline_entropy = self.modal_analyzer.compute_entropy_baseline(time_point=t)
            return current_entropy - baseline_entropy
        else:
            return np.var(state) * 0.1
        
    def compute_control_energy(self, control_signals):
        return np.sum(control_signals**2)

    def compute_cost_function(self, t, state, control_signals, control_phase):
        Md = self.compute_functional_diversity(state, t)
        w_t = self.compute_time_weight_windowed(t)  # 现在为全时刻 ≥1 的论文式 w(t)
        control_energy = self.compute_control_energy(control_signals)
        current_entropy = 0.0
        if self.modal_analyzer is not None:
            current_entropy = self.modal_analyzer.compute_instantaneous_entropy(t)
        instantaneous_cost = w_t * abs(Md) + self.psi * control_energy
        self.history['time'].append(t)
        self.history['Md'].append(Md)
        self.history['control_energy'].append(control_energy)
        self.history['control_signals'].append(control_signals.copy())
        self.history['entropy'].append(current_entropy)
        self.history['control_phase'].append(control_phase)
        if len(self.history['time']) > 1:
            total_cost = self.custom_cumulative_integral()
        else:
            total_cost = instantaneous_cost
        return total_cost, instantaneous_cost
    
    def custom_cumulative_integral(self):
        if len(self.history['time']) < 2:
            return 0
        total = 0
        for i in range(1, len(self.history['time'])):
            t_i = self.history['time'][i]
            t_im1 = self.history['time'][i-1]
            dt = t_i - t_im1
            w_i = self.compute_time_weight_windowed(t_i)
            w_im1 = self.compute_time_weight_windowed(t_im1)
            cost_i = w_i * abs(self.history['Md'][i]) + self.psi * self.history['control_energy'][i]
            cost_im1 = w_im1 * abs(self.history['Md'][i-1]) + self.psi * self.history['control_energy'][i-1]
            total += 0.5 * (cost_i + cost_im1) * dt
        return total

    # ------- 基线增益/能量约束 -------
    def compute_baseline_gain(self, t_current):
        stability_gain = abs(np.mean(self.grid.A_i) + np.mean(self.grid.f_prime_i) + self.xi)
        time_weight_integral = self.compute_time_weight_integral()
        energy_gain = np.sqrt(self.E_max / (self.grid.N * time_weight_integral + 1e-12))
        max_gain_constraint = self.l_max / ((1 + self.beta) * np.sqrt(self.grid.N))
        baseline = -min(stability_gain, energy_gain, max_gain_constraint)
        return baseline
    
    def compute_time_weight_integral(self):
        # I_w 与 w(t) 使用相同的 σ，保持论文一致
        return self.t_star + 2 * self.beta * np.sqrt(2 * np.pi) * self.sigma

    def compute_optimal_beta(self):
        denominator = self.psi * self.grid.N * self.sigma * np.sqrt(2 * np.pi)
        if denominator > 0:
            beta_opt = np.sqrt(self.E_max / denominator) - 1
            return max(0, beta_opt)
        return 0

    # ========= 自适应阶段的 λ（或 γ）计算 =========
    def compute_gamma(self, fault_node, f_prime):
        """
        建议以 L 的第二特征向量(费德勒模)与 λ_{L2} 为尺度：
        γ = clip( |f'| * |e2_L[i]|^2 / ( D_x * λ_{L2} ), 0, 2 )
        """
        if self.eigenvectors_L is None or self.eigenvalues_L is None or len(self.eigenvalues_L) < 2:
            return 0.0
        e2 = self.eigenvectors_L[:, 1]
        lam2 = float(self.eigenvalues_L[1])
        Dx = float(getattr(self.grid, 'D_x', 0.2))
        denom = max(Dx * max(lam2, 1e-12), 1e-12)
        numer = abs(float(f_prime)) * (abs(float(e2[fault_node])) ** 2)
        gamma = numer / denom
        gamma = float(np.clip(gamma, 0.0, 2.0))
        return gamma

    def compute_entropy_rate_during_fault(self, current_time, current_entropy, fault_info=None):
        if fault_info is None:
            self.fault_start_time = None
            self.fault_end_time = None
            self.fault_entropy_values = []
            return 0
        fault_start = fault_info.get('start_time', 0)
        fault_duration = fault_info.get('duration', 0)
        fault_end = fault_start + fault_duration
        if fault_start <= current_time <= fault_end:
            if self.fault_start_time is None:
                self.fault_start_time = current_time
                self.fault_end_time = fault_end
                self.fault_entropy_values = [current_entropy]
                return 0
            self.fault_entropy_values.append(current_entropy)
            if len(self.fault_entropy_values) >= 2:
                denom = (current_time - self.history['time'][-2]) if len(self.history['time']) >= 2 else 0.2
                denom = max(denom, 1e-6)
                return (self.fault_entropy_values[-1] - self.fault_entropy_values[-2]) / denom
            else:
                return 0
        else:
            self.fault_start_time = None
            self.fault_end_time = None
            self.fault_entropy_values = []
            return 0

    ########################
    def compute_static_control(self, t, system_state, fault_info=None):
        """
        静态反馈：全网统一常数增益，不随时间变化。
        返回 shape=(N,) 的向量：l_i(t) ≡ static_gain
        """
        return np.ones(self.grid.N) * float(self.static_gain)
    ########################

    def compute_control(self, t, system_state, fault_info=None):
        """
        在 [tau_c-20, tau_c+20] 内启用自适应控制；区间外常值控制。
        —— 窗口内用“钟形”α(t)实现进入与退出的双向平滑；
        —— g_i 采用：local + critical(前 Nc 个非零模态) + global(ΔC_eff)；
        —— 论文中的(1+λ)缩放：窗口内对全网 g_i 同比放大（用户指定）。
        """
        # 每步刷新谱特性（保证 Nc/特征向量随 H/L 更新）
        self.precompute_spectral_properties()

        in_adapt_window = (self.tau_c - self.adapt_window) <= t <= (self.tau_c + self.adapt_window)

        if not in_adapt_window:
            control_phase = 'pre-critical'
            control_gains = np.ones(self.grid.N) * self.pre_critical_control
        else:
            # 自适应计算
            w_t = self.compute_time_weight_windowed(t)
            l_bar = self.compute_baseline_gain(t)

            lam = 0.0
            if fault_info is not None and 'node' in fault_info:
                f_prime = fault_info.get('f_prime', 0.0)
                lam = self.compute_gamma(int(fault_info['node']), f_prime)

            # 1) 先按论文式(8)计算 g_i（包含 ΔC_eff）
            g_base = self.compute_spatial_weights(fault_info=fault_info, lam=lam)

            # 2) 窗口内对全网 g_i 统一乘 (1+λ)
            g_eff = g_base * (1.0 + lam)

            adaptive_gains = w_t * g_eff * l_bar
            adaptive_gains = np.clip(adaptive_gains, -self.l_max, self.l_max)

            # 窗口内平滑切换
            alpha = self._alpha_windowed(t)  # α: 0→1→0 的钟形
            baseline_vec = np.ones(self.grid.N) * self.pre_critical_control
            control_gains = (1.0 - alpha) * baseline_vec + alpha * adaptive_gains
            control_phase = 'critical'

            # 轻微 EMA 抑制数值抖动（可保留/按需关闭）
            if len(self.history['control_signals']) > 0:
                previous_gains = self.history['control_signals'][-1]
                ema = 0.05
                control_gains = ema * control_gains + (1 - ema) * previous_gains

        # 记录成本等
        total_cost, instantaneous_cost = self.compute_cost_function(t, system_state, control_gains, control_phase)
        Md = self.compute_functional_diversity(system_state, t)
        current_entropy = 0.0
        if self.modal_analyzer is not None:
            current_entropy = self.modal_analyzer.compute_instantaneous_entropy(t)
        _ = self.compute_entropy_rate_during_fault(t, current_entropy, fault_info)

        return control_gains

    def apply_control(self, dynamics, control_gains, system_state):
        return dynamics + control_gains * system_state

    def update_control_parameters(self, performance_metrics):
        if 'entropy_rate' in performance_metrics:
            entropy_rate = performance_metrics['entropy_rate']
            if entropy_rate < -5.0:
                self.beta = min(self.beta * 1.0, 10.0)
        if 'average_control_energy' in performance_metrics:
            avg_energy = performance_metrics['average_control_energy']
            if avg_energy > self.E_max * 0.8:
                self.psi = min(self.psi * 1.2, 1.0)
                
    def get_control_info(self):
        info = {
            'beta': self.beta,
            'psi': self.psi,
            'sigma': self.sigma,
            'tau_c': self.tau_c,
            'pre_critical_control': self.pre_critical_control,
            'adapt_window': self.adapt_window,
            'sigma_w': self.sigma_w  # 仅为兼容保留
        }
        # 动态统计信息
        optimization_info = self.get_optimization_info()
        if optimization_info:
            info.update(optimization_info)
        # 提供 g_i 的基本统计（如已计算）
        if self.spatial_weights is not None:
            info.update({
                'spatial_weights_mean': float(np.mean(self.spatial_weights)),
                'spatial_weights_std': float(np.std(self.spatial_weights))
            })
        return info
    
    def get_optimization_info(self):
        if len(self.history['time']) == 0:
            return {}
        pre_critical_indices = [i for i, p in enumerate(self.history['control_phase']) if p == 'pre-critical']
        critical_indices = [i for i, p in enumerate(self.history['control_phase']) if p == 'critical']
        pre_critical_energy = np.mean([self.history['control_energy'][i] for i in pre_critical_indices]) if pre_critical_indices else 0
        critical_energy = np.mean([self.history['control_energy'][i] for i in critical_indices]) if critical_indices else 0
        return {
            'total_time_steps': len(self.history['time']),
            'average_Md': np.mean(np.abs(self.history['Md'])),
            'average_control_energy': np.mean(self.history['control_energy']),
            'pre_critical_steps': len(pre_critical_indices),
            'critical_steps': len(critical_indices),
            'pre_critical_avg_energy': pre_critical_energy,
            'critical_avg_energy': critical_energy
        }
    
    def reset_history(self):
        self.history = {
            'time': [],
            'Md': [],
            'control_energy': [],
            'control_signals': [],
            'entropy': [],
            'control_phase': []
        }
        self.fault_start_time = None
        self.fault_end_time = None
        self.fault_entropy_values = []


class LegacyAdaptiveController(AdaptiveController):
    """完全向后兼容的控制器版本，保持原始接口"""
    def __init__(self, power_grid_model):
        super().__init__(power_grid_model)
    def compute_control(self, t, system_state, fault_info=None):
        return super().compute_control(t, system_state, fault_info)
