# 这段代码实现了一个 模态分析工具类 (ModalAnalyzer)，
# 用于对电力系统的动态行为进行模态分析，
# 特别是针对 IEEE 39节点电力系统。
# 它依赖于 Kuramoto模型 和系统的 特征值分析，
# 主要目标是计算系统的 模态权重、功能多样性、香农熵 等指标，并进行 特征值扰动分析。

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

#类的作用：ModalAnalyzer 类的主要功能是对电力系统进行模态分析，分析电力系统的 特征值、模态权重、功能多样性 等内容
class ModalAnalyzer:
    """模态分析工具类"""

# 初始化时接受一个电力系统模型作为输入，并确保系统矩阵 H 已构建。
# 如果 H 矩阵尚未构建，调用 build_system_matrix_H 方法构建。
# 然后，通过 get_spectral_properties 获取系统的 谱特性，包括 H 矩阵的特征值和特征向量等。
# 该部分与文中的多尺度谱分析部分相关，尤其是公式中的 H = -diag(a_i) + D_x·L。    
    def __init__(self, power_grid_model):
        self.grid = power_grid_model
        # 确保系统矩阵H已构建
        if not hasattr(self.grid, 'H') or self.grid.H is None:
            self.grid.build_system_matrix_H()
        self.spectral = self.grid.get_spectral_properties()

# 功能：计算系统的 模态权重，用于表示在特定时刻各模态对系统状态的贡献。
# 该方法利用 H 矩阵的特征值和特征向量来计算模态的激活程度，并基于时间进行衰减。
# 公式（定义2）：在文中，功能多样性 Md 的计算依赖于系统模态的激活程度，这一过程就是通过 模态权重 来完成的。
# 这里通过计算系统状态向量与特征向量的内积来得到 模态激活，然后使用 exp(-λ_m * t) 来表示模态随时间的衰减。
# 公式（Tool 2）：该方法的核心部分就是基于特征值的衰减来计算模态的权重，类似于 分区函数 Z(t) = Tr(exp(-tH))，表示模态随时间变化的动态行为。        
    def compute_modal_weights(self, time_point):
        """
        使用系统矩阵H计算模态权重 - 根据图片公式修改
        ν_m = e^(-tλ_m) / Z_t
        Args:
            time_point: 时间点
        Returns:
            modal_weights: 模态权重分布
        """
        # 修复：使用正确的键名
        eigenvalues_H = self.spectral['eigenvalues_H']
        
        # 计算分区函数 Z_t
        Z_t = self.compute_partition_function(time_point)
        
        modal_weights = []
        
        for m in range(len(eigenvalues_H)):
            # 根据图片公式计算权重: ν_m = e^(-tλ_m) / Z_t
            weight = np.exp(-eigenvalues_H[m] * time_point) / Z_t
            modal_weights.append(weight)
            
        return np.array(modal_weights)

# 功能：计算系统 Md，通过比较系统在不同时间点的 瞬时熵 与基准熵的差异来反映功能多样性的变化。
# 定义2：计算 Md，即 Md = S(t) - S(0)，其中 S(t) 是系统在时间 t 的熵，而 S(0) 是基准熵（即无故障情况下的熵）。
# 此方法通过 current_entropy - baseline_entropy 来实现 Md 的计算。
# Tool 3：香农熵的计算也依赖于对各模态权重的评估，瞬时熵 是用来描述系统当前状态的多样性和混乱程度。
# 它是通过对模态权重的对数加权求和来实现的。   
    def compute_functional_diversity(self, time_points):
        """
        计算功能多样性 Md(t) = S^f(t) - S^0(t)
        其中 S^f(t) 为当前（含故障/控制）条件下的熵，S^0(t) 为“无故障参数”在同一时刻的熵。
        Args:
            time_points: 一维时间点数组
        Returns:
            Md_series: Md 的时间序列
            entropy_series: S^f(t) 的时间序列
        """
        Md_series = []
        entropy_series = []
        for t in time_points:
            # 当前条件下的熵（可能包含故障/控制）
            current_entropy = self.compute_instantaneous_entropy(t)
            # 相同时刻、无故障参数的基准熵
            baseline_entropy = self.compute_entropy_baseline(time_point=t)
            Md = current_entropy - baseline_entropy
            Md_series.append(Md)
            entropy_series.append(current_entropy)
        return np.array(Md_series), np.array(entropy_series)

# 功能：计算系统在某一时刻的 瞬时香农熵，该熵度量了系统当前状态的多样性和不确定性。
# Tool 3：香农熵公式 S(t) = -∑(ν_m * log2(ν_m))，其中 ν_m 是模态 m 的权重。
# 该方法通过计算模态权重并应用香农熵公式来计算系统在给定时间点的 熵。
# Tool 2：分区函数 Z(t) = Tr(exp(-tH)) 也与熵的变化密切相关，因为 熵的增减 与系统的 模态分布（由分区函数决定）直接关联。    
    def compute_instantaneous_entropy(self, time_point):
        """
        计算瞬时香农熵 - 使用最新的谱特性，根据图片公式修改
        """
        # 每次都获取最新的谱特性，而不是使用缓存的
        spectral = self.grid.get_spectral_properties()
        
        # 使用最新的特征值和特征向量
        eigenvalues_H = spectral['eigenvalues_H']
        
        # 计算模态权重 - 根据图片公式
        modal_weights = self.compute_modal_weights(time_point)
        
        # 移除零权重避免log(0)
        non_zero_weights = np.array(modal_weights)
        non_zero_weights = non_zero_weights[non_zero_weights > 1e-10]
        
        if len(non_zero_weights) == 0:
            return 0
            
        # 计算香农熵（以2为底）
        entropy = -np.sum(non_zero_weights * np.log2(non_zero_weights))
        return entropy
    
    def compute_entropy_baseline(self, time_point=None, num_samples=None):
        """
        计算“无故障参数”下、与给定时刻相同的基准熵 S^0(t)。
        - time_point: None 时默认 0.0（为兼容旧代码）
        - num_samples: 仅保留作为兼容占位参数，无实际用途
        """
        if time_point is None:
            time_point = 0.0
    
        A_i_no_fault = (self.grid.P_mech - self.grid.P_load) / self.grid.M
        a0 = A_i_no_fault + self.grid.l_i
        H0 = -np.diag(a0) + self.grid.D_x * self.grid.L
    
        eigenvalues_H0 = np.linalg.eigvals(H0)
        Z_t0 = np.sum(np.exp(-time_point * eigenvalues_H0))
        weights0 = np.exp(-time_point * eigenvalues_H0) / (Z_t0 + 1e-300)
    
        non_zero = weights0[weights0 > 1e-12]
        if len(non_zero) == 0:
            return 0.0
        S0 = -np.sum(non_zero * np.log2(non_zero))
        return float(np.real(S0))


# 功能：分析特征值扰动，基于 一阶扰动理论 预测在故障节点处的扰动如何影响系统特征值。
# 该方法计算扰动并预测新的特征值。
# 公式：λ_Hm = λ_m^(0) - f'|e_m^(i)|^2*，这是 文章中一阶扰动理论 的公式。
# 它描述了当故障发生在节点 i* 时，如何影响系统的特征值（λ_Hm）。    
    def analyze_eigenvalue_perturbation(self, fault_node, f_prime):
        """
        分析特征值扰动（对应文章一阶扰动理论）
        λ_Hm = λ_m^(0) - f'|e_m^(i*)|^2
        """
        # 修复：使用正确的键名
        eigenvalues_H = self.spectral['eigenvalues_H']
        eigenvectors_H = self.spectral['eigenvectors_H']
        
        eigenvalue_shifts = []
        predicted_eigenvalues = []
        
        for m in range(len(eigenvalues_H)):
            # 计算扰动：Δλ = -f' * |e_m^(i*)|^2
            shift = -f_prime * (np.abs(eigenvectors_H[fault_node, m]) ** 2)
            eigenvalue_shifts.append(shift)
            predicted_eigenvalues.append(eigenvalues_H[m] + shift)
        
        return {
            'original_eigenvalues': eigenvalues_H,
            'shifts': eigenvalue_shifts,
            'predicted_eigenvalues': predicted_eigenvalues
        }

# 功能：计算分区函数 Z(t) = Tr(exp(-tH))，用于描述模态的时间依赖性。该函数的作用是综合所有模态的衰减信息。
# Tool 2：分区函数的计算是 文章中的工具2，描述了 分区函数 如何通过系统的 特征值 来描述系统的时间演化。    
    def compute_partition_function(self, time_point):
        """
        计算分区函数 Z_t = Tr(exp(-tH))
        对应文章Tool 2
        """
        # 修复：使用正确的键名
        eigenvalues_H = self.spectral['eigenvalues_H']
        # 使用求和方式计算分区函数：Z_t = ∑_m e^{-t λ_m}
        Z_t = np.sum(np.exp(-time_point * eigenvalues_H))
        return Z_t

# 功能：计算 有效模式数（N_eff），即系统的功能多样性。通过计算 熵，然后根据 N_eff = 2^S(t) 公式计算。
# 定义2：有效模式数的计算直接来自文中的定义2，描述了系统的 有效模态数 随熵变化的关系。    
    def compute_effective_modes(self, time_point):
        """
        计算有效模式数 N_eff = 2^S_t
        对应文章定义2
        """
        entropy = self.compute_instantaneous_entropy(time_point)
        return 2 ** entropy

# 新增功能：绘制无故障情况下0-100秒的熵St变化曲线
    def plot_entropy_curve_no_fault(self, t_end=100, num_points=1000):
        """
        绘制0-t_end秒无故障熵St的变化曲线
        Args:
            t_end: 结束时间（秒）
            num_points: 时间点数量
        """
        # 生成时间点
        time_points = np.linspace(0, t_end, num_points)
        
        # 计算每个时间点的熵
        entropy_values = []
        for t in time_points:
            entropy = self.compute_instantaneous_entropy(t)
            entropy_values.append(entropy)
        
        # 绘制曲线
        plt.figure(figsize=(12, 8))
        plt.plot(time_points, entropy_values, 'b-', linewidth=2, label='熵 S(t)')
        plt.xlabel('时间 (秒)', fontsize=12)
        plt.ylabel('香农熵 S(t)', fontsize=12)
        plt.title('IEEE 39节点系统无故障情况下熵随时间变化曲线', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=12)
        
        # 标记关键点
        tau_c = self.grid.get_spectral_properties()['tau_c']
        entropy_tau_c = self.compute_instantaneous_entropy(tau_c)
        plt.axvline(x=tau_c, color='r', linestyle='--', alpha=0.7, 
                   label=f'临界时间尺度 τ_c = {tau_c:.2f}s')
        plt.plot(tau_c, entropy_tau_c, 'ro', markersize=8)
        
        # 添加文本标注
        plt.annotate(f'τ_c = {tau_c:.2f}s\nS(τ_c) = {entropy_tau_c:.3f}', 
                    xy=(tau_c, entropy_tau_c), xytext=(tau_c+5, entropy_tau_c+0.1),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10, color='red')
        
        plt.tight_layout()
        plt.show()
        
        # 输出统计信息
        print(f"\n=== 无故障熵曲线统计信息 ===")
        print(f"时间范围: 0-{t_end}秒")
        print(f"熵最小值: {np.min(entropy_values):.6f} (在t={time_points[np.argmin(entropy_values)]:.2f}s)")
        print(f"熵最大值: {np.max(entropy_values):.6f} (在t={time_points[np.argmax(entropy_values)]:.2f}s)")
        print(f"熵最终值: {entropy_values[-1]:.6f}")
        print(f"临界时间τ_c: {tau_c:.3f}s, 对应熵值: {entropy_tau_c:.6f}")
        
        return time_points, entropy_values

# 测试代码
if __name__ == "__main__":
    # 示例用法
    from power_grid_model import PowerGridModel  
    
    # 创建电力系统模型
    grid = PowerGridModel(case39_mat_path="case39.mat")
    
    # 创建模态分析器
    analyzer = ModalAnalyzer(grid)
    
    # 运行故障仿真
    fault_node = 15
    fault_config = {
        "node": fault_node,
        "disturbance": 0.1,
        "t_start": 5.0,
        "t_end": 30.0
    }
    
    t_span = [0, 100]
    sol = grid.simulate(t_span, fault_config=fault_config)
    
    # 计算t=0时的熵St值
    print("=== t=0时刻的熵计算 ===")
    entropy_t0 = analyzer.compute_instantaneous_entropy(0)
    print(f"t=0时刻的熵 S(0) = {entropy_t0:.6f}")
    
    # 输出初始状态的模态权重分布
    modal_weights_t0 = analyzer.compute_modal_weights(0)
    print(f"模态权重数量: {len(modal_weights_t0)}")
    print(f"前10个模态权重: {modal_weights_t0[:10]}")
    print(f"权重总和: {np.sum(modal_weights_t0):.6f}")
    
    # 分析特征值扰动
    print("\n=== 特征值扰动分析 ===")
    perturbation_analysis = analyzer.analyze_eigenvalue_perturbation(fault_node, -0.1)
    print("特征值扰动分析:")
    for i in range(5):
        print(f"Mode {i+1}: {perturbation_analysis['original_eigenvalues'][i]:.3f} -> {perturbation_analysis['predicted_eigenvalues'][i]:.3f}")
    
    # 计算功能多样性 - 修正调用方式
    Md_series, entropy_series = analyzer.compute_functional_diversity(sol.t)
    
    # 输出熵随时间的变化（前几个时间点）
    print(f"\n=== 熵随时间变化（前5个时间点）===")
    for i in range(min(5, len(sol.t))):
        print(f"t={sol.t[i]:.3f}s, S(t)={entropy_series[i]:.6f}")
    
    # 计算分区函数和有效模式数
    tau_l = grid.get_spectral_properties()['tau_l']
    tau_c = grid.get_spectral_properties()['tau_c']
    Z_t = analyzer.compute_partition_function(tau_c)
    N_eff = analyzer.compute_effective_modes(tau_c)
    
    print(f"\n=== 系统特性参数 ===")
    print(f"局部时间尺度 τ_l = {tau_l:.3f} s")
    print(f"临界时间尺度 τ_c = {tau_c:.3f} s")
    print(f"分区函数 Z_t = {Z_t:.3f}")
    print(f"有效模式数 N_eff = {N_eff:.2f}")
    print(f"功能多样性变化范围: [{np.min(Md_series):.3f}, {np.max(Md_series):.3f}]")
    
    # 额外：计算并输出基准熵
    baseline_entropy = analyzer.compute_entropy_baseline(time_point=0.0)
    print(f"\n=== 基准熵计算 ===")
    print(f"系统基准熵 S_baseline = {baseline_entropy:.6f}")
    print(f"t=0时刻熵与基准熵的差值: {entropy_t0 - baseline_entropy:.6f}")
    
    # 新增：绘制0-100秒无故障熵St的变化曲线
    print(f"\n=== 绘制无故障熵曲线 ===")
    time_points, entropy_values = analyzer.plot_entropy_curve_no_fault(t_end=100, num_points=1000)
