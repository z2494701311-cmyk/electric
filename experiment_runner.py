# 导入了实现论文理论的核心组件：
# ModalAnalyzer：对应论文中的谱分析和熵计算工
# AdaptiveController：对应论文中的多尺度自适应控制器
# PowerGridModel：对应论文中的电力系统动态模型

import numpy as np
from modal_analysis import ModalAnalyzer
from adaptive_controller import AdaptiveController
from power_grid_model import PowerGridModel
import json
import matplotlib.pyplot as plt
import matplotlib
np.random.seed(42)
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

#技术性工具类，用于将numpy数组转换为JSON可序列化格式
class NumpyEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理numpy数据类型"""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

#初始化三个核心组件：
# 物理系统（电力网络）
# 分析工具（模态分析器）
# 控制策略（自适应控制器）
class ExperimentRunner:
    """实验运行和管理类"""
    
    def __init__(self, power_grid_model):
        self.grid = power_grid_model
        self.modal_analyzer = ModalAnalyzer(power_grid_model)
        self.adaptive_controller = AdaptiveController(power_grid_model)
        
        # 实验配置：'none'和'adaptive'
        self.experiment_config = {
            'simulation_duration': 100.0,  # 修改为200秒仿真时长
            'time_step': 0.1,
            'fault_scenarios': [],
            'control_strategies': ['none', 'static', 'adaptive']
        }
        
        # 结果存储
        self.results = {}
    
    def kuramoto_dynamics_wrapper(self, t, theta, fault_config=None):
        """包装器函数，适配不同的参数格式"""
        if fault_config and 'start_time' in fault_config:
            # 转换故障配置格式以匹配power_grid_model的期望
            converted_fault_config = {
                "node": fault_config["node"],
                "disturbance": fault_config.get("f_prime", 0),
                "t_start": fault_config["start_time"],
                "t_end": fault_config["start_time"] + fault_config["duration"]
            }
            return self.grid.kuramoto_dynamics(t, theta, converted_fault_config)
        else:
            return self.grid.kuramoto_dynamics(t, theta, fault_config)

# 实现论文定理1中的单节点故障场景
# f_prime = 0.6 对应论文中的故障导数f′
# 选择枢纽节点验证谱定位理论        
    def setup_fault_scenarios(self):
        """设置故障场景"""
        scenarios = [
            {
                'name': 'hub_enhancement',
                'node': 15,  # 节点16（枢纽节点，索引从0开始）
                'type': 'enhancement',
                'f_prime': 1.6,      # 故障强度
                'start_time': 20.0,   # 修改为20秒开始
                'duration': 200.0    # 修改为持续180秒，直到200秒结束
            }
        ]
    
        self.experiment_config['fault_scenarios'] = scenarios
        return scenarios

# 运行单个实验    
    def run_single_experiment(self, scenario, control_strategy='none'):
        """运行单个实验："""
        print(f"Running experiment: {scenario['name']} with {control_strategy} control")
        # 仿真时间设置
        t_span = [0, self.experiment_config['simulation_duration']]
        t_eval = np.arange(0, t_span[1], self.experiment_config['time_step'])
        # 初始状态
        initial_state = self.grid.theta0.copy()
        # 存储结果
        results = {
            'time': t_eval,
            'states': [],
            'control_signals': [],
            'entropy_series': [],  # 存储每个时间步的熵值
            'performance_metrics': {},
            'J': None              # 新增：存储能量成本J
        }
        
        # 运行仿真（分段处理以处理时变故障和控制）
        current_state = initial_state
        states = []
        control_signals = []
        entropy_values = []  # 存储熵值
        
        for i, t in enumerate(t_eval):
            # 检查是否在故障时间内
            fault_config = None
            fault_strength = 0
            if scenario['start_time'] <= t <= scenario['start_time'] + scenario['duration']:
                fault_config = {
                    'node': scenario['node'],
                    'type': scenario['type'],
                    'f_prime': scenario['f_prime'],
                    'start_time': scenario['start_time'],
                    'duration': scenario['duration']
                }
                fault_strength = scenario['f_prime']

#实现论文公式(6)的最优控制律：l*ᵢ(t) = w(t)gᵢl̄(t)            
            # 计算控制信号
            control_gain = np.zeros(self.grid.N)
            if control_strategy == 'adaptive':
                control_gain = self.adaptive_controller.compute_control(t, current_state, fault_config)
            elif control_strategy == 'static':
                control_gain = self.adaptive_controller.compute_static_control(t, current_state, fault_config)

            # 实时更新系统矩阵H
            self.grid.update_system_matrix_H(
                fault_node=scenario['node'] if fault_config else None,
                fault_strength=fault_strength,
                control_gains=control_gain
            )
            
            # 更新模态分析器的谱特性
            self.modal_analyzer.spectral = self.grid.get_spectral_properties()
            
            # 计算当前时间步的熵值 - 修改：只传递时间点参数
            current_entropy = self.modal_analyzer.compute_instantaneous_entropy(t)
            entropy_values.append(current_entropy)
            
            # 计算动态（包含控制）- 使用包装器函数
            dynamics = self.kuramoto_dynamics_wrapper(t, current_state, fault_config)

            if control_strategy != 'none':
                # 有控制时施加控制信号
                dynamics = self.adaptive_controller.apply_control(dynamics, control_gain, current_state)

            # 欧拉积分（简化）
            dt = self.experiment_config['time_step'] if i > 0 else 0.02
            next_state = current_state + dynamics * dt
        
            states.append(next_state)
            control_signals.append(control_gain)
            current_state = next_state

        results['states'] = np.array(states).T
        results['control_signals'] = np.array(control_signals).T
        results['entropy_series'] = np.array(entropy_values)  # 存储熵序列

        # 计算性能指标
        results['performance_metrics'] = self.compute_performance_metrics(
            results['states'], results['time'], scenario, results['entropy_series']
        )

        # ===== 根据论文(6)式计算本策略的J并保存 =====
        Md_series = results['performance_metrics']['functional_diversity']
        J_val, _ = self.compute_energy_cost(results['time'], Md_series, results['control_signals'])
        results['J'] = float(J_val)

        return results

    def run_no_fault_experiment(self):
        """运行无故障情况下的实验，作为基准线"""
        print("Running no-fault baseline experiment")
        # 仿真时间设置
        t_span = [0, self.experiment_config['simulation_duration']]
        t_eval = np.arange(0, t_span[1], self.experiment_config['time_step'])
        # 初始状态
        initial_state = self.grid.theta0.copy()
        # 存储结果
        results = {
            'time': t_eval,
            'states': [],
            'control_signals': [],
            'entropy_series': [],
            'performance_metrics': {}
        }
        
        # 运行仿真
        current_state = initial_state
        states = []
        control_signals = []
        entropy_values = []
        
        for i, t in enumerate(t_eval):
            # 无故障情况，故障配置为None
            fault_config = None
            fault_strength = 0
            
            # 无控制
            control_gain = np.zeros(self.grid.N)
            
            # 实时更新系统矩阵H（无故障）
            self.grid.update_system_matrix_H(
                fault_node=None,
                fault_strength=fault_strength,
                control_gains=control_gain
            )
            
            # 更新模态分析器的谱特性
            self.modal_analyzer.spectral = self.grid.get_spectral_properties()
            
            # 计算当前时间步的熵值
            current_entropy = self.modal_analyzer.compute_instantaneous_entropy(t)
            entropy_values.append(current_entropy)
            
            # 计算动态（无故障，无控制）
            dynamics = self.kuramoto_dynamics_wrapper(t, current_state, fault_config)

            # 欧拉积分（简化）
            dt = self.experiment_config['time_step'] if i > 0 else 0.02
            next_state = current_state + dynamics * dt

            states.append(next_state)
            control_signals.append(control_gain)
            current_state = next_state

        results['states'] = np.array(states).T
        results['control_signals'] = np.array(control_signals).T
        results['entropy_series'] = np.array(entropy_values)

        # 计算性能指标
        results['performance_metrics'] = self.compute_performance_metrics(
            results['states'], results['time'], None, results['entropy_series']
        )

        return results

    def compute_performance_metrics(self, states, time_points, scenario, entropy_series=None):
        """计算性能指标：逻辑不变"""
        # 如果提供了熵序列，直接使用；否则重新计算
        if entropy_series is None:
            Md_series, entropy_series = self.modal_analyzer.compute_functional_diversity(time_points)
        else:
            if not isinstance(entropy_series, np.ndarray):
                entropy_series = np.array(entropy_series)
            # 使用实时计算的熵序列计算功能多样性
# 使用实时计算的熵序列计算功能多样性（逐时刻同一时刻的无故障基线）
            baseline_entropy_series = np.array(
                [self.modal_analyzer.compute_entropy_baseline(time_point=t) for t in time_points]
            )
            Md_series = entropy_series - baseline_entropy_series

        # 计算系统稳定性指标
        state_norms = np.linalg.norm(states, axis=0)

        # 计算功能多样性Neff = 2^S_t
        Neff_series = np.power(2, entropy_series)

        metrics = {
            'functional_diversity': Md_series,
            'entropy': entropy_series,
            'Neff': Neff_series,
            'state_norm': state_norms,
            'recovery_time': self.find_recovery_time(state_norms, time_points),
            'max_deviation': np.max(state_norms),
            'final_deviation': state_norms[-1]
        }

        return metrics
    
    def find_recovery_time(self, state_norms, time_points, threshold=0.1):
        """找到系统恢复到阈值内的时间：逻辑不变"""
        for i, norm in enumerate(state_norms):
            if norm < threshold and i > len(state_norms) // 2:
                return time_points[i]
        return time_points[-1]  # 未恢复
    
    def compute_entropy_change_rate(self, entropy_series, time_points):
        """计算熵St的变化率"""
        dt = time_points[1] - time_points[0]
        change_rate = np.zeros_like(entropy_series)
        for i in range(1, len(entropy_series)-1):
            change_rate[i] = (entropy_series[i+1] - entropy_series[i-1]) / (2 * dt)
        change_rate[0] = (entropy_series[1] - entropy_series[0]) / dt
        change_rate[-1] = (entropy_series[-1] - entropy_series[-2]) / dt
        return change_rate
    
    def analyze_entropy_dynamics(self):
        """分析无故障无控制情况下熵St的动态特性"""
        if 'no_fault' not in self.results:
            print("没有无故障实验数据")
            return
        
        no_fault_result = self.results['no_fault']['none']
        time = no_fault_result['time']
        entropy = no_fault_result['performance_metrics']['entropy']
        
        change_rate = self.compute_entropy_change_rate(entropy, time)
        min_change_rate = np.min(change_rate)
        min_change_rate_time = time[np.argmin(change_rate)]
        max_change_rate = np.max(change_rate)
        max_change_rate_time = time[np.argmax(change_rate)]
        avg_change_rate = np.mean(np.abs(change_rate))
        
        print("\n" + "="*60)
        print("无故障无控制情况下熵St的动态特性分析")
        print("="*60)
        print(f"最小变化率（最陡下降）: {min_change_rate:.6f} bits/s")
        print(f"最小变化率发生时刻: {min_change_rate_time:.2f} s")
        print(f"最大变化率（最陡上升）: {max_change_rate:.6f} bits/s") 
        print(f"最大变化率发生时刻: {max_change_rate_time:.2f} s")
        print(f"平均变化率绝对值: {avg_change_rate:.6f} bits/s")
        print(f"熵初始值: {entropy[0]:.6f} bits")
        print(f"熵最终值: {entropy[-1]:.6f} bits")
        print(f"熵总变化: {entropy[-1] - entropy[0]:.6f} bits")
        print("="*60)
        
        return {
            'min_change_rate': min_change_rate,
            'min_change_rate_time': min_change_rate_time,
            'max_change_rate': max_change_rate,
            'max_change_rate_time': max_change_rate_time,
            'avg_change_rate': avg_change_rate,
            'initial_entropy': entropy[0],
            'final_entropy': entropy[-1],
            'total_change': entropy[-1] - entropy[0]
        }
    
    def run_comparative_experiments(self):
        """运行对比实验：自动排除静态控制（配置已移除）"""
        scenarios = self.setup_fault_scenarios()
        
        # 运行无故障基准实验
        self.results['no_fault'] = {'none': self.run_no_fault_experiment()}
        
        for scenario in scenarios:
            self.results[scenario['name']] = {}
            for control_strategy in self.experiment_config['control_strategies']:
                result = self.run_single_experiment(scenario, control_strategy)
                self.results[scenario['name']][control_strategy] = result
                
        return self.results
    
    def save_results(self, filename=None):
        """保存实验结果：逻辑不变"""
        if filename is None:
            filename = "power_grid_experiment_results.json"
        
        save_data = {
            'config': self.experiment_config,
            'results_summary': {}
        }
        
        for scenario, strategies in self.results.items():
            save_data['results_summary'][scenario] = {}
            for strategy, result in strategies.items():
                save_data['results_summary'][scenario][strategy] = {
                    'performance_metrics': result['performance_metrics'],
                    'J': result.get('J', None)
                }
        
        with open(filename, 'w') as f:
            json.dump(save_data, f, indent=2, cls=NumpyEncoder)
            
        print(f"Results saved to {filename}")
    
    def output_initial_entropy_values(self):
        """输出t=0时刻的熵St值"""
        print("\n" + "="*60)
        print("t=0时刻的熵St值")
        print("="*60)
        
        if 'no_fault' in self.results and 'none' in self.results['no_fault']:
            no_fault_result = self.results['no_fault']['none']
            initial_entropy = no_fault_result['performance_metrics']['entropy'][0]
            print(f"无故障无控制: S_t(t=0) = {initial_entropy:.6f} bits")
        
        scenario_name = 'hub_enhancement'
        if scenario_name in self.results:
            scenario_results = self.results[scenario_name]
            if 'none' in scenario_results:
                result = scenario_results['none']
                initial_entropy = result['performance_metrics']['entropy'][0]
                print(f"有故障无控制: S_t(t=0) = {initial_entropy:.6f} bits")
            if 'adaptive' in scenario_results:
                result = scenario_results['adaptive']
                initial_entropy = result['performance_metrics']['entropy'][0]
                print(f"有故障有控制: S_t(t=0) = {initial_entropy:.6f} bits")
        
        print("="*60)
    
    def plot_entropy_comparison(self):
        """绘制熵St变化曲线的对比图：包含三条曲线"""
        if not self.results:
            print("没有实验结果可绘制")
            return
        
        scenario_name = 'hub_enhancement'
        if scenario_name not in self.results:
            print(f"没有找到场景 {scenario_name} 的结果")
            return
            
        scenario_results = self.results[scenario_name]
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        f_prime = fault_scenario['f_prime']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        
        plt.figure(figsize=(12, 8))
        colors = {'no_fault': 'blue', 'none': 'red', 'adaptive': 'green'}
        linestyles = {'no_fault': '--', 'none': '-', 'adaptive': '-.'}
        labels = {
            'no_fault': '无故障无控制', 
            'none': '有故障无控制', 
            'adaptive': '有故障有控制'
        }
        
        if 'no_fault' in self.results:
            no_fault_result = self.results['no_fault']['none']
            time = no_fault_result['time']
            entropy = no_fault_result['performance_metrics']['entropy']
            plt.plot(time, entropy, color=colors['no_fault'], linestyle=linestyles['no_fault'],
                     linewidth=2, label=labels['no_fault'])
        
        if 'none' in scenario_results:
            result = scenario_results['none']
            time = result['time']
            entropy = result['performance_metrics']['entropy']
            plt.plot(time, entropy, color=colors['none'], linestyle=linestyles['none'],
                     linewidth=2, label=labels['none'])
        
        if 'adaptive' in scenario_results:
            result = scenario_results['adaptive']
            time = result['time']
            entropy = result['performance_metrics']['entropy']
            plt.plot(time, entropy, color=colors['adaptive'], linestyle=linestyles['adaptive'],
                     linewidth=2, label=labels['adaptive'])
        
        fault_start = fault_scenario['start_time']
        plt.axvspan(fault_start, fault_end, alpha=0.2, color='gray', 
                   label=f'故障时间段 ({fault_start:.1f}-{fault_end:.1f}s)')
        plt.axvline(x=fault_start, color='red', linestyle=':', alpha=0.7, linewidth=1)
        plt.axvline(x=fault_end, color='red', linestyle=':', alpha=0.7, linewidth=1)
        
        spectral = self.grid.get_spectral_properties()
        tau_l = spectral['tau_l']
        tau_c = spectral['tau_c']
        t_star = spectral['t_star']
        
        if tau_l < self.experiment_config['simulation_duration']:
            plt.axvline(x=tau_l, color='orange', linestyle=':', alpha=0.7, 
                       label=f'局部尺度 τ_l = {tau_l:.2f}s')
        if tau_c < self.experiment_config['simulation_duration']:
            plt.axvline(x=tau_c, color='purple', linestyle=':', alpha=0.7, 
                       label=f'临界尺度 τ_c = {tau_c:.2f}s')
        if t_star < self.experiment_config['simulation_duration']:
            plt.axvline(x=t_star, color='brown', linestyle=':', alpha=0.7, 
                       label=f'全局尺度 t* = {t_star:.2f}s')
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('香农熵 S_t (bits)', fontsize=15)
        plt.title(f'电力系统熵S_t随时间变化曲线\n(节点{fault_scenario["node"]+1}增强型故障，f\'={f_prime})', 
                 fontsize=15, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xlim(0, min(200, self.experiment_config['simulation_duration']))
        plt.tight_layout()
        filename = "entropy_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"熵对比图已保存为: {filename}")
        plt.show()
    
    def plot_entropy_difference_fault_period(self):
        """绘制故障期间熵差Md变化曲线的对比图（仅显示故障时间段）"""
        if not self.results:
            print("没有实验结果可绘制")
            return
        
        scenario_name = 'hub_enhancement'
        if scenario_name not in self.results:
            print(f"没有找到场景 {scenario_name} 的结果")
            return
            
        scenario_results = self.results[scenario_name]
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        f_prime = fault_scenario['f_prime']
        fault_start = fault_scenario['start_time']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        
        plt.figure(figsize=(12, 8))
        colors = {'none': 'red', 'adaptive': 'green'}
        linestyles = {'none': '-', 'adaptive': '-.'}
        labels = {'none': '有故障无控制', 'adaptive': '有故障有控制'}
        
        baseline_entropy_series = self.results['no_fault']['none']['performance_metrics']['entropy']
        baseline_time = self.results['no_fault']['none']['time']
        
        for strategy in ['none', 'adaptive']:
            if strategy in scenario_results:
                result = scenario_results[strategy]
                time = result['time']
                entropy = result['performance_metrics']['entropy']
                if len(time) == len(baseline_time):
                    Md = entropy - baseline_entropy_series
                else:
                    from scipy import interpolate
                    baseline_interp = interpolate.interp1d(baseline_time, baseline_entropy_series, 
                                                         fill_value="extrapolate")
                    baseline_aligned = baseline_interp(time)
                    Md = entropy - baseline_aligned
                
                fault_period_mask = (time >= fault_start) & (time <= fault_end)
                fault_time = time[fault_period_mask]
                fault_Md = Md[fault_period_mask]
                
                plt.plot(fault_time, fault_Md, 
                        color=colors[strategy], 
                        linestyle=linestyles[strategy],
                        linewidth=2,
                        label=labels[strategy])
        
        plt.axvspan(fault_start, fault_end, alpha=0.2, color='gray', 
                   label=f'故障时间段 ({fault_start:.1f}-{fault_end:.1f}s)')
        plt.axvline(x=fault_start, color='red', linestyle=':', alpha=0.7, linewidth=1)
        plt.axvline(x=fault_end, color='red', linestyle=':', alpha=0.7, linewidth=1)
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('熵差 Md (bits)', fontsize=15)
        plt.title(f'故障期间熵差Md变化曲线\n(节点{fault_scenario["node"]+1}增强型故障，f\'={f_prime})', 
                 fontsize=15, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xlim(fault_start - 1, fault_end + 1)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
        plt.text(0.02, 0.98, r'$M_d(t) = S_t^{\text{当前}} - S_t^{\text{基准}}$', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=15)
        plt.tight_layout()
        filename = "entropy_difference_fault_period.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"故障期间熵差对比图已保存为: {filename}")
        plt.show()
    
    def plot_functional_diversity_comparison(self):
        """
        绘制功能多样性Neff变化曲线的对比图
        根据公式：N_eff = 2^S_t
        """
        if not self.results:
            print("没有实验结果可绘制")
            return
        
        scenario_name = 'hub_enhancement'
        if scenario_name not in self.results:
            print(f"没有找到场景 {scenario_name} 的结果")
            return
            
        scenario_results = self.results[scenario_name]
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        f_prime = fault_scenario['f_prime']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        
        plt.figure(figsize=(12, 8))
        colors = {'no_fault': 'blue', 'none': 'red', 'adaptive': 'green'}
        linestyles = {'no_fault': '--', 'none': '-', 'adaptive': '-.'}
        labels = {
            'no_fault': '无故障无控制', 
            'none': '有故障无控制', 
            'adaptive': '有故障有控制'
        }
        
        if 'no_fault' in self.results:
            no_fault_result = self.results['no_fault']['none']
            time = no_fault_result['time']
            Neff = no_fault_result['performance_metrics']['Neff']
            plt.plot(time, Neff, color=colors['no_fault'], linestyle=linestyles['no_fault'],
                     linewidth=2, label=labels['no_fault'])
        
        if 'none' in scenario_results:
            result = scenario_results['none']
            time = result['time']
            Neff = result['performance_metrics']['Neff']
            plt.plot(time, Neff, color=colors['none'], linestyle=linestyles['none'],
                     linewidth=2, label=labels['none'])
        
        if 'adaptive' in scenario_results:
            result = scenario_results['adaptive']
            time = result['time']
            Neff = result['performance_metrics']['Neff']
            plt.plot(time, Neff, color=colors['adaptive'], linestyle=linestyles['adaptive'],
                     linewidth=2, label=labels['adaptive'])
        
        fault_start = fault_scenario['start_time']
        plt.axvspan(fault_start, fault_end, alpha=0.2, color='gray', 
                   label=f'故障时间段 ({fault_start:.1f}-{fault_end:.1f}s)')
        plt.axvline(x=fault_start, color='red', linestyle=':', alpha=0.7, linewidth=1)
        plt.axvline(x=fault_end, color='red', linestyle=':', alpha=0.7, linewidth=1)
        
        spectral = self.grid.get_spectral_properties()
        tau_l = spectral['tau_l']
        tau_c = spectral['tau_c']
        t_star = spectral['t_star']
        
        if tau_l < self.experiment_config['simulation_duration']:
            plt.axvline(x=tau_l, color='orange', linestyle=':', alpha=0.7, 
                       label=f'局部尺度 τ_l = {tau_l:.2f}s')
        if tau_c < self.experiment_config['simulation_duration']:
            plt.axvline(x=tau_c, color='purple', linestyle=':', alpha=0.7, 
                       label=f'临界尺度 τ_c = {tau_c:.2f}s')
        if t_star < self.experiment_config['simulation_duration']:
            plt.axvline(x=t_star, color='brown', linestyle=':', alpha=0.7, 
                       label=f'全局尺度 t* = {t_star:.2f}s')
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('功能多样性 N_eff', fontsize=15)
        plt.title(f'电力系统功能多样性N_eff随时间变化曲线\n(节点{fault_scenario["node"]+1}增强型故障，f\'={f_prime})', 
                 fontsize=15, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xlim(0, min(200, self.experiment_config['simulation_duration']))
        plt.text(0.02, 0.98, r'$N_{eff}=2^{S_t}$ (Functional diversity)', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=15)
        plt.tight_layout()
        filename = "functional_diversity_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"功能多样性对比图已保存为: {filename}")
        plt.show()
    
    def plot_control_signals(self):
        """（已修改）仅绘制节点16的控制输入U随时间变化曲线"""
        if not self.results:
            print("没有实验结果可绘制")
            return
        
        scenario_name = 'hub_enhancement'
        if scenario_name not in self.results:
            print(f"没有找到场景 {scenario_name} 的结果")
            return
            
        scenario_results = self.results[scenario_name]
        
        if 'adaptive' not in scenario_results:
            print("没有自适应控制结果可绘制")
            return
        
        result = scenario_results['adaptive']
        time = result['time']
        control_signals = result['control_signals']
        
        plt.figure(figsize=(12, 6))
        
        fault_node_index = 15  # 节点16（0-based 索引）
        # 仅绘制节点16
        plt.plot(time, control_signals[fault_node_index], 
                 linewidth=2.5, label=f'节点 {fault_node_index+1}（故障节点）')
        
        # 标注故障时间段
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        fault_start = fault_scenario['start_time']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        plt.axvspan(fault_start, fault_end, alpha=0.2, color='gray', 
                    label=f'故障时间段 ({fault_start:.1f}-{fault_end:.1f}s)')
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('控制输入 U (节点16)', fontsize=15)
        plt.title('自适应控制输入U随时间变化（仅节点16）', fontsize=15, fontweight='bold')
        plt.legend(loc='best', fontsize=13)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = "control_signal_node16.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"节点16控制输入U曲线已保存为: {filename}")
        plt.show()

    def plot_state_variables_no_fault(self):
        """绘制无故障无控制情况下状态变量x的变化曲线，故障节点16加粗显示"""
        if not self.results:
            print("没有实验结果可绘制")
            return
        
        if 'no_fault' not in self.results or 'none' not in self.results['no_fault']:
            print("没有无故障无控制实验数据")
            return
            
        result = self.results['no_fault']['none']
        time = result['time']
        states = result['states']
        
        fault_node_index = 15
        
        plt.figure(figsize=(14, 10))
        for i in range(self.grid.N):
            if i == fault_node_index:
                plt.plot(time, states[i], linewidth=3.0,
                        label=f'节点 {i+1} (故障节点)', alpha=0.9)
            else:
                plt.plot(time, states[i], linewidth=1.0,
                        label=f'节点 {i+1}', alpha=0.6)
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('状态变量 x (相位θ)', fontsize=15)
        plt.title('无故障无控制情况下状态变量x随时间变化曲线\n(节点16用红色加粗线突出显示)', 
                 fontsize=15, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=15)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, min(200, self.experiment_config['simulation_duration']))
        plt.text(0.02, 0.98, f'红色加粗线: 节点 {fault_node_index+1} (故障节点)\n蓝色细线: 其他节点', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                fontsize=15)
        plt.tight_layout()
        filename = "state_variables_no_fault.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"无故障状态变量x图已保存为: {filename}")
        plt.show()

    def compute_node_vulnerability(self, node_index, scenario_name='hub_enhancement', control_strategy='none'):
        """
        计算指定节点的脆弱性V(i,t)
        根据公式：V(i,t) = (∂S_t/∂f_i) * (∂S_t/∂t)
        
        参数:
            node_index: 节点索引（0-based）
            scenario_name: 故障场景名称
            control_strategy: 控制策略
        """
        if scenario_name not in self.results or control_strategy not in self.results[scenario_name]:
            print(f"没有找到{scenario_name}场景下{control_strategy}策略的结果")
            return None
            
        result = self.results[scenario_name][control_strategy]
        time = result['time']
        entropy_series = result['performance_metrics']['entropy']
        
        # ∂S_t/∂t
        dS_dt = self.compute_entropy_change_rate(entropy_series, time)
        
        # ∂S_t/∂f_i 以“有/无故障熵差 / f'”近似
        if 'no_fault' in self.results and 'none' in self.results['no_fault']:
            no_fault_entropy = self.results['no_fault']['none']['performance_metrics']['entropy']
            if len(entropy_series) == len(no_fault_entropy):
                dS_df = (entropy_series - no_fault_entropy) / self.experiment_config['fault_scenarios'][0]['f_prime']
            else:
                from scipy import interpolate
                interp_func = interpolate.interp1d(time, entropy_series, fill_value="extrapolate")
                aligned_entropy = interp_func(time)
                dS_df = (aligned_entropy - no_fault_entropy) / self.experiment_config['fault_scenarios'][0]['f_prime']
        else:
            print("缺少无故障基准数据，无法计算∂S_t/∂f_i")
            return None
        
        vulnerability = dS_df * dS_dt
        return time, vulnerability, dS_df, dS_dt

    # ====== 仅此处修改为：一幅图、三条线、只画节点16 ======
    def plot_node16_vulnerability(self):
        """
        绘制“单幅图、三条线”的节点16脆弱性V(16,t)对比：
        1) 无故障无控制（基线）
        2) 有故障无控制
        3) 有故障有控制
        所有用到的数据与全文保持一致。
        """
        print("正在计算节点16的脆弱性（三线合并绘制）...")
        node_index = 15  # 节点16
        
        # 1) 无故障无控制
        if 'no_fault' not in self.results or 'none' not in self.results['no_fault']:
            print("缺少无故障无控制实验数据，无法绘制")
            return
        no_fault_time = self.results['no_fault']['none']['time']
        no_fault_entropy = self.results['no_fault']['none']['performance_metrics']['entropy']
        dS_dt_nofault = self.compute_entropy_change_rate(no_fault_entropy, no_fault_time)
        V_nofault = np.zeros_like(dS_dt_nofault)  # 无故障对故障强度敏感度≈0
        
        # 2) 有故障无控制
        ret_none = self.compute_node_vulnerability(node_index=node_index,
                                                   scenario_name='hub_enhancement',
                                                   control_strategy='none')
        if ret_none is None:
            print("无法计算有故障无控制的脆弱性")
            return
        time_none, V_none, dS_df_none, dS_dt_none = ret_none
        
        # 3) 有故障有控制
        ret_adp = self.compute_node_vulnerability(node_index=node_index,
                                                  scenario_name='hub_enhancement',
                                                  control_strategy='adaptive')
        if ret_adp is None:
            print("无法计算有故障有控制的脆弱性")
            return
        time_adp, V_adp, dS_df_adp, dS_dt_adp = ret_adp
        
        # 作图（单图三线）
        plt.figure(figsize=(14, 8))
        plt.plot(no_fault_time, V_nofault, linewidth=2.5, linestyle='--', label='无故障无控制')
        plt.plot(time_none, V_none, linewidth=2.5, linestyle='-', label='有故障无控制')
        plt.plot(time_adp, V_adp, linewidth=2.5, linestyle='-.', label='有故障有控制')
        
        # 故障时间区间标记
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        fault_start = fault_scenario['start_time']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        f_prime = fault_scenario['f_prime']
        plt.axvspan(fault_start, fault_end, alpha=0.2, color='gray', label='故障时间段')
        plt.axvline(x=fault_start, color='red', linestyle=':', alpha=0.7, linewidth=1)
        plt.axvline(x=fault_end, color='red', linestyle=':', alpha=0.7, linewidth=1)
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('脆弱性 V(16,t)', fontsize=15)
        plt.title(f'节点16脆弱性V(16,t)对比（单图三线）\n(f\'={f_prime})', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=13)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
        plt.tight_layout()
        
        filename = "node16_vulnerability_combined.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"节点16脆弱性对比图（单图三线）已保存为: {filename}")
        plt.show()
        
        # 对“有故障无控制”做详细数值分析
        self.analyze_node16_vulnerability(time_none, V_none, fault_start, fault_end)

    def analyze_node16_vulnerability(self, time, vulnerability, fault_start, fault_end):
        """分析节点16的脆弱性特征"""
        print("\n" + "="*60)
        print("节点16脆弱性分析结果")
        print("="*60)
        
        fault_mask = (time >= fault_start) & (time <= fault_end)
        fault_vulnerability = vulnerability[fault_mask]
        fault_time = time[fault_mask]
        
        if len(fault_vulnerability) > 0:
            max_vulnerability = np.max(fault_vulnerability)
            min_vulnerability = np.min(fault_vulnerability)
            avg_vulnerability = np.mean(fault_vulnerability)
            max_vul_time = fault_time[np.argmax(fault_vulnerability)]
            min_vul_time = fault_time[np.argmin(fault_vulnerability)]
            
            print(f"故障期间最大脆弱性: {max_vulnerability:.6f}")
            print(f"最大脆弱性发生时刻: {max_vul_time:.2f} s")
            print(f"故障期间最小脆弱性: {min_vulnerability:.6f}")
            print(f"最小脆弱性发生时刻: {min_vul_time:.2f} s")
            print(f"故障期间平均脆弱性: {avg_vulnerability:.6f}")
            
            positive_vul_ratio = np.sum(fault_vulnerability > 0) / len(fault_vulnerability)
            print(f"脆弱性为正的时间比例: {positive_vul_ratio:.2%}")
            
            peak_threshold = 0.8 * max_vulnerability
            peak_mask = fault_vulnerability > peak_threshold
            if np.any(peak_mask):
                peak_start = fault_time[peak_mask][0]
                peak_end = fault_time[peak_mask][-1]
                print(f"脆弱性峰值区间: {peak_start:.2f} - {peak_end:.2f} s")
        else:
            print("故障期间无脆弱性数据")
        
        print("="*60)

    # ========= 新增：计算抑制比 k（在 0~t* 上积分，缺值用 0 补齐） =========
    def compute_kappa_suppression(self, scenario_name='hub_enhancement'):
        """
        计算抑制比 k：
            k = ( ∫_0^{t*} |M_d^adaptive(t)| dt ) / ( ∫_0^{t*} |M_d^baseline(t)| dt )
        要求：若 0~t* 内缺少 Md 的值，用 0 代替。
        """
        if scenario_name not in self.results:
            print(f"没有找到场景 {scenario_name} 的结果，无法计算 k")
            return None

        # 必须同时具备“有故障无控制”和“有故障有控制”
        if 'none' not in self.results[scenario_name] or 'adaptive' not in self.results[scenario_name]:
            print("缺少有故障无控制或有故障自适应控制结果，无法计算 k")
            return None

        res_none = self.results[scenario_name]['none']
        res_adp  = self.results[scenario_name]['adaptive']

        t_none = res_none['time']
        t_adp  = res_adp['time']
        Md_none = res_none['performance_metrics']['functional_diversity']
        Md_adp  = res_adp['performance_metrics']['functional_diversity']

        # 取全局尺度 t*
        t_star = float(self.grid.get_spectral_properties()['t_star'])

        # 在 [0, t*] 上构造统一时间网格；缺值按 0
        dt = float(self.experiment_config['time_step'])
        if dt <= 0:
            dt = 0.02
        t_common = np.arange(0.0, max(t_star, 0.0) + 1e-12, dt)

        # 将 Md 插值到统一网格，区间外用 0（满足“缺少 Md 的值用 0 代替”）
        Md_none_on_common = np.interp(t_common, t_none, Md_none, left=0.0, right=0.0)
        Md_adp_on_common  = np.interp(t_common, t_adp,  Md_adp,  left=0.0, right=0.0)

        # 只在 [0, t*] 上积分
        mask = (t_common >= 0.0) & (t_common <= t_star + 1e-12)
        t_int = t_common[mask]
        J_baseline = np.trapezoid(np.abs(Md_none_on_common[mask]), t_int)
        J_adaptive = np.trapezoid(np.abs(Md_adp_on_common[mask]),  t_int)

        kappa = (J_adaptive / J_baseline) if J_baseline > 0 else np.nan

        stats = {
            'kappa': kappa,
            'J_baseline': J_baseline,
            'J_adaptive': J_adaptive,
            't_star': t_star
        }
        # 存储，便于后续需要
        self.results['kappa_suppression'] = stats
        return stats

    def print_kappa_suppression(self):
        stats = self.compute_kappa_suppression()
        if stats is None:
            return
        print("\n" + "="*60)
        print("基于 0~t* 的 |Md| 时间积分抑制比 k 计算结果（缺值按 0 处理）")
        print("="*60)
        print(f"t* = {stats['t_star']:.6f} s")
        print(f"∫_0^{{t*}} |M_d^baseline(t)| dt = {stats['J_baseline']:.6f}")
        print(f"∫_0^{{t*}} |M_d^adaptive(t)| dt = {stats['J_adaptive']:.6f}")
        print(f"抑制比 k = {stats['kappa']:.6f}")
        print("="*60)

    # ========= 修改点：将节点16状态图改为“无故障情况下节点16单线曲线” =========
    def plot_node16_state_comparison(self):
        """
        绘制节点16状态变量（相位θ）随时间的两条曲线：
        1) 无故障（基线）
        2) 有故障 + 自适应控制（hub_enhancement/adaptive）
        其余程序保持不变。
        """
        # 基线检查
        if not self.results or 'no_fault' not in self.results or 'none' not in self.results['no_fault']:
            print("缺少无故障基线结果，无法绘制节点16状态曲线")
            return
        scenario_name = 'hub_enhancement'
        if scenario_name not in self.results or 'adaptive' not in self.results[scenario_name]:
            print("缺少故障+自适应控制结果，无法绘制节点16状态对比曲线")
            return
        
        fault_node_index = 15  # 节点16（0-based）
        
        # 1) 无故障（基线）
        base = self.results['no_fault']['none']
        time_base = base['time']
        x_base = base['states'][fault_node_index]
        
        # 2) 有故障 + 自适应控制
        scn_adp = self.results[scenario_name]['adaptive']
        time_adp = scn_adp['time']
        x_adp = scn_adp['states'][fault_node_index]
        
        # 作图
        plt.figure(figsize=(12, 6))
        plt.plot(time_base, x_base, linewidth=2.5, label='节点16（无故障）')
        plt.plot(time_adp, x_adp, linewidth=2.5, linestyle='-.', label='节点16（有故障+自适应控制）')
        
        # 故障时间区间（仅作为参考标记）
        fault_scenario = self.experiment_config['fault_scenarios'][0]
        fault_start = fault_scenario['start_time']
        fault_end = fault_scenario['start_time'] + fault_scenario['duration']
        plt.axvspan(fault_start, fault_end, alpha=0.15, color='gray', label=f'故障时间段 ({fault_start:.1f}-{fault_end:.1f}s)')
        plt.axvline(x=fault_start, color='gray', linestyle=':', alpha=0.8, linewidth=1)
        plt.axvline(x=fault_end, color='gray', linestyle=':', alpha=0.8, linewidth=1)
        
        plt.xlabel('时间 (s)', fontsize=15)
        plt.ylabel('状态变量 x_16 (相位θ)', fontsize=15)
        plt.title('节点16状态变量对比：无故障 vs. 有故障+自适应控制', fontsize=15, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim(0, min(200, self.experiment_config['simulation_duration']))
        plt.tight_layout()
        filename = 'node16_state_no_fault_vs_adaptive.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"节点16状态对比图已保存为: {filename}")
        plt.show()

    # ================= 新增：按论文(6)式计算能量成本 J =================
    def compute_energy_cost(self, time_array, Md_series, control_signals):
        """
        按 J(l)=∫_0^{t*} [ w(t)|Md(t)| + ψ ||l(t)||^2 ] dt 计算
        对于仿真未覆盖到 t* 的区间，|Md| 与 ||l||^2 统一按 0 补齐。
        """
        psi = float(self.adaptive_controller.psi)
        t_star = float(self.grid.get_spectral_properties()['t_star'])
        dt = float(self.experiment_config['time_step']) if self.experiment_config['time_step'] > 0 else 0.02
    
        # 统一到 [0, t*] 时间网格
        t_common = np.arange(0.0, max(t_star, 0.0) + 1e-12, dt)
    
        # |Md| 与 ||l||^2：在仿真区间外补 0
        Md_on_common = np.interp(t_common, time_array, Md_series, left=0.0, right=0.0)
    
        if control_signals is None or control_signals.size == 0:
            energy_series_on_common = np.zeros_like(t_common)
        else:
            energy_series = np.sum(control_signals**2, axis=0)  # 原时间网格上的 ||l||^2
            energy_series_on_common = np.interp(t_common, time_array, energy_series, left=0.0, right=0.0)
    
        # w(t) 在统一网格上计算
        w_on_common = np.array([self.adaptive_controller.compute_time_weight_windowed(t) for t in t_common])
    
        integrand = w_on_common * np.abs(Md_on_common) + psi * energy_series_on_common
        J_val = np.trapz(integrand, t_common)
        return J_val, {'w': w_on_common, 'energy_series': energy_series_on_common}


    # ================= 新增：打印能效比 J_static/J_adaptive =================
    def print_energy_efficiency_ratio(self, scenario_name='hub_enhancement'):
        if scenario_name not in self.results:
            print("尚无结果，无法计算能效比。")
            return
        res = self.results[scenario_name]
        if 'static' not in res or 'adaptive' not in res:
            print("缺少 static 或 adaptive 结果，无法计算能效比。")
            return
        J_static = res['static'].get('J', None)
        J_adaptive = res['adaptive'].get('J', None)
        if J_static is None or J_adaptive is None or J_adaptive == 0:
            print("J_static 或 J_adaptive 缺失/为0，无法计算能效比。")
            return
        ratio = float(J_static / J_adaptive)
        print("\n" + "="*60)
        print("能源效率对比（论文式(6)）：J_static / J_adaptive")
        print("="*60)
        print(f"J(static)   = {J_static:.6f}")
        print(f"J(adaptive) = {J_adaptive:.6f}")
        print(f"能效比       = {ratio:.6f}")
        print("="*60)

# --------------------- 主实验函数 ---------------------
def run_complete_experiment():
    """运行完整的电力系统实验：逻辑不变"""
    print("=== Power Grid Cascading Fault Experiment ===")
    
    # 1. 初始化电力系统模型
    print("1. Initializing power grid model...")
    try:
        grid = PowerGridModel()
    except Exception as e:
        print(f"Failed to load case39.mat, using synthetic data: {e}")
        # 创建简化模型（加载失败时备用）
        grid = PowerGridModel()
        grid.N = 10
        # 初始化简化参数
        grid.adjacency = np.random.choice([0, 1], size=(10, 10), p=[0.7, 0.3])
        np.fill_diagonal(grid.adjacency, 0)
        grid.adjacency = np.triu(grid.adjacency) + np.triu(grid.adjacency, 1).T
        grid.M = np.ones(10) * 10.0
        grid.D = np.ones(10) * 1.0
        grid.theta0 = np.random.normal(0, 0.1, 10)
        grid.L = grid.compute_laplacian()
        grid.build_system_matrix_H()
    
    # 2. 显示系统信息
    spectral = grid.get_spectral_properties()
    print(f"   - System size: {grid.N} nodes")
    print(f"   - Local time scale τ_l: {spectral['tau_l']:.3f} s")
    print(f"   - Critical time scale τ_c: {spectral['tau_c']:.3f} s")
    print(f"   - Global time scale t*: {spectral['t_star']:.3f} s")
    
    # 3. 运行实验
    print("2. Running comparative experiments...")
    experiment_runner = ExperimentRunner(grid)
    results = experiment_runner.run_comparative_experiments()
    
    # 4. 输出t=0时刻的熵St值
    print("3. Outputting initial entropy values at t=0...")
    experiment_runner.output_initial_entropy_values()
    
    # 5. 分析无故障无控制情况下熵的动态特性
    print("4. Analyzing entropy dynamics in no-fault no-control scenario...")
    entropy_analysis = experiment_runner.analyze_entropy_dynamics()
    
    # 6. 保存结果
    print("5. Saving results...")
    experiment_runner.save_results()
    
    # 7. 绘制熵对比图
    print("6. Generating entropy comparison plot...")
    experiment_runner.plot_entropy_comparison()
    
    # 8. 绘制故障期间熵差Md对比图
    print("7. Generating entropy difference Md during fault period plot...")
    experiment_runner.plot_entropy_difference_fault_period()
    
    # 9. 绘制功能多样性Neff对比图
    print("8. Generating functional diversity Neff plot...")
    experiment_runner.plot_functional_diversity_comparison()
    
    # 10. 绘制控制输入U图（仅节点16）
    print("9. Generating control input U plot for node 16 only...")
    experiment_runner.plot_control_signals()
    
    # 11. 绘制无故障无控制状态变量x变化曲线
    print("10. Generating state variables x plot for no-fault no-control scenario...")
    experiment_runner.plot_state_variables_no_fault()
    
    # 12. 绘制节点16脆弱性变化曲线（单图三线）
    print("11. Generating node 16 vulnerability plot (combined)...")
    experiment_runner.plot_node16_vulnerability()

    # 12b. （名称保持）绘制无故障情况下节点16状态曲线（单线）
    print("11b. Generating node 16 state curve in no-fault scenario...")
    experiment_runner.plot_node16_state_comparison()

    # 12c. 计算并输出 0~t* 的抑制比 k（缺值按 0 处理）
    print("11c. Computing and printing suppression ratio k over [0, t*] ...")
    experiment_runner.print_kappa_suppression()

    # 12d. 新增：计算并打印能源效率比 J_static / J_adaptive
    print("11d. Computing and printing energy efficiency ratio J_static / J_adaptive ...")
    experiment_runner.print_energy_efficiency_ratio()
    
    print("=== Experiment Completed ===")
    return experiment_runner, entropy_analysis

if __name__ == "__main__":
    # 运行完整实验
    experiment_runner, entropy_analysis = run_complete_experiment()
