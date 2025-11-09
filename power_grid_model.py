import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import networkx as nx
from scipy.integrate import solve_ivp
import math

np.random.seed(42)

# ============================
# 字体配置（支持中文）
# ============================

def set_chinese_font():
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

set_chinese_font()

# =============================================================
# IEEE 39 节点电力系统（基于 Kuramoto 振荡器）
# 目标：用于级联故障理论验证与多尺度时间标度计算
# 关键修正：全局尺度时间 t* 按“无故障参数”计算
# =============================================================

class PowerGridModel:
    """
    IEEE 39 节点电力系统模型（Kuramoto 网络）
    - 从 case39.mat 读取 bus / gen / branch
    - 初始化动力学参数 M, D, 以及功率注入/负荷
    - 构建邻接矩阵与拉普拉斯 L
    - 构建系统矩阵 H = -diag(a_i) + D_x * L
    - 多尺度时间标度：τ_l, τ_c, t*（t* 基于无故障参数）
    """

    def __init__(self, case39_mat_path="case39.mat"):
        self.case39_mat_path = case39_mat_path
        self.load_case39_parameters()
        self.N = self.n
        self.initialize_ieee39_parameters()
        self.initialize_dynamics()
        self.build_system_matrix_H()  # 初始（可含控制项），但 t* 计算将使用无故障参数

    # ------------------------- 数据装载与图结构 -------------------------
    def load_case39_parameters(self):
        """加载 case39.mat 中的 bus/gen/branch 信息"""
        try:
            mat_data = sio.loadmat(self.case39_mat_path)
            self.bus = mat_data["bus"].astype(float)
            self.gen = mat_data["gen"].astype(float)
            self.branch = mat_data["branch"].astype(float)
            self.n = self.bus.shape[0]

            # 发电机节点（0-indexed）
            self.gen_buses = self.gen[:, 0].astype(int) - 1
            # 负荷节点（0-indexed, bus 第二列类型：1=PQ，2=PV，3=平衡）
            self.load_buses = [i for i in range(self.n) if self.bus[i, 1] == 1]
            # 平衡节点（0-indexed）
            self.balance_bus = int(self.bus[self.bus[:, 1] == 3, 0][0]) - 1

            print(f"检测到 {len(self.gen_buses)} 台发电机")
            print(f"检测到 {len(self.load_buses)} 个负荷节点")
            print(f"平衡节点：Bus {self.balance_bus + 1}")
        except Exception as e:
            raise ValueError(f"加载case39参数失败: {e}")

    def initialize_ieee39_parameters(self):
        """从 branch 数据构建邻接矩阵与拉普拉斯矩阵"""
        self.branches = []
        for row in self.branch:
            fbus = int(row[0]) - 1
            tbus = int(row[1]) - 1
            self.branches.append((fbus, tbus))

        # 邻接矩阵
        self.adjacency = np.zeros((self.N, self.N))
        for i, j in self.branches:
            self.adjacency[i, j] = 1
            self.adjacency[j, i] = 1

        # 拉普拉斯矩阵 L = D - A
        self.L = self.compute_laplacian()

    def compute_laplacian(self):
        degree = np.diag(np.sum(self.adjacency, axis=1))
        return degree - self.adjacency

    # ------------------------- 动力学与系统矩阵 -------------------------
    def initialize_dynamics(self):
        """初始化 M、D、功率、同步系数 D_x 与初始相位"""
        self.M = np.ones(self.N) * 10.0
        self.D = np.ones(self.N) * 1.0

        for i in range(self.N):
            if i in self.gen_buses:
                self.M[i] = 14.0
                self.D[i] = 1.5
            elif i in self.load_buses:
                self.M[i] = 6
                self.D[i] = 9

        # 机械功率与负荷
        self.P_mech = np.zeros(self.N)
        self.P_load = np.zeros(self.N)
        for gen_bus in self.gen_buses:
            self.P_mech[gen_bus] = 4.95 + np.random.uniform(-0.5, 0.5)
        for load_bus in self.load_buses:
            self.P_load[load_bus] = 3.0 + np.random.uniform(-0.5, 0.5)

        # 同步（耦合）系数
        self.D_x = 0.2

        # 控制增益（默认常数，也可在外部更新）
        self.l_i = np.zeros(self.N) - 0.5

        # 初始相角
        self.theta0 = self.compute_initial_angles()

    def build_system_matrix_H(self):
        """
        构建系统矩阵 H = -diag(a_i) + D_x * L
        a_i = A_i + l_i + f'_i(0), 其中 A_i 由 (P_mech - P_load)/M 给出
        """
        try:
            # A_i（固有动态项）
            self.A_i = (self.P_mech - self.P_load) / self.M
            # 故障导数项（默认无故障）
            self.f_prime_i = np.zeros(self.N)
            # 有效参数
            self.a_i = self.A_i + self.l_i + self.f_prime_i
            # 系统矩阵
            self.H = -np.diag(self.a_i) + self.D_x * self.L
            print("系统矩阵H构建完成，形状:", self.H.shape)
            return self.H
        except Exception as e:
            raise ValueError(f"构建系统矩阵H失败: {e}")

    def update_system_matrix_H(self, fault_node=None, fault_strength=0.0, control_gains=None):
        """根据故障与控制增益更新 H（注意：t* 的计算仍将基于无故障参数）"""
        try:
            self.f_prime_i = np.zeros(self.N)
            if fault_node is not None:
                self.f_prime_i[fault_node] = float(fault_strength)
            if control_gains is not None:
                self.l_i = np.array(control_gains, dtype=float)
            self.A_i = (self.P_mech - self.P_load) / self.M
            self.a_i = self.A_i + self.l_i + self.f_prime_i
            self.H = -np.diag(self.a_i) + self.D_x * self.L
            print(f"系统矩阵H已更新 (故障节点: {fault_node}, 故障强度: {fault_strength})")
            return self.H
        except Exception as e:
            raise ValueError(f"更新系统矩阵H失败: {e}")

    def compute_initial_angles(self):
        """从 bus 矩阵（第9列：度）读取相位角，转弧度；发电机加入微扰"""
        try:
            phase_angles_deg = self.bus[:, 8]
            phase_angles_rad = phase_angles_deg * np.pi / 180.0
            for i in self.gen_buses:
                phase_angles_rad[i] += 0.01 * np.random.randn()
            return phase_angles_rad
        except Exception:
            return np.random.normal(0, 0.1, self.N)

    # ------------------------- 动力学：Kuramoto -------------------------
    def kuramoto_dynamics(self, t, theta, fault_config=None):
        dtheta_dt = np.zeros(self.N)
        current_fault_disturbance = np.zeros(self.N)
        fault_node = -1

        # 兼容两种故障配置格式
        if fault_config:
            if 't_start' in fault_config and 't_end' in fault_config:
                if fault_config["t_start"] <= t <= fault_config["t_end"]:
                    fault_node = fault_config["node"]
                    current_fault_disturbance[fault_node] = fault_config.get("disturbance", 0.0) 
            elif 'start_time' in fault_config and 'duration' in fault_config:
                if fault_config["start_time"] <= t <= fault_config["start_time"] + fault_config["duration"]:
                    fault_node = fault_config["node"]
                    current_fault_disturbance[fault_node] = fault_config.get("f_prime", 0.0) 

        for i in range(self.N):
            # 1) 功率不平衡项
            power_imbalance = (self.P_mech[i] - self.P_load[i]) / self.M[i]
            # 2) 同步耦合项
            coupling = 0.0
            for j in range(self.N):
                if self.adjacency[i, j] > 0:
                    coupling += math.sin(theta[j] - theta[i])
            # 3) 阻尼项
            damping = -self.D[i] * theta[i] / self.M[i]
            # 4) 故障项（若触发）
            fault_term = current_fault_disturbance[i] * theta[i] if i == fault_node else 0.0
            # 5) 控制项（线性反馈）
            control_term = self.l_i[i] * theta[i]
            dtheta_dt[i] = power_imbalance + self.D_x * coupling + damping + fault_term + control_term

        return dtheta_dt

    def simulate(self, t_span, initial_state=None, fault_config=None, method='RK45'):
        if initial_state is None:
            initial_state = self.theta0

        # 更新 H 以反映（可能的）故障/控制；注意：时间标度的计算不依赖这里的 H
        if fault_config:
            self.update_system_matrix_H(
                fault_node=fault_config.get("node", None),
                fault_strength=fault_config.get("disturbance", 0.0)
            )

        def dynamics_wrapper(t, y):
            return self.kuramoto_dynamics(t, y, fault_config)

        sol = solve_ivp(dynamics_wrapper, t_span, initial_state, method=method, dense_output=True)
        return sol

    # ------------------------- 关键修正：时间标度（无故障） -------------------------
    def compute_time_scales_no_fault(self):
        """
        基于“无故障参数”计算三重时间标度：
          τ_l = 1/(D_x * k̄)
          τ_c = 1/(D_x * λ_L2)
          t*  = max{ τ_c, 1/min_i |a_i^(0)| }
        其中 a_i^(0) = A_i + l_i （不含故障导数项 f'_i(0)）
        """
        # 平均度 k̄
        avg_degree = float(np.mean(np.sum(self.adjacency, axis=1)))
        # 拉普拉斯谱
        eigenvalues_L = np.linalg.eigvalsh(self.L)
        if len(eigenvalues_L) < 2:
            raise ValueError("拉普拉斯谱异常：未检测到有效的 Fiedler 特征值（λ2）。")
        lambda2 = float(eigenvalues_L[1])

        # 无故障的 a_i^(0) = A_i + l_i
        A_i_no_fault = (self.P_mech - self.P_load) / self.M
        a0 = A_i_no_fault + self.l_i
        min_abs_a0 = float(np.min(np.abs(a0)))
        if min_abs_a0 <= 0:
            min_abs_a0 = 1e-8  # 防止除零

        tau_l = (1.0 / (self.D_x * avg_degree)) if avg_degree > 0 else np.inf
        tau_c = (1.0 / (self.D_x * lambda2)) if lambda2 > 0 else np.inf
        t_star = max(tau_c, 150 / min_abs_a0)
        return tau_l, tau_c, t_star

    def get_spectral_properties(self):
        """计算谱特性；τ_l、τ_c、t* 按无故障参数计算（关键修正）"""
        eigenvalues_L, eigenvectors_L = np.linalg.eigh(self.L)
        eigenvalues_H, eigenvectors_H = np.linalg.eig(self.H)  # 当前 H 的谱，仅用于展示

        tau_l, tau_c, t_star = self.compute_time_scales_no_fault()

        spectral_properties = {
            'eigenvalues_L': eigenvalues_L,
            'eigenvectors_L': eigenvectors_L,
            'eigenvalues_H': eigenvalues_H,
            'eigenvectors_H': eigenvectors_H,
            'tau_l': tau_l,
            'tau_c': tau_c,
            't_star': t_star,
            'H_matrix': self.H,
            'a_vector': self.a_i
        }
        return spectral_properties

    # ------------------------- 信息打印与可视化 -------------------------
    def print_system_matrix_info(self):
        print("\n" + "="*60)
        print("系统矩阵 H 信息")
        print("="*60)
        print(f"矩阵维度: {self.H.shape}")
        print(f"特征值范围: [{np.min(self.H):.3f}, {np.max(self.H):.3f}]")
        print(f"有效局部参数 a_i 范围: [{np.min(self.a_i):.3f}, {np.max(self.a_i):.3f}]")
        print(f"扩散系数 D_x: {self.D_x}")
        print("="*60)
        eigenvalues_H = np.linalg.eig(self.H)[0]
        print("系统矩阵 H 前5个特征值:")
        for i in range(min(5, len(eigenvalues_H))):
            val = eigenvalues_H[i]
            if np.iscomplex(val):
                print(f"  λ_{i+1} = {val.real:.3f} + {val.imag:.3f}j")
            else:
                print(f"  λ_{i+1} = {val:.3f}")

    def visualize_network(self, highlight_nodes=None):
        G = nx.Graph()
        for i in range(self.N):
            bus_type = 'generator' if i in self.gen_buses else 'load'
            if i == self.balance_bus:
                bus_type = 'balance'
            G.add_node(i, bus_type=bus_type)
        for i, j in self.branches:
            G.add_edge(i, j)

        node_colors = []
        for i in range(self.N):
            if highlight_nodes and i in highlight_nodes:
                node_colors.append('red')
            elif i in self.gen_buses:
                node_colors.append('lightblue')
            elif i == self.balance_bus:
                node_colors.append('orange')
            else:
                node_colors.append('lightgreen')

        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, seed=42)
        nx.draw(G, pos, node_color=node_colors, node_size=300,
                with_labels=True, font_weight='bold', edge_color='gray')
        plt.title("IEEE 39-Bus Power System Topology")
        plt.show()

    def plot_system_introduction(self, highlight_fault_node=None):
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))

            # ---- 左：系统信息表格 ----
            ax1.axis('off')
            table_data = [
                ['系统参数', '具体信息'],
                ['总节点数', f'{self.N} 个'],
                ['总支路数', f'{len(self.branches)} 条'],
                ['发电机节点', f'{len(self.gen_buses)} 个'],
                ['负荷节点', f'{len(self.load_buses)} 个'],
                ['平衡节点', f'Bus {self.balance_bus + 1}'],
                ['故障节点', f'Bus {highlight_fault_node + 1}' if highlight_fault_node is not None else '无'],
                ['状态变量', '电压相位角 (rad)'],
                ['核心矩阵', '系统矩阵 H (39×39)'],
                ['理论对应', 'H = -diag(a_i) + D_x·L']
            ]

            table = ax1.table(
                cellText=table_data[1:],
                colLabels=table_data[0],
                cellLoc='left',
                loc='center',
                colWidths=[0.3, 0.7],
                bbox=[0.05, 0.05, 0.9, 0.9]
            )
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1, 2)
            for (i, j), cell in table.get_celld().items():
                if i == 0:
                    cell.set_facecolor('#4CAF50')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    if i == 6 and highlight_fault_node is not None:
                        cell.set_facecolor('#ffcccc')
                    else:
                        cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
            ax1.set_title('IEEE 39-Bus Power System Information', fontsize=16, pad=20)

            # ---- 右：拓扑图 ----
            G = nx.Graph()
            G.add_nodes_from(range(self.N))
            for i, j in self.branches:
                G.add_edge(i, j)

            node_colors = []
            node_labels = {i: str(i+1) for i in range(self.N)}
            for i in range(self.N):
                if highlight_fault_node is not None and i == highlight_fault_node:
                    node_colors.append("red")
                elif i in self.gen_buses:
                    node_colors.append("lightblue")
                elif i == self.balance_bus:
                    node_colors.append("orange")
                else:
                    node_colors.append("lightgreen")

            pos = nx.spring_layout(G, seed=42, k=2.5)
            nx.draw(G, pos,
                    node_color=node_colors,
                    node_size=500,
                    labels=node_labels,
                    font_size=8,
                    font_weight='bold',
                    edge_color='gray',
                    ax=ax2)

            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='red', label=f'Fault Node (Bus {highlight_fault_node + 1})') if highlight_fault_node is not None else Patch(facecolor='red', label='Fault Node'),
                Patch(facecolor='lightblue', label='Generator Nodes'),
                Patch(facecolor='orange', label='Balance Node'),
                Patch(facecolor='lightgreen', label='Load Nodes'),
            ]
            ax2.legend(handles=legend_elements, loc='upper right', fontsize=10)
            ax2.set_title('IEEE 39-Bus System Topology', fontsize=16, pad=20)

            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"绘制系统介绍图表失败: {e}")


# ------------------------- 测试主程序 -------------------------
if __name__ == "__main__":
    try:
        grid = PowerGridModel(case39_mat_path="case39.mat")

        print(f"=== IEEE 39节点系统 - 基于电压相位角的模型 ===")
        print(f"节点总数：{grid.N}")
        print(f"发电机节点：{[i+1 for i in grid.gen_buses]}")
        print(f"平衡节点：Bus {grid.balance_bus + 1}")

        # 故障节点设定（示例）
        fault_node = 15  # Bus 16
        print(f"故障节点：Bus {fault_node + 1}")

        # 1) 系统信息与拓扑（高亮故障）
        print("\n1. 绘制IEEE 39节点系统信息与拓扑图（故障节点红色标注）...")
        grid.plot_system_introduction(highlight_fault_node=fault_node)

        # 2) 系统矩阵信息
        print("\n2. 系统矩阵信息:")
        grid.print_system_matrix_info()

        # 3) 谱特性与多尺度时间（关键修正：无故障参数）
        spectral = grid.get_spectral_properties()
        print(f"\n3. 系统谱特性（按无故障参数计算时间标度）:")
        print(f"局部尺度时间 τ_l: {spectral['tau_l']:.6f} s")
        print(f"临界尺度时间 τ_c: {spectral['tau_c']:.6f} s")
        print(f"全局尺度时间 t*: {spectral['t_star']:.6f} s")

        # 4) 故障仿真
        print(f"\n4. 运行故障仿真...")
        fault_config = {
            "node": fault_node,
            "disturbance": 1.6,
            "t_start": 20,
            "t_end": 190
        }

        t_span = [0, 200]
        sol = grid.simulate(t_span, fault_config=fault_config)

        # 绘制 t=0 时刻所有节点相角
        plt.figure(figsize=(12, 8))
        t0_angles = sol.y[:, 0]
        colors = []
        for i in range(grid.N):
            if i in grid.gen_buses:
                colors.append('lightblue')
            elif i == grid.balance_bus:
                colors.append('orange')
            else:
                colors.append('lightgreen')
        plt.bar(range(grid.N), t0_angles, color=colors)
        plt.xticks(range(grid.N), [f'Bus {i+1}' for i in range(grid.N)], rotation=45)
        plt.xlabel('Bus Number')
        plt.ylabel('Phase Angle at t=0 (rad)')
        plt.title('Phase Angles of All Nodes at Initial Time (t=0)')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()

        print("所有仿真和绘图完成！")
    except Exception as e:
        print(f"测试失败: {e}")
