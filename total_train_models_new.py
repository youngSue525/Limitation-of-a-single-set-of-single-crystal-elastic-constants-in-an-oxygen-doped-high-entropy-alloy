import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.linalg import inv
from sklearn.metrics import r2_score  # 用于计算 R² 值
from scipy.optimize import fsolve, minimize
import torch
import torch.nn as nn
import matplotlib.ticker as ticker
from adjustText import adjust_text  # 导入 adjustText 库

import random
import sympy as sp
import matplotlib as mpl
# 设置全局参数
mpl.rcParams['figure.dpi'] = 100  # 设置全局DPI为100
plt.rcParams['xtick.direction'] = 'in'  # 将x轴的刻度线方向设置向内
plt.rcParams['ytick.direction'] = 'in'  # 将y轴的刻度方向设置向内
plt.rcParams['font.family'] = 'Times New Roman'


def getE(S, L1, L2, L3):
    S11, S12, S13, S14, S15, S16 = S[0, 0], S[0, 1], S[0, 2], S[0, 3], S[0, 4], S[0, 5]
    S22, S23, S24, S25, S26 = S[1, 1], S[1, 2], S[1, 3], S[1, 4], S[1, 5]
    S33, S34, S35, S36 = S[2, 2], S[2, 3], S[2, 4], S[2, 5]
    S44, S45, S46 = S[3, 3], S[3, 4], S[3, 5]
    S55, S56 = S[4, 4], S[4, 5]
    S66 = S[5, 5]

    A = 2 * (S11 - S12) / S44  # 仅适用于立方晶系
    E = S11 * L1**4 + S22 * L2**4 + S33 * L3**4 + \
        (S44 + 2*S23) * (L2 * L3)**2 + (S55 + 2*S13) * (L1 * L3)**2 + (S66 + 2*S12) * (L1 * L2)**2 + \
        2 * ((S14 + S56) * L1**2 + S24 * L2**2 + S34 * L3**2) * L2 * L3 + \
        2 * (S15 * L1**2 + (S25 + S46) * L2**2 + S35 * L3**2) * L1 * L3 + \
        2 * (S16 * L1**2 + S26 * L2**2 + (S36 + S45) * L3**2) * L1 * L2
    E = 1 / E

    Emin = np.min(E)
    Emax = np.max(E)

    # print(Emin, Emax)

    return E, A, Emin, Emax



def euler_to_direction(phi1, Phi, phi2):
    """
    将欧拉角 (phi1, Phi, phi2) 转换为方向向量 <l1, l2, l3>。

    参数:
    phi1 (float): 第一个欧拉角（度）。
    Phi (float): 第二个欧拉角（度）。
    phi2 (float): 第三个欧拉角（度）。

    返回:
    direction_vector (numpy.ndarray): 方向向量 <l1, l2, l3>。
    """
    # 将角度转换为弧度
    phi1 = np.radians(phi1)
    Phi = np.radians(Phi)
    phi2 = np.radians(phi2)

    # 定义绕 z 轴和 x 轴旋转的矩阵
    def rotation_z(angle):
        return np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])

    def rotation_x(angle):
        return np.array([
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)]
        ])

    # 计算旋转矩阵
    R_z1 = rotation_z(phi1)  # 第一次绕 z 轴旋转
    R_x = rotation_x(Phi)  # 绕 x 轴旋转
    R_z2 = rotation_z(phi2)  # 第二次绕 z 轴旋转

    # 组合旋转矩阵
    R = np.dot(R_z2, np.dot(R_x, R_z1))

    # 方向向量是旋转矩阵的第三列
    direction_vector = R[2, :]

    return direction_vector


def direction_to_euler(l1, l2, l3):
    """
    将方向向量 <l1, l2, l3> 转换为欧拉角 (phi1, Phi, phi2)。

    参数:
    l1 (float): 方向向量的 x 分量。
    l2 (float): 方向向量的 y 分量。
    l3 (float): 方向向量的 z 分量。

    返回:
    phi1 (float): 第一个欧拉角（度）。
    Phi (float): 第二个欧拉角（度）。
    phi2 (float): 第三个欧拉角（度）。
    """
    # 归一化方向向量
    direction = np.array([l1, l2, l3])
    direction = direction / np.linalg.norm(direction)

    # 计算 Phi 和 phi1
    Phi = np.arccos(direction[2])  # 方向向量与 z 轴的夹角
    phi1 = np.arctan2(direction[1], direction[0])  # 方向向量在 xy 平面的投影与 x 轴的夹角

    # 计算 phi2
    # 通过旋转矩阵的第三列提取 phi2
    # 由于 phi2 是绕新 z 轴的旋转，通常可以设为 0
    phi2 = 0.0

    # 将弧度转换为度
    phi1 = np.degrees(phi1)
    Phi = np.degrees(Phi)
    phi2 = np.degrees(phi2)

    return phi1, Phi, phi2



def direction_to_cosines(l1, l2, l3):
    """
    将方向向量 <l1, l2, l3> 转换为方向余弦 (alpha, beta, gamma)。

    参数:
    l1 (float): 方向向量的 x 分量。
    l2 (float): 方向向量的 y 分量。
    l3 (float): 方向向量的 z 分量。

    返回:
    alpha (float): 方向向量与 x 轴的夹角的余弦值。
    beta (float): 方向向量与 y 轴的夹角的余弦值。
    gamma (float): 方向向量与 z 轴的夹角的余弦值。
    """
    # 归一化方向向量
    direction = np.array([l1, l2, l3])
    direction = direction / np.linalg.norm(direction)

    # 方向余弦就是归一化后的方向向量
    alpha, beta, gamma = direction

    return alpha, beta, gamma

def euler_to_E(phi1, Phi, phi2, S):
    direction = euler_to_direction(phi1, Phi, phi2)

    l1, l2, l3 = direction[:]

    cosines_direction = direction_to_cosines(l1, l2, l3)
    L1, L2, L3 = cosines_direction[:]

    E, A, Emin, Emax = getE(S, L1, L2, L3)


    return E, direction


def calculate_A(h, k, l):
    """
    计算给定的公式 A = ((h**2)*(k**2) + (h**2)*(l**2) + (k**2)*(l**2)) / ((h**2) + (k**2) + (l**2))**2

    参数:
    h, k, l (float 或 int): 输入的三个数值

    返回值:
    float: 计算结果
    """
    numerator = (h ** 2 * k ** 2) + (h ** 2 * l ** 2) + (k ** 2 * l ** 2)
    denominator = (h ** 2 + k ** 2 + l ** 2) ** 2
    return numerator / denominator


def euler_to_A(phi1, Phi, phi2):
    direction = euler_to_direction(phi1, Phi, phi2)

    l1, l2, l3 = direction[:]
    # A = calculate_A(l1, l2, l3)

    cosines_direction = direction_to_cosines(l1, l2, l3)
    L1, L2, L3 = cosines_direction[:]
    A = calculate_A(L1, L2, L3)

    return A

# 定义方程组
def equations(vars, S11, S12, S44):
    x, y, z = vars
    eq1 = (x + y) / ((x - y) * (x + 2 * y)) - S11  # 第一个公式
    eq2 = -y / ((x - y) * (x + 2 * y)) - S12      # 第二个公式
    eq3 = z - 1 / S44
    return [eq1, eq2, eq3]

# 定义公式模型
def function_C_A(A, a, b, c):
    return a - A * (2 * (a - b) - c)


def generate_euler_angles(num_angles):
    """
    根据 BCC 结构 (Im-3m 空间群) 的对称性生成均匀分布的欧拉角。

    参数:
    num_angles (int): 需要生成的欧拉角数量。

    返回:
    euler_angles (np.ndarray): 形状为 (num_angles, 3) 的欧拉角数组。
    """
    # 生成随机欧拉角
    phi1 = np.random.uniform(0, 360, num_angles)  # φ1 ∈ [0, 360]
    Phi = np.random.uniform(0, 180, num_angles)  # Φ ∈ [0, 180]
    phi2 = np.random.uniform(0, 360, num_angles)  # φ2 ∈ [0, 360]

    # 组合成欧拉角
    euler_angles = np.vstack((phi1, Phi, phi2)).T

    return euler_angles

def calc_Eiso_from_C(C11, C12, C44):
    Gv = (C11-C12+3*C44)/5
    Gr = 5*C44*(C11-C12)/(3*(C11-C12)+4*C44)
    G = (Gv+Gr) / 2

    B = (C11+2*C12)/3

    Eiso = 9 *B*G / (3*B+G)
    return Eiso

def calc_A_from_C(C11, C12, C44):

    return 2 * C44/ (C11-C12)





class ElasticConstantOptimizer(nn.Module):
    # def __init__(self, init_C11=152, init_C12=96.9, init_C44=32.1):
    def __init__(self, init_C11=159.8, init_C12=114.3, init_C44=18.5):
        super().__init__()
        # 初始化可训练参数，使用sigmoid约束范围
        self.C11 = nn.Parameter(torch.tensor(init_C11, dtype=torch.float32))
        self.C12 = nn.Parameter(torch.tensor(init_C12, dtype=torch.float32))
        self.C44 = nn.Parameter(torch.tensor(init_C44, dtype=torch.float32))

        # 建议参数范围
        self.C11_range = (0.0, 200.0)
        self.C12_range = (0.0, 200.0)
        self.C44_range = (0.0, 100.0)

        # 弹性稳定性条件约束
        self.stability_margin = 1e-3  # 防止除零错误

    def apply_constraints(self):
        """应用物理约束和稳定性条件"""
        with torch.no_grad():
            # 基础范围约束
            self.C11.data = torch.clamp(self.C11, *self.C11_range)
            self.C12.data = torch.clamp(self.C12, *self.C12_range)
            self.C44.data = torch.clamp(self.C44, *self.C44_range)

            # 弹性稳定性条件
            cond1 = self.C11 - self.C12
            if cond1 < self.stability_margin:
                self.C12.data = self.C11.data - self.stability_margin

            cond2 = self.C11 + 2 * self.C12
            if cond2 < self.stability_margin:
                adjust = (self.stability_margin - cond2) / 2
                self.C11.data += adjust
                self.C12.data += adjust

    def forward(self, A):
        """计算1/E的预测值"""
        C11 = self.C11 + self.stability_margin  # 保证数值稳定性
        C12 = self.C12 + self.stability_margin
        C44 = self.C44 + self.stability_margin

        term1 = (C11 + C12) / ((C11 - C12) * (C11 + 2 * C12))
        term2 = (2 * C44 - C11 + C12) / (C44 * (C11 - C12))
        inv_E = term1 - A * term2

        return inv_E


def train_model(E_data, A_data, epochs=4000, lr=0.01):
    # 数据预处理
    A_tensor = torch.tensor(A_data, dtype=torch.float32)
    inv_E_tensor = 1.0 / torch.tensor(E_data, dtype=torch.float32)

    # 初始化模型
    model = ElasticConstantOptimizer()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练循环
    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()

        # 前向计算
        pred_inv_E = model(A_tensor)

        # 计算损失
        # loss = torch.mean((pred_inv_E - inv_E_tensor) ** 2)
        loss = torch.mean(abs(1/pred_inv_E - 1/inv_E_tensor))

        # 反向传播
        loss.backward()
        optimizer.step()

        # 应用物理约束
        model.apply_constraints()

        # 记录损失
        losses.append(loss.item())

        if epoch % 100 == 0:
            print(f'Epoch {epoch}: Loss = {loss.item():.4e} | '
                  f'C11 = {model.C11.item():.1f}, '
                  f'C12 = {model.C12.item():.1f}, '
                  f'C44 = {model.C44.item():.1f}')

    return model, losses, epochs


# 示例数据使用
if __name__ == "__main__":

    # 读取数据
    df = pd.read_excel('E:/博士/小论文/VNbZrTi弹性模量/Figures/data/HE_all_20250429.xlsx')

    # 提取数据
    Grain_ID_new = df["Grain_ID_new"]
    Grain_ID = df["Grain_ID"]
    euler1 = df["Euler1"]
    euler2 = df["Euler2"]
    euler3 = df["Euler3"]
    moduli_exp = df["Modulus"]
    moduli_theo_exp = df["ΔE"]
    yes_or_no = df["1(fine)_2(weak)"]
    moduli_theo = df["Theo_E"]
    yes_or_no_new = df["1(fine)_2(weak)_new"]

    # 筛选 yes_or_no 等于 1 或 3 的数据
    # filtered_indices = yes_or_no.isin([1, 3])

    filtered_indices = yes_or_no == 1
    filtered_euler1 = euler1[filtered_indices]
    filtered_euler2 = euler2[filtered_indices]
    filtered_euler3 = euler3[filtered_indices]
    filtered_moduli = moduli_exp[filtered_indices]
    filtered_moduli_theo = moduli_theo[filtered_indices]

    filtered_A = euler_to_A(filtered_euler1, filtered_euler2, filtered_euler3)


    # 数据准备
    A_data = np.array([[x] for x in filtered_A], dtype=np.float32)  # 输入 A
    E_data = np.array([[x] for x in filtered_moduli], dtype=np.float32)  # 输入 E

    # 示例实验数据 (需要替换为真实数据)
    E_samples = E_data  # 弹性模量
    A_samples = A_data  # 取向参数

    # 训练模型
    trained_model, loss_history, epochs = train_model(E_samples, A_samples)

    # 输出最终结果
    print("\nOptimized Parameters:")
    print(f"C11 = {trained_model.C11.item():.1f} GPa")
    print(f"C12 = {trained_model.C12.item():.1f} GPa")
    print(f"C44 = {trained_model.C44.item():.1f} GPa")

    # # 绘制图形
    # plt.figure(figsize=(8, 6))
    # plt.plot(range(epochs), loss_history, label='Training Loss', color='black', linewidth=2)
    # plt.xlabel('Epochs', fontsize=24, fontname='Times New Roman', weight='bold')
    # plt.ylabel('Loss', fontsize=24, fontname='Times New Roman', weight='bold')
    # plt.grid(True, linestyle='--', alpha=0.6)
    # plt.legend(fontsize=24)
    #
    # plt.tick_params(axis='both', labelsize=18)
    #
    #
    # plt.margins(0.1, 0.1)
    # # 调整布局
    # plt.tight_layout()
    #
    # plt.show()

    # 初始化列表保存计算结果
    E_list = []

    C11, C12, C44 = trained_model.C11.item(), trained_model.C12.item(), trained_model.C44.item()

    C = np.array([
        [C11, C12, C12, 0, 0, 0],
        [C12, C11, C12, 0, 0, 0],
        [C12, C12, C11, 0, 0, 0],
        [0, 0, 0, C44, 0, 0],
        [0, 0, 0, 0, C44, 0],
        [0, 0, 0, 0, 0, C44]
    ])
    S = inv(C)


    # 计算每个欧拉角对应的弹性模量
    for i in range(len(euler1)):
        phi1 = euler1[i]
        Phi = euler2[i]
        phi2 = euler3[i]

        E, direction = euler_to_E(phi1, Phi, phi2, S)
        E_list.append(E)

    # 创建新的 DataFrame 保存结果
    result_df = pd.DataFrame({
        'Grain_ID_new': Grain_ID_new,
        'Grain_ID': Grain_ID,
        'Calculated_E': E_list,
        'Experimental_E': moduli_exp,
        "Theo_E": moduli_theo,
        'E_exp_opt': np.array(moduli_exp) - np.array(E_list),
        'E_exp_theo': -moduli_theo_exp,
        "1(fine)_2(weak)": yes_or_no,
        "1(fine)_2(weak)_new": yes_or_no_new,

    })

    # 保存到新的 Excel 文件
    result_df.to_excel('E:/博士/小论文/VNbZrTi弹性模量/Figures/data/calculated_E_results.xlsx', index=False)


    print(f"E_001 = {euler_to_E(0, 0, 0, S)[0]:.1f} GPa")
    print(f"E_101 = {euler_to_E(0, 45, 0, S)[0]:.1f} GPa")
    print(f"E_111 = {euler_to_E(45, 54.74, 0, S)[0]:.1f} GPa")
    print(f"E_iso = {calc_Eiso_from_C(C11, C12, C44):.1f} GPa")
    print(f"A = {calc_A_from_C(C11, C12, C44):.1f}")


    # 读取数据
    df = pd.read_excel('E:/博士/小论文/VNbZrTi弹性模量/Figures/data/calculated_E_results.xlsx')
    # 提取数据
    Grain_ID_new = df["Grain_ID_new"]
    moduli_opt = df["Calculated_E"]
    moduli_exp = df["Experimental_E"]
    moduli_theo = df["Theo_E"]
    yes_or_no = df["1(fine)_2(weak)"]

    # 筛选 yes_or_no 等于 1 或 3 的数据
    # filtered_indices = yes_or_no.isin([1, 3])
    # 过滤数据
    filtered_indices = yes_or_no == 1
    filtered_Grain_ID = Grain_ID_new[filtered_indices]
    filtered_moduli_opt = moduli_opt[filtered_indices]
    filtered_moduli_exp = moduli_exp[filtered_indices]
    filtered_moduli_theo = moduli_theo[filtered_indices]
    # 计算平均绝对误差
    variance_opt = np.mean(abs(filtered_moduli_opt - filtered_moduli_exp))  # moduli_exp 和 moduli_opt 的误差
    variance_theo = np.mean(abs(filtered_moduli_theo - filtered_moduli_exp))  # moduli_exp 和 moduli_theo 的误差
    # 创建子图
    fig, axs = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'wspace': 0.5})
    # 设置坐标轴范围
    vmin = 70
    vmax = 100
    # 子图顺序调整为：理论值在左 (axs[0])，优化值在右 (axs[1])
    # ----------------------------------------------------------
    # 子图 0（左图）：filtered_moduli_exp vs filtered_moduli_theo
    scatter1 = axs[0].scatter(filtered_moduli_exp, filtered_moduli_theo, color='white', s=50, marker='o',
                              edgecolor='black')
    axs[0].plot([vmin, vmax], [vmin, vmax], color='red', linestyle='--', label='y = x')
    axs[0].text(0.05, 0.9, f'Averange ΔE (GPa) = {variance_theo:.3f}', transform=axs[0].transAxes, fontsize=20,
                weight='bold')
    axs[0].set_xlabel('Experimental Modulus (GPa)', fontsize=20, weight='bold')
    axs[0].set_ylabel('Theoretical Modulus (GPa)', fontsize=20, weight='bold')

    # 子图 1（右图）：filtered_moduli_exp vs filtered_moduli_opt
    scatter2 = axs[1].scatter(filtered_moduli_exp, filtered_moduli_opt, color='white', s=50, marker='o',
                              edgecolor='black')
    axs[1].plot([vmin, vmax], [vmin, vmax], color='red', linestyle='--', label='y = x')
    axs[1].text(0.05, 0.9, f'Averange ΔE (GPa) = {variance_opt:.3f}', transform=axs[1].transAxes, fontsize=20,
                weight='bold')
    axs[1].set_xlabel('Experimental Modulus (GPa)', fontsize=20, weight='bold')
    axs[1].set_ylabel('Optimized Modulus (GPa)', fontsize=20, weight='bold')

    # 调整标签部分（注意交换对应的数据）
    # ----------------------------------
    # 左图标签（原理论值图）
    texts1 = []
    for i, txt in enumerate(filtered_Grain_ID):
        texts1.append(
            axs[0].text(filtered_moduli_exp.iloc[i], filtered_moduli_theo.iloc[i], txt, fontsize=12, weight='bold'))
    adjust_text(texts1, ax=axs[0], arrowprops=dict(arrowstyle='->', color='black'))

    # 右图标签（原优化值图）
    texts2 = []
    for i, txt in enumerate(filtered_Grain_ID):
        texts2.append(
            axs[1].text(filtered_moduli_exp.iloc[i], filtered_moduli_opt.iloc[i], txt, fontsize=12, weight='bold'))
    adjust_text(texts2, ax=axs[1], arrowprops=dict(arrowstyle='->', color='black'))
    # 设置 X 轴和 Y 轴比例一致
    axs[1].set_aspect('equal')
    # 设置刻度字体大小
    axs[0].tick_params(axis='both', labelsize=16)
    axs[1].tick_params(axis='both', labelsize=16)
    # 统一坐标轴范围
    for ax in axs:
        ax.set_xlim([vmin, vmax])
        ax.set_ylim([vmin, vmax])
        # 设置x轴的刻度间隔为5
        ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
        # 设置y轴的刻度间隔为5
        ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
    # 调整子图间距和布局
    plt.subplots_adjust(wspace=0.1)  # 调整子图间距和图例位置

    # 显示图形
    plt.show()

    print(f"variance_opt = {variance_opt:.3f} GPa")