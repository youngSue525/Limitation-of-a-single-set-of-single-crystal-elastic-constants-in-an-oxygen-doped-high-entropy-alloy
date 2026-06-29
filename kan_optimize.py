import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib as mpl
from sklearn.metrics import r2_score  # 用于计算 R² 值
from scipy.linalg import inv
from scipy.optimize import curve_fit
from scipy.optimize import fsolve, root, minimize

import torch
import torch.nn as nn
import torch.optim as optim

import random

import matplotlib as mpl


random.seed(250)
torch.manual_seed(250)


# 设置全局参数
mpl.rcParams['figure.dpi'] = 150  # 设置全局DPI为150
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
def equations(vars):
    x, y = vars
    eq1 = (x + y) / ((x - y) * (x + 2 * y)) - a  # 第一个公式
    eq2 = -y / ((x - y) * (x + 2 * y)) - b      # 第二个公式
    return [eq1, eq2]

# 定义公式模型
def model(A, a, b, c):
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

def calc_C_from_S(a, b, c):
    # 求解 z
    zz = 1 / c
    # 初始猜测值
    initial_guess = [152, 96.9]
    # 求解 x 和 y
    xx, yy = fsolve(equations, initial_guess)
    return xx, yy, zz


# 读取数据
df = pd.read_excel('E:/博士/小论文/VNbZrTi弹性模量/Figures/data/HE_all_20250429.xlsx')

# 提取数据
euler1 = df["Euler1"]
euler2 = df["Euler2"]
euler3 = df["Euler3"]
moduli_exp = df["Modulus"]
moduli_theo = df["Theo_E"]
yes_or_no = df["1(fine)_2(weak)"]
# yes_or_no = df["1(fine)_2(weak)_new"]

# 筛选 yes_or_no 等于 1 或 3 的数据
# filtered_indices = yes_or_no.isin([1, 3])

filtered_indices = yes_or_no == 1
filtered_euler1 = euler1[filtered_indices]
filtered_euler2 = euler2[filtered_indices]
filtered_euler3 = euler3[filtered_indices]
filtered_moduli = moduli_exp[filtered_indices]
filtered_moduli_theo = moduli_theo[filtered_indices]

filtered_A = euler_to_A(filtered_euler1, filtered_euler2, filtered_euler3)

# 生成 100 个欧拉角
num_angles = 0
epochs = 10000  #10000
learn_rate = 0.001   #0.001

# print(f"Initial parameters: a = 0.01307 , b = -0.00509, c = 0.03115")

euler_angles = generate_euler_angles(num_angles)
# print(euler_angles)
C11, C12, C44 = 152, 96.9, 32.1

C = np.array([
    [C11, C12, C12, 0, 0, 0],
    [C12, C11, C12, 0, 0, 0],
    [C12, C12, C11, 0, 0, 0],
    [0, 0, 0, C44, 0, 0],
    [0, 0, 0, 0, C44, 0],
    [0, 0, 0, 0, 0, C44]
])
# 计算S矩阵
S = inv(C)

E_generated = []
A_generated = []
for i in range(len(euler_angles)):
    E, direction = euler_to_E(euler_angles[i][0], euler_angles[i][1], euler_angles[i][2], S)
    AA = euler_to_A(euler_angles[i][0], euler_angles[i][1], euler_angles[i][2])
    E_generated.append(E)
    A_generated.append(AA)

# 定义模型
class KANModel(nn.Module):
    def __init__(self):
        super(KANModel, self).__init__()
        self.a = nn.Parameter(torch.tensor([0.01307], dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor([-0.00509], dtype=torch.float32))
        self.c = nn.Parameter(torch.tensor([0.03115], dtype=torch.float32))

    def forward(self, A):
        # 公式：1/E = a - A * (2 * (a - b) - c)
        return self.a - A * (2 * (self.a - self.b) - self.c)


# 数据准备
A_data = np.array([[x] for x in filtered_A], dtype=np.float32)  # 输入 A
E_data = np.array([[x] for x in filtered_moduli], dtype=np.float32)  # 输入 E

# 将生成的 E_generated 和 A_generated 转换为 numpy 数组
E_generated = np.array(E_generated, dtype=np.float32).reshape(-1, 1)  # 转换为列向量
A_generated = np.array(A_generated, dtype=np.float32).reshape(-1, 1)  # 转换为列向量

# 合并生成的 E_generated 和 A_generated 到现有的 E_data 和 A_data
E_data_combined = np.vstack((E_data, E_generated))
A_data_combined = np.vstack((A_data, A_generated))
# E_data_combined = E_generated
# A_data_combined = A_generated
print(len(E_data_combined))
print(len(E_data))


# 转换为 PyTorch 张量
A_tensor_combined = torch.tensor(A_data_combined, requires_grad=True)
inv_E_tensor_combined = torch.tensor(1 / E_data_combined)


# 初始化模型
model = KANModel()

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=learn_rate)

loss_history = []  # 用于存储每个 epoch 的 loss

# 训练模型
for epoch in range(epochs):
    # 前向传播
    outputs = model(A_tensor_combined)

    # 计算损失
    loss = criterion(outputs, inv_E_tensor_combined)

    loss_history.append(loss.item())

    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 输出优化后的参数
print(f'\nOptimized parameters: a={model.a.item():.4f}, b={model.b.item():.4f}, c={model.c.item():.4f}')
print("0.01307, -0.00509, 0.03115\n")

# # 测试模型
# with torch.no_grad():
#     test_A = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
#     predicted_1E = model(test_A)
#     print(f'Predicted 1/E values: {predicted_1E.numpy()}')


a = model.a.item()
b = model.b.item()
c = model.c.item()

# 求解 z
zz = 1 / c

# 初始猜测值
initial_guess = [152, 96.9]

# 求解 x 和 y
xx, yy = fsolve(equations, initial_guess)

# 输出结果
print(f"计算结果: C11 = {xx:.4f}, C12 = {yy:.4f}, C44 = {zz:.4f}")
print("C11, C12, C44 = 152, 96.9, 32.1")
print(f"{xx:.4f}, {yy:.4f}, {zz:.4f}")

print("E iso: ", calc_Eiso_from_C(xx,yy,zz))



# # 将 epochs 转换为 10 的指数形式
# epochs_exponent = np.log10(np.arange(1, epochs + 1))  # 计算对数
#
# # 绘制图形
# plt.figure(figsize=(8, 6))
# plt.plot(epochs_exponent, loss_history, label='Training Loss', color='black', linewidth = 2)
# plt.xlabel('Epochs', fontsize=24, fontname='Times New Roman', weight='bold')
# plt.ylabel('Loss', fontsize=24, fontname='Times New Roman', weight='bold')
# plt.grid(True, linestyle='--', alpha=0.6)
# plt.legend(fontsize=24)
#
# plt.tick_params(axis='both', labelsize = 18)
#
# # 设置 X 轴刻度标签为 10 的指数形式
# plt.gca().set_xticks(np.arange(0, int(np.ceil(epochs_exponent[-1])) + 1))  # 设置刻度位置
# plt.gca().set_xticklabels([f'$10^{{{int(x)}}}$' for x in plt.gca().get_xticks()], fontsize=16)  # 设置刻度标签
#
# plt.margins(0.1, 0.1)
# # 调整布局
# plt.tight_layout()
#
#
# plt.show()