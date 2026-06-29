import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import inv

import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 150  # 设置全局DPI为100

plt.rcParams['xtick.direction'] = 'in'#将x周的刻度线方向设置向内
plt.rcParams['ytick.direction'] = 'in'#将y轴的刻度方向设置向内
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

    print(Emin, Emax)

    return E, A, Emin, Emax

def SphPlt(X, Y, Z, V, Vmin, Vmax):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    V_normalized = (V - np.min(V)) / (np.max(V) - np.min(V))

    surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.jet(V_normalized), linewidth=0, antialiased=False, cmap="jet")
    ax.set_xlabel('[100]',fontsize=14, weight='bold', labelpad=0)
    ax.set_ylabel('[010]',fontsize=14, weight='bold', labelpad=0)
    ax.set_zlabel('[001]',fontsize=14, weight='bold', labelpad=0)

    # 使XYZ轴范围一致
    max_range = np.max([np.ptp(X), np.ptp(Y), np.ptp(Z)])  # 获取XYZ轴的最大范围
    mid_x = (np.max(X) + np.min(X)) * 0.5
    mid_y = (np.max(Y) + np.min(Y)) * 0.5
    mid_z = (np.max(Z) + np.min(Z)) * 0.5
    ax.set_xlim(mid_x - max_range / 2, mid_x + max_range / 2)
    ax.set_ylim(mid_y - max_range / 2, mid_y + max_range / 2)
    ax.set_zlim(mid_z - max_range / 2, mid_z + max_range / 2)

    # 设置XYZ轴的比例尺一致
    ax.set_box_aspect([1, 1, 1])  # 使XYZ轴的比例尺一致

    # 添加颜色条
    cbar = fig.colorbar(surf, ax=ax, pad = 0.1)
    # 设置颜色条范围为V的最大值和最小值
    # cbar.mappable.set_clim(vmin=74, vmax=94)
    cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    cbar.set_ticklabels([70, 71, 72, 73, 74, 75], fontsize=14)
    # cbar.set_ticklabels([76, 78.5, 81, 83.5, 86, 88.5], fontsize=14)
    # cbar.set_ticklabels([74, 78, 82, 86, 90, 94], fontsize=14)

    cbar.set_label('Elastic Modulus (GPa)', fontsize=16, weight='bold')  # 设置标签字体大小和粗细



    # 使刻度文字离坐标轴更近
    ax.tick_params(axis='x', pad=1)  # 调整X轴刻度文字的间距
    ax.tick_params(axis='y', pad=1)  # 调整Y轴刻度文字的间距
    ax.tick_params(axis='z', pad=1)  # 调整Z轴刻度文字的间距

    # plt.colorbar(surf, ax=ax, label='GPa')
    plt.show()


def main():
    # 设置C矩阵（立方晶系示例）
    C11, C12, C44 = 150, 96.2, 25.4
    Name = 'TiNbVZr'

    # C11, C12, C44 = 152, 96.9, 32.1
    # Name = 'TiNbVZrO'
    # C11, C12, C44 = 175.2, 122.8, 33.5
    # Name = 'TiNbVZrO-opt'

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

    # 生成球坐标网格
    theta, phi = np.meshgrid(np.linspace(0, np.pi, 100), np.linspace(0, 2 * np.pi, 100))
    L1 = np.sin(theta) * np.cos(phi)
    L2 = np.sin(theta) * np.sin(phi)
    L3 = np.cos(theta)

    # 计算弹性模量
    V, A, Vmin, Vmax = getE(S, L1, L2, L3)

    # 转换为直角坐标
    X = V * L1
    Y = V * L2
    Z = V * L3

    # 绘图
    SphPlt(X, Y, Z, V, Vmin, Vmax)

if __name__ == "__main__":
    main()