import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib as mpl

# 设置全局参数
mpl.rcParams['figure.dpi'] = 150
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['font.family'] = 'Times New Roman'

# 读取数据
df = pd.read_csv('E:/博士/小论文/VNbZrTi弹性模量/Figures/data/merged_alloy_data_with_elastic_properties.csv')

# 计算衍生参数
df["C12_C44_over_E"] = (df["C12"] - df["C44"]) / df["E"]

# 定义需要特别突出的合金
highlight_alloys = ['HEA-O(OPT)', 'HEA(DFT)']
highlight_markers = ['*', 'X']
highlight_sizes = [200, 200]
highlight_edgecolors = ['k', 'k']
highlight_edgewidths = [1.0, 1.0]

# 按延展性从大到小排序数据
df = df.sort_values('ductility', ascending=False)

def get_color(ductility):
    if ductility < 5:
        return 'crimson'
    elif ductility < 10:
        return 'orange'
    else:
        return 'forestgreen'

# 创建2行2列的图形布局
fig = plt.figure(figsize=(10, 8))

# 创建子图：第一行两个，第二行第一个
ax1 = plt.subplot(2, 2, 1)  # 第一行第一列：G/B vs (C12-C44)/E
ax2 = plt.subplot(2, 2, 2)  # 第一行第二列：VEC vs Elongation
ax3 = plt.subplot(2, 2, 3)  # 第二行第一列：Poisson Ratio vs Elongation
# ax4 = plt.subplot(2, 2, 4)  # 第二行第一列：Poisson Ratio vs Elongation

# 定义子图参数
subplot_params = [
    {'ax': ax3, 'x': 'G/B', 'y': 'C12_C44_over_E', 'xlabel': 'G/B', 'ylabel': '(C₁₂–C₄₄)/E'},
    {'ax': ax1, 'x': 'C12_C44_over_E', 'y': 'ductility', 'xlabel': '(C₁₂–C₄₄)/E', 'ylabel': 'Elongation (%)'},
    {'ax': ax2, 'x': 'G/B', 'y': 'ductility', 'xlabel': 'G/B', 'ylabel': 'Elongation (%)'},
    # {'ax': ax4, 'x': 'A', 'y': 'ductility', 'xlabel': 'A', 'ylabel': 'Elongation (%)'}
]

# 绘制所有点
for i, row in df.iterrows():
    color = get_color(row['ductility'])

    if row['alloy'] in highlight_alloys:
        idx = highlight_alloys.index(row['alloy'])
        marker = highlight_markers[idx]
        size = highlight_sizes[idx]
        edgecolor = highlight_edgecolors[idx]
        edgewidth = highlight_edgewidths[idx]
        alpha = 1.0
    else:
        marker = 'o'
        size = 100
        edgecolor = color
        edgewidth = 0.8
        alpha = 0.8

    for params in subplot_params:
        params['ax'].scatter(
            row[params['x']],
            row[params['y']],
            marker=marker,
            s=size,
            color=color,
            edgecolors=edgecolor,
            linewidths=edgewidth,
            alpha=alpha
        )

# 添加参考线
# ax1.axvline(x=0.57, color='red', linestyle='--', linewidth=1, alpha=0.7)
# ax1.axhline(y=0.00, color='red', linestyle='--', linewidth=1, alpha=0.7)
# ax2.axvline(x=4.4, color='red', linestyle='--', linewidth=1, alpha=0.7)
# ax2.axvline(x=4.6, color='red', linestyle='--', linewidth=1, alpha=0.7)

# 设置坐标轴标签和样式
for params in subplot_params:
    ax = params['ax']
    ax.set_xlabel(params['xlabel'], fontsize=12, weight='bold')
    ax.set_ylabel(params['ylabel'], fontsize=12, weight='bold')
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.grid(False)

# 调整子图间距和布局
plt.subplots_adjust(wspace=0.3, hspace=0.2)  # 调整水平和垂直间距

# plt.tight_layout()
plt.show()