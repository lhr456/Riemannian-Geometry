import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
from matplotlib import cm
from matplotlib.patches import Rectangle
import seaborn as sns
import os

# 修复中文乱码问题
try:
    # Windows系统
    if os.name == 'nt':
        font_path = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑
        if os.path.exists(font_path):
            matplotlib.font_manager.fontManager.addfont(font_path)
            matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    else:
        # Linux/Mac系统
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']

    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False
    print("✓ 中文字体设置成功")
except Exception as e:
    print(f"⚠ 字体设置警告: {e}")
    print("使用默认字体")

# 设置图表样式
sns.set_style("whitegrid")

# 检查设备环境
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前时空引擎设备: {device}")


# 生成流形数据
def get_manifold_data(limit, points=40):
    """生成旋转抛物面数据: z = x² + y²"""
    x = np.linspace(-limit, limit, points)
    y = np.linspace(-limit, limit, points)
    X, Y = np.meshgrid(x, y)
    Z = X ** 2 + Y ** 2
    inputs = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=torch.float32)
    targets = torch.tensor(Z.ravel(), dtype=torch.float32).view(-1, 1)
    return X, Y, Z, inputs, targets


# 生成训练和测试数据
_, _, _, x_train, y_train = get_manifold_data(1.0, 30)
X_te, Y_te, Z_te, x_test, y_test = get_manifold_data(20, 50)

x_train, y_train = x_train.to(device), y_train.to(device)
x_test, y_test = x_test.to(device), y_test.to(device)


# 创建自定义颜色映射
def create_custom_cmap():
    colors = ["#1a237e", "#283593", "#3949ab", "#5c6bc0",
              "#7986cb", "#9fa8da", "#c5cae9", "#e8eaf6",
              "#fce4ec", "#f8bbd9", "#f48fb1", "#f06292",
              "#ec407a", "#e91e63", "#d81b60", "#c2185b"]
    return matplotlib.colors.LinearSegmentedColormap.from_list("custom_diverging", colors)


custom_cmap = create_custom_cmap()


# 1. 黎曼曲率演化块
class RiemannianCurvatureBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.evolution_operator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.manifold_norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.manifold_norm(x + self.evolution_operator(x))


# 2. 黎曼流形模型
class RiemannianManifoldModel(nn.Module):
    def __init__(self, high_dim=256):
        super().__init__()
        # 1. 流形嵌入映射
        self.manifold_embedding = nn.Linear(2, 256)

        # 2. 曲率演化层
        self.curvature_evolution = nn.Sequential(
            RiemannianCurvatureBlock(256),
            RiemannianCurvatureBlock(256),
            RiemannianCurvatureBlock(256)
        )

        # 3. 度量张量修正头
        self.metric_head = nn.Linear(256, 2)

        # 4. 全局背景度量
        self.background_metric = nn.Parameter(torch.zeros(2, 2))

    def forward(self, x):
        # 局部几何感应
        latent_geometry = self.manifold_embedding(x)
        latent_geometry = self.curvature_evolution(latent_geometry)

        # 核心逻辑：计算测地线场
        local_metric_correction = self.metric_head(latent_geometry) * torch.abs(x)
        background_flow = x @ self.background_metric
        geodesic_field = local_metric_correction + background_flow

        # 标量势投影
        scalar_potential = torch.sum(geodesic_field * x, dim=1, keepdim=True)
        return scalar_potential


# 3. 标准欧几里得MLP
class EuclideanMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# 4. 增强的训练引擎（记录训练过程）
def train_engine_with_tracking(model, x_train, y_train, x_val, y_val, epochs=2001, lr=0.001):
    """训练模型并记录训练过程"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses = []
    val_losses = []

    print(f"\n正在训练 {model.__class__.__name__}...")

    for epoch in range(epochs):
        # 训练
        model.train()
        optimizer.zero_grad()
        pred_train = model(x_train)
        loss = torch.nn.functional.mse_loss(pred_train, y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # 验证
        model.eval()
        with torch.no_grad():
            pred_val = model(x_val)
            val_loss = torch.nn.functional.mse_loss(pred_val, y_val)

        train_losses.append(loss.item())
        val_losses.append(val_loss.item())

        if epoch % 500 == 0 or epoch == epochs - 1:
            print(f"周期 {epoch:5d} | 训练损失: {loss.item():.6e} | 验证损失: {val_loss.item():.6e}")

    return model, train_losses, val_losses


# 5. 外推能力可视化函数
def visualize_extrapolation_comparison(X, Y, Z_true, Z_riemann, Z_mlp, train_region=1.0):
    """可视化外推能力对比"""
    fig = plt.figure(figsize=(20, 12))

    # 1. 3D预测曲面对比
    ax1 = fig.add_subplot(231, projection='3d')

    # 绘制黎曼模型预测曲面
    surf1 = ax1.plot_surface(X, Y, Z_riemann, cmap='viridis', alpha=0.8,
                             linewidth=0.2, antialiased=True, rstride=1, cstride=1)

    # 标记训练区域边界
    x_border = np.array([-train_region, train_region, train_region, -train_region, -train_region])
    y_border = np.array([-train_region, -train_region, train_region, train_region, -train_region])
    z_max = Z_true.max()
    z_border = np.array([z_max, z_max, z_max, z_max, z_max]) * 1.1

    # 绘制训练区域边界框
    ax1.plot(x_border, y_border, z_border, 'r-', linewidth=3, label='训练区域边界')

    ax1.set_title("黎曼流形引擎预测", fontsize=12, fontweight='bold', pad=15)
    ax1.set_xlabel("X", labelpad=10)
    ax1.set_ylabel("Y", labelpad=10)
    ax1.set_zlabel("Z", labelpad=10)
    ax1.view_init(elev=25, azim=135)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5, pad=0.1)
    ax1.legend()

    # 2. MLP模型预测曲面
    ax2 = fig.add_subplot(232, projection='3d')
    surf2 = ax2.plot_surface(X, Y, Z_mlp, cmap='plasma', alpha=0.8,
                             linewidth=0.2, antialiased=True, rstride=1, cstride=1)

    # 标记训练区域边界
    ax2.plot(x_border, y_border, z_border, 'r-', linewidth=3, label='训练区域边界')

    ax2.set_title("标准欧几里得MLP预测", fontsize=12, fontweight='bold', pad=15)
    ax2.set_xlabel("X", labelpad=10)
    ax2.set_ylabel("Y", labelpad=10)
    ax2.set_zlabel("Z", labelpad=10)
    ax2.view_init(elev=25, azim=135)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5, pad=0.1)
    ax2.legend()

    # 3. 真实曲面
    ax3 = fig.add_subplot(233, projection='3d')
    surf3 = ax3.plot_surface(X, Y, Z_true, cmap='coolwarm', alpha=0.8,
                             linewidth=0.2, antialiased=True, rstride=1, cstride=1)

    # 标记训练区域边界
    ax3.plot(x_border, y_border, z_border, 'r-', linewidth=3, label='训练区域边界')

    ax3.set_title("真实曲面 (x² + y²)", fontsize=12, fontweight='bold', pad=15)
    ax3.set_xlabel("X", labelpad=10)
    ax3.set_ylabel("Y", labelpad=10)
    ax3.set_zlabel("Z", labelpad=10)
    ax3.view_init(elev=25, azim=135)
    fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5, pad=0.1)
    ax3.legend()

    # 4. 误差对比热图 (黎曼模型)
    error_riemann = np.abs(Z_riemann - Z_true)
    error_mlp = np.abs(Z_mlp - Z_true)

    vmax = max(np.max(error_riemann), np.max(error_mlp))

    ax4 = fig.add_subplot(234)
    im1 = ax4.imshow(error_riemann, extent=[-20, 20, -20, 20],
                     origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=vmax)

    # 标记训练区域
    train_patch = Rectangle((-train_region, -train_region), 2 * train_region, 2 * train_region,
                            fill=False, edgecolor='green', linewidth=3, linestyle='-',
                            label='训练区域')
    ax4.add_patch(train_patch)

    # 标记外推区域
    extrapolation_patch = Rectangle((-20, -20), 40, 40,
                                    fill=False, edgecolor='red', linewidth=2, linestyle='--',
                                    label='外推区域')
    ax4.add_patch(extrapolation_patch)

    ax4.set_title("黎曼模型误差分布", fontsize=12, fontweight='bold')
    ax4.set_xlabel("X")
    ax4.set_ylabel("Y")
    fig.colorbar(im1, ax=ax4, label='绝对误差')
    ax4.legend()

    # 5. 误差对比热图 (MLP模型)
    ax5 = fig.add_subplot(235)
    im2 = ax5.imshow(error_mlp, extent=[-20, 20, -20, 20],
                     origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=vmax)

    # 标记训练区域
    train_patch2 = Rectangle((-train_region, -train_region), 2 * train_region, 2 * train_region,
                             fill=False, edgecolor='green', linewidth=3, linestyle='-',
                             label='训练区域')
    ax5.add_patch(train_patch2)

    # 标记外推区域
    extrapolation_patch2 = Rectangle((-20, -20), 40, 40,
                                     fill=False, edgecolor='red', linewidth=2, linestyle='--',
                                     label='外推区域')
    ax5.add_patch(extrapolation_patch2)

    ax5.set_title("MLP模型误差分布", fontsize=12, fontweight='bold')
    ax5.set_xlabel("X")
    ax5.set_ylabel("Y")
    fig.colorbar(im2, ax=ax5, label='绝对误差')
    ax5.legend()

    # 6. 外推性能对比图
    ax6 = fig.add_subplot(236)

    # 计算不同半径区域的误差
    radii = np.sqrt(X ** 2 + Y ** 2)
    radius_bins = [0, 1, 5, 10, 15, 20]  # 半径分箱
    riemann_errors_by_radius = []
    mlp_errors_by_radius = []

    for i in range(len(radius_bins) - 1):
        mask = (radii >= radius_bins[i]) & (radii < radius_bins[i + 1])
        if np.any(mask):
            riemann_errors_by_radius.append(np.mean(error_riemann[mask]))
            mlp_errors_by_radius.append(np.mean(error_mlp[mask]))
        else:
            riemann_errors_by_radius.append(0)
            mlp_errors_by_radius.append(0)

    x_pos = np.arange(len(radius_bins) - 1)
    width = 0.35

    ax6.bar(x_pos - width / 2, riemann_errors_by_radius, width,
            label='黎曼模型', color='green', alpha=0.7)
    ax6.bar(x_pos + width / 2, mlp_errors_by_radius, width,
            label='MLP模型', color='red', alpha=0.7)

    ax6.set_xlabel('距离原点半径', fontsize=12)
    ax6.set_ylabel('平均绝对误差', fontsize=12)
    ax6.set_title('不同半径区域的误差对比', fontsize=12, fontweight='bold')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels([f'{radius_bins[i]}-{radius_bins[i + 1]}' for i in range(len(radius_bins) - 1)])
    ax6.grid(True, alpha=0.3, axis='y')
    ax6.legend()

    plt.suptitle("黎曼流形引擎 vs 标准欧几里得MLP - 外推能力深度对比",
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    return fig


# 6. 截面外推对比
def visualize_section_extrapolation(Z_true, Z_riemann, Z_mlp, train_region=1.0):
    """可视化截面外推对比"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 获取截面数据
    center_idx = Z_true.shape[0] // 2

    # X轴截面 (Y=0)
    x_line = np.linspace(-20, 20, 50)
    y_true_x = Z_true[center_idx, :]
    y_riemann_x = Z_riemann[center_idx, :]
    y_mlp_x = Z_mlp[center_idx, :]

    ax1 = axes[0]
    ax1.plot(x_line, y_true_x, 'k-', linewidth=3, label='真实曲面', alpha=0.9)
    ax1.plot(x_line, y_riemann_x, 'g-', linewidth=2, label='黎曼模型', alpha=0.8)
    ax1.plot(x_line, y_mlp_x, 'r--', linewidth=2, label='MLP模型', alpha=0.8)

    # 标记训练区域
    ax1.axvspan(-train_region, train_region, alpha=0.2, color='green', label='训练区域')
    ax1.axvline(x=-train_region, color='green', linestyle='--', alpha=0.5)
    ax1.axvline(x=train_region, color='green', linestyle='--', alpha=0.5)

    ax1.set_xlabel("X (Y=0)", fontsize=12)
    ax1.set_ylabel("Z", fontsize=12)
    ax1.set_title("X轴截面 (Y=0)", fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Y轴截面 (X=0)
    y_line = np.linspace(-20, 20, 50)
    y_true_y = Z_true[:, center_idx]
    y_riemann_y = Z_riemann[:, center_idx]
    y_mlp_y = Z_mlp[:, center_idx]

    ax2 = axes[1]
    ax2.plot(y_line, y_true_y, 'k-', linewidth=3, label='真实曲面', alpha=0.9)
    ax2.plot(y_line, y_riemann_y, 'g-', linewidth=2, label='黎曼模型', alpha=0.8)
    ax2.plot(y_line, y_mlp_y, 'r--', linewidth=2, label='MLP模型', alpha=0.8)

    # 标记训练区域
    ax2.axvspan(-train_region, train_region, alpha=0.2, color='green', label='训练区域')
    ax2.axvline(x=-train_region, color='green', linestyle='--', alpha=0.5)
    ax2.axvline(x=train_region, color='green', linestyle='--', alpha=0.5)

    ax2.set_xlabel("Y (X=0)", fontsize=12)
    ax2.set_ylabel("Z", fontsize=12)
    ax2.set_title("Y轴截面 (X=0)", fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 对角线截面 (X=Y)
    diag_idx = np.arange(50)
    y_true_diag = Z_true[diag_idx, diag_idx]
    y_riemann_diag = Z_riemann[diag_idx, diag_idx]
    y_mlp_diag = Z_mlp[diag_idx, diag_idx]
    diag_line = np.linspace(-20 * np.sqrt(2), 20 * np.sqrt(2), 50) / np.sqrt(2)

    ax3 = axes[2]
    ax3.plot(diag_line, y_true_diag, 'k-', linewidth=3, label='真实曲面', alpha=0.9)
    ax3.plot(diag_line, y_riemann_diag, 'g-', linewidth=2, label='黎曼模型', alpha=0.8)
    ax3.plot(diag_line, y_mlp_diag, 'r--', linewidth=2, label='MLP模型', alpha=0.8)

    # 标记训练区域
    train_diag = train_region * np.sqrt(2)
    ax3.axvspan(-train_diag, train_diag, alpha=0.2, color='green', label='训练区域')
    ax3.axvline(x=-train_diag, color='green', linestyle='--', alpha=0.5)
    ax3.axvline(x=train_diag, color='green', linestyle='--', alpha=0.5)

    ax3.set_xlabel("对角线距离", fontsize=12)
    ax3.set_ylabel("Z", fontsize=12)
    ax3.set_title("对角线截面 (X=Y)", fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    plt.suptitle('不同截面方向的外推对比', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    return fig


# 7. 简化版外推误差分析
def visualize_extrapolation_analysis(Z_true, Z_riemann, Z_mlp, train_region=1.0):
    """简化版外推误差分析"""
    error_riemann = np.abs(Z_riemann.ravel() - Z_true.ravel())
    error_mlp = np.abs(Z_mlp.ravel() - Z_true.ravel())

    # 划分训练区域和外推区域
    train_mask = (X_te.ravel() >= -train_region) & (X_te.ravel() <= train_region) & \
                 (Y_te.ravel() >= -train_region) & (Y_te.ravel() <= train_region)
    extrapolation_mask = ~train_mask

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 误差分布直方图
    ax1 = axes[0, 0]
    ax1.hist(error_riemann, bins=50, alpha=0.7, color='green',
             edgecolor='darkgreen', density=True, label='黎曼模型')
    ax1.hist(error_mlp, bins=50, alpha=0.5, color='red',
             edgecolor='darkred', density=True, label='MLP模型')
    ax1.set_xlabel('绝对误差', fontsize=12)
    ax1.set_ylabel('概率密度', fontsize=12)
    ax1.set_title('误差分布直方图', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. 训练区与外推区误差对比
    ax2 = axes[0, 1]

    train_errors_riemann = error_riemann[train_mask]
    extrapolation_errors_riemann = error_riemann[extrapolation_mask]
    train_errors_mlp = error_mlp[train_mask]
    extrapolation_errors_mlp = error_mlp[extrapolation_mask]

    bar_data = [
        np.mean(train_errors_riemann),
        np.mean(extrapolation_errors_riemann),
        np.mean(train_errors_mlp),
        np.mean(extrapolation_errors_mlp)
    ]

    bar_labels = ['黎曼\n(训练区)', '黎曼\n(外推区)', 'MLP\n(训练区)', 'MLP\n(外推区)']
    colors = ['lightgreen', 'green', 'lightcoral', 'red']

    bars = ax2.bar(bar_labels, bar_data, color=colors, alpha=0.8)
    ax2.set_ylabel('平均绝对误差', fontsize=12)
    ax2.set_title('训练区与外推区误差对比', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    # 在柱状图上添加数值
    for bar, value in zip(bars, bar_data):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                 f'{value:.2f}', ha='center', va='bottom', fontsize=10)

    # 3. 误差与距离的关系
    ax3 = axes[1, 0]

    distances = np.sqrt(X_te.ravel() ** 2 + Y_te.ravel() ** 2)

    # 对距离进行分箱
    distance_bins = np.linspace(0, 20, 11)
    riemann_mean_errors = []
    mlp_mean_errors = []
    bin_centers = []

    for i in range(len(distance_bins) - 1):
        bin_mask = (distances >= distance_bins[i]) & (distances < distance_bins[i + 1])
        if np.sum(bin_mask) > 0:
            bin_centers.append((distance_bins[i] + distance_bins[i + 1]) / 2)
            riemann_mean_errors.append(np.mean(error_riemann[bin_mask]))
            mlp_mean_errors.append(np.mean(error_mlp[bin_mask]))

    ax3.plot(bin_centers, riemann_mean_errors, 'g-', linewidth=2, label='黎曼模型', marker='o')
    ax3.plot(bin_centers, mlp_mean_errors, 'r-', linewidth=2, label='MLP模型', marker='s')

    # 标记训练区域边界
    ax3.axvline(x=train_region, color='blue', linestyle='--', linewidth=2, alpha=0.7, label='训练区域边界')
    ax3.fill_betweenx([0, max(max(riemann_mean_errors), max(mlp_mean_errors))],
                      0, train_region, alpha=0.2, color='green', label='训练区域')

    ax3.set_xlabel('距离原点距离', fontsize=12)
    ax3.set_ylabel('平均绝对误差', fontsize=12)
    ax3.set_title('误差随距离变化趋势', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # 4. 外推性能统计
    ax4 = axes[1, 1]
    ax4.axis('off')

    # 计算统计信息
    train_mse_riemann = np.mean(train_errors_riemann ** 2)
    extrapolation_mse_riemann = np.mean(extrapolation_errors_riemann ** 2)
    train_mse_mlp = np.mean(train_errors_mlp ** 2)
    extrapolation_mse_mlp = np.mean(extrapolation_errors_mlp ** 2)

    # 外推倍数
    extrapolation_ratio_riemann = extrapolation_mse_riemann / train_mse_riemann if train_mse_riemann > 0 else float(
        'inf')
    extrapolation_ratio_mlp = extrapolation_mse_mlp / train_mse_mlp if train_mse_mlp > 0 else float('inf')

    # 外推优势
    extrapolation_advantage = extrapolation_ratio_mlp / extrapolation_ratio_riemann if extrapolation_ratio_riemann > 0 else float(
        'inf')

    stats_text = f"""
    外推性能统计

    黎曼流形模型:
    --------------------
    训练区 MSE: {train_mse_riemann:.6f}
    外推区 MSE: {extrapolation_mse_riemann:.6f}
    外推倍数: {extrapolation_ratio_riemann:.2f}X

    标准MLP模型:
    --------------------
    训练区 MSE: {train_mse_mlp:.6f}
    外推区 MSE: {extrapolation_mse_mlp:.6f}
    外推倍数: {extrapolation_ratio_mlp:.2f}X

    对比分析:
    --------------------
    黎曼模型外推优势: {extrapolation_advantage:.2f}X
    外推误差降低: {((extrapolation_mse_mlp - extrapolation_mse_riemann) / extrapolation_mse_mlp * 100):.1f}%
    """

    ax4.text(0.1, 0.5, stats_text, fontsize=11, fontfamily='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax4.set_title('外推性能统计', fontsize=14, fontweight='bold', y=0.95)

    plt.suptitle('模型外推能力深度分析', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    return fig


# 8. 主执行函数
def main():
    """主执行函数"""
    print("=" * 60)
    print("黎曼流形模型 vs 标准欧几里得MLP - 外推能力深度分析")
    print("=" * 60)

    # 生成验证数据
    _, _, _, x_val, y_val = get_manifold_data(1.0, 20)
    x_val, y_val = x_val.to(device), y_val.to(device)

    # 创建模型
    print("\n1. 初始化模型...")
    riemannian_engine = RiemannianManifoldModel().to(device)
    euclidean_mlp = EuclideanMLP().to(device)

    # 训练模型
    print("\n2. 训练黎曼流形模型...")
    riemannian_engine, train_loss_riemann, val_loss_riemann = train_engine_with_tracking(
        riemannian_engine, x_train, y_train, x_val, y_val, epochs=2001
    )

    print("\n3. 训练标准MLP模型...")
    euclidean_mlp, train_loss_mlp, val_loss_mlp = train_engine_with_tracking(
        euclidean_mlp, x_train, y_train, x_val, y_val, epochs=2001
    )

    # 评估模型
    print("\n4. 评估模型性能...")
    with torch.no_grad():
        # 训练集预测
        riemann_train_pred = riemannian_engine(x_train).cpu().numpy()
        mlp_train_pred = euclidean_mlp(x_train).cpu().numpy()

        # 测试集预测
        riemann_test_pred = riemannian_engine(x_test).cpu().numpy().reshape(50, 50)
        mlp_test_pred = euclidean_mlp(x_test).cpu().numpy().reshape(50, 50)

    # 计算性能指标
    error_riemann = np.abs(riemann_test_pred.ravel() - Z_te.ravel())
    error_mlp = np.abs(mlp_test_pred.ravel() - Z_te.ravel())

    # 计算训练区域和外推区域的误差
    train_mask = (X_te.ravel() >= -1.0) & (X_te.ravel() <= 1.0) & \
                 (Y_te.ravel() >= -1.0) & (Y_te.ravel() <= 1.0)
    extrapolation_mask = ~train_mask

    train_mse_riemann = np.mean(error_riemann[train_mask] ** 2)
    extrapolation_mse_riemann = np.mean(error_riemann[extrapolation_mask] ** 2)
    train_mse_mlp = np.mean(error_mlp[train_mask] ** 2)
    extrapolation_mse_mlp = np.mean(error_mlp[extrapolation_mask] ** 2)

    # 计算整体MSE
    mse_riemann = np.mean(error_riemann ** 2)
    mse_mlp = np.mean(error_mlp ** 2)

    # 计算R²
    y_true_mean = np.mean(Z_te.ravel())
    ss_total = np.sum((Z_te.ravel() - y_true_mean) ** 2)
    ss_res_riemann = np.sum(error_riemann ** 2)
    ss_res_mlp = np.sum(error_mlp ** 2)

    r2_riemann = 1 - (ss_res_riemann / ss_total)
    r2_mlp = 1 - (ss_res_mlp / ss_total)

    # 打印性能指标
    print("\n" + "=" * 60)
    print("外推性能指标对比")
    print("=" * 60)
    print(f"{'指标':<20} {'黎曼流形模型':<25} {'标准MLP':<20}")
    print("-" * 60)
    print(f"{'整体MSE':<20} {mse_riemann:<25.6f} {mse_mlp:<20.6f}")
    print(f"{'训练区MSE':<20} {train_mse_riemann:<25.6f} {train_mse_mlp:<20.6f}")
    print(f"{'外推区MSE':<20} {extrapolation_mse_riemann:<25.6f} {extrapolation_mse_mlp:<20.6f}")
    print(
        f"{'外推/训练比':<20} {extrapolation_mse_riemann / train_mse_riemann:<25.2f} {extrapolation_mse_mlp / train_mse_mlp:<20.2f}")
    print(f"{'R²决定系数':<20} {r2_riemann:<25.6f} {r2_mlp:<20.6f}")
    print("=" * 60)

    # 生成可视化
    print("\n5. 生成外推能力可视化图表...")

    # 可视化1: 外推能力对比
    fig1 = visualize_extrapolation_comparison(X_te, Y_te, Z_te, riemann_test_pred, mlp_test_pred)
    plt.savefig('extrapolation_comparison.png', dpi=150, bbox_inches='tight')

    # 可视化2: 外推误差分析
    fig2 = visualize_extrapolation_analysis(Z_te, riemann_test_pred, mlp_test_pred)
    plt.savefig('extrapolation_analysis.png', dpi=150, bbox_inches='tight')

    # 可视化3: 截面外推对比
    fig3 = visualize_section_extrapolation(Z_te, riemann_test_pred, mlp_test_pred)
    plt.savefig('section_extrapolation.png', dpi=150, bbox_inches='tight')

    print("\n6. 可视化完成!")
    print("已保存以下外推分析图表:")
    print("  - extrapolation_comparison.png: 外推能力综合对比")
    print("  - extrapolation_analysis.png: 外推误差分析")
    print("  - section_extrapolation.png: 截面外推对比")

    plt.show()

    return {
        'riemannian_model': riemannian_engine,
        'mlp_model': euclidean_mlp,
        'riemann_train_pred': riemann_train_pred,
        'mlp_train_pred': mlp_train_pred,
        'riemann_test_pred': riemann_test_pred,
        'mlp_test_pred': mlp_test_pred
    }


# 运行主程序
if __name__ == "__main__":
    results = main()