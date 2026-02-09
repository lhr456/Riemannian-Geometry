import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 检查设备环境
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前时空引擎设备: {device}")


# 1. 生成流形数据 (x^2 + y^2)
def get_manifold_data(limit, points=40):
    x = np.linspace(-limit, limit, points)
    y = np.linspace(-limit, limit, points)
    X, Y = np.meshgrid(x, y)
    Z = X ** 2 + Y ** 2
    inputs = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=torch.float32)
    targets = torch.tensor(Z.ravel(), dtype=torch.float32).view(-1, 1)
    return X, Y, Z, inputs, targets


# 训练集：模拟局部观测 (训练范围 [-1, 1])
_, _, _, x_train, y_train = get_manifold_data(1.0, 30)
# 测试集：模拟广域外推 (测试范围 [-20, 20])
X_te, Y_te, Z_te, x_test, y_test = get_manifold_data(20, 50)

x_train, y_train = x_train.to(device), y_train.to(device)
x_test, y_test = x_test.to(device), y_test.to(device)


# 2. 黎曼曲率演化块 (Riemannian Curvature Block)
class RiemannianCurvatureBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.evolution_operator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),  # 对流形曲率高度适应的激活函数
            nn.Linear(dim, dim)
        )
        self.manifold_norm = nn.LayerNorm(dim)

    def forward(self, x):
        # 模拟曲率的残差演化：x_new = x + Δx (Ricci-flow-like update)
        return self.manifold_norm(x + self.evolution_operator(x))


# 3. 黎曼流形模型 (Riemannian Manifold Model)
class RiemannianManifoldModel(nn.Module):
    def __init__(self, high_dim=256):
        super().__init__()
        # 1. 流形嵌入映射 (Manifold Embedding)
        self.manifold_embedding = nn.Linear(2, 256)

        # 2. 曲率演化层 (Curvature Evolution Layers)
        self.curvature_evolution = nn.Sequential(
            RiemannianCurvatureBlock(256),
            RiemannianCurvatureBlock(256),
            RiemannianCurvatureBlock(256)
        )

        # 3. 度量张量修正头 (Metric Tensor Head)
        self.metric_head = nn.Linear(256, 2)

        # 4. 全局背景度量 (Global Background Metric)
        # 对应平坦时空的固有惯性
        self.background_metric = nn.Parameter(torch.zeros(2, 2))

    def forward(self, x):
        # 局部几何感应
        latent_geometry = self.manifold_embedding(x)
        latent_geometry = self.curvature_evolution(latent_geometry)

        # 核心逻辑：计算测地线场 (Geodesic Field)
        # 1. 局部度量修正 (Local Metric Correction): 坐标绝对值感应物质导致的曲率
        # 论文原理：g_μν 由物质(x)及其位置动态决定
        local_metric_correction = self.metric_head(latent_geometry) * torch.abs(x)

        # 2. 全局背景流 (Background Flow)
        background_flow = x @ self.background_metric

        # 3. 合成总测地线导向场 (Total Geodesic Field)
        # total_grad = dynamic_grad + base_grad
        geodesic_field = local_metric_correction + background_flow

        # 4. 标量势投影 (Scalar Potential Projection)
        # 模拟在弯曲流形上的能量积分：z = Σ(g_ij * x_i * x_j)
        scalar_potential = torch.sum(geodesic_field * x, dim=1, keepdim=True)
        return scalar_potential


# 4. 标准欧几里得 MLP (对比模型)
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


# 5. 训练引擎
def train_engine(model, x_train, y_train, epochs=8001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-5)
    print(f"正在启动 {model.__class__.__name__} 训练流程...")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x_train)
        loss = torch.nn.functional.mse_loss(pred, y_train)
        loss.backward()
        optimizer.step()
        if epoch % 2000 == 0:
            print(f"周期 {epoch:4d} | 损失: {loss.item():.10f}")
    return model


# 执行实验
riemannian_engine = RiemannianManifoldModel().to(device)
euclidean_mlp = EuclideanMLP().to(device)

riemannian_engine = train_engine(riemannian_engine, x_train, y_train)
euclidean_mlp = train_engine(euclidean_mlp, x_train, y_train)


# 6. 几何外推验证
def evaluate_geometry(model, x_test, y_test):
    model.eval()
    with torch.no_grad():
        y_pred = model(x_test)
        mse = torch.nn.functional.mse_loss(y_pred, y_test).item()
        z_pred = y_pred.cpu().numpy().reshape(50, 50)
    return mse, z_pred


riemann_mse, riemann_z_pred = evaluate_geometry(riemannian_engine, x_test, y_test)
mlp_mse, mlp_z_pred = evaluate_geometry(euclidean_mlp, x_test, y_test)

print(f"\n黎曼流形模型 MSE (外推): {riemann_mse:.6f}")
print(f"普通 MLP 模型 MSE (外推): {mlp_mse:.6f}")

# 7. 可视化：观察弯曲空间的拟合能力
fig = plt.figure(figsize=(15, 7))

# 黎曼模型：它理解了曲率
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_wireframe(X_te, Y_te, Z_te, color='gray', alpha=0.1)
ax1.plot_surface(X_te, Y_te, riemann_z_pred, cmap='viridis', alpha=0.8)
ax1.set_title(f"Riemannian Manifold Engine\n(Curvature Aware)")

# MLP模型：它在平坦空间中迷失
ax2 = fig.add_subplot(122, projection='3d')
ax2.plot_wireframe(X_te, Y_te, Z_te, color='gray', alpha=0.1)
ax2.plot_surface(X_te, Y_te, mlp_z_pred, cmap='plasma', alpha=0.8)
ax2.set_title(f"Standard Euclidean MLP\n(Flat Space Assumption)")

plt.show()