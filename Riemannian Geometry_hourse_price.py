import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D

# --- 1. 数据生成 (训练集范围较小) ---
np.random.seed(42)
train_range = 5
X_train_raw = np.random.uniform(-train_range, train_range, (1000, 2))
y_train_raw = np.sum(X_train_raw**2, axis=1, keepdims=True)

# 标准化
scaler_X = StandardScaler().fit(X_train_raw)
scaler_y = StandardScaler().fit(y_train_raw)
X_train_tensor = torch.tensor(scaler_X.transform(X_train_raw), dtype=torch.float32)
y_train_tensor = torch.tensor(scaler_y.transform(y_train_raw), dtype=torch.float32)

# --- 2. 增强型模型定义 ---
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        # 使用更多的神经元尝试捕捉曲率
        self.net = nn.Sequential(
            nn.Linear(2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)

model = MLP()
optimizer = optim.Adam(model.parameters(), lr=0.005)
loss_fn = nn.MSELoss()

# --- 3. 快速训练 ---
epochs = 3000
for epoch in range(epochs):
    pred = model(X_train_tensor)
    loss = loss_fn(pred, y_train_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# --- 4. 外推测试与可视化 ---
model.eval()

# 创建一个更大的网格 (从 -10 到 10)
extrapolate_range = 10
x_grid = np.linspace(-extrapolate_range, extrapolate_range, 100)
y_grid = np.linspace(-extrapolate_range, extrapolate_range, 100)
X_mesh, Y_mesh = np.meshgrid(x_grid, y_grid)

# 准备测试数据
grid_points = np.c_[X_mesh.ravel(), Y_mesh.ravel()]
grid_points_scaled = scaler_X.transform(grid_points)
grid_tensor = torch.tensor(grid_points_scaled, dtype=torch.float32)

with torch.no_grad():
    Z_pred_scaled = model(grid_tensor).numpy()
    Z_mesh_pred = scaler_y.inverse_transform(Z_pred_scaled).reshape(X_mesh.shape)

# 计算真实的 Z 值用于对比
Z_mesh_true = X_mesh**2 + Y_mesh**2

# --- 绘图 ---
fig = plt.figure(figsize=(14, 6))

# 左图：模型预测（包含外推区域）
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X_mesh, Y_mesh, Z_mesh_pred, cmap='terrain', alpha=0.8)
ax1.set_title("Neural Network Prediction\n(Notice the edges!)")

# 右图：真实数学函数
ax2 = fig.add_subplot(122, projection='3d')
ax2.plot_surface(X_mesh, Y_mesh, Z_mesh_true, cmap='viridis', alpha=0.8)
ax2.set_title("True Mathematical Surface\n(Z = X^2 + Y^2)")

for ax in [ax1, ax2]:
    ax.set_zlim(0, 200) # 统一坐标轴范围观察差异
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

plt.tight_layout()
plt.show()