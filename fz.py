import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. 硬件环境强制检查 (修复 CUDA 报错隐患)
# ==========================================
def get_device():
    if torch.cuda.is_available():
        # 尝试通过获取设备名来测试驱动健康度
        try:
            print(f"✅ CUDA 检测成功! 设备: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        except Exception as e:
            print(f"⚠️ CUDA 驱动异常: {e}，回退至 CPU")
    return torch.device("cpu")


device = get_device()
print(torch.cuda.is_available())
# ==========================================
# 2. 准备真实世界数据
# ==========================================
housing = fetch_california_housing()
X, y = housing.data, housing.target.reshape(-1, 1)

scaler_X = StandardScaler()
scaler_y = StandardScaler()
X = scaler_X.fit_transform(X)
y = scaler_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 确保所有数据一次性搬运到显存
X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.float32).to(device)


# ==========================================
# 3. 几何算子架构 (Jacobian Base)
# ==========================================
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.net(x))


class JacobianRegressor(nn.Module):
    def __init__(self, input_dim, high_dim=512, num_layers=4):
        super().__init__()
        # 频率感知映射 (空间编码)
        self.W_freq = nn.Parameter(torch.randn(input_dim, high_dim) * 0.5)
        self.embedding = nn.Linear(high_dim * 2, 128)
        self.res_layers = nn.Sequential(*[ResBlock(128) for _ in range(num_layers)])

        # 雅可比磁头：输出对应维度的梯度特征
        self.head = nn.Linear(128, input_dim)
        # 基准线性趋势 (全局平滑项)
        self.base_trend = nn.Parameter(torch.zeros(input_dim, input_dim))

    def forward(self, x, sample_mode=True):
        # 1. 计算局部坐标的波动相位
        phase = x @ self.W_freq
        if sample_mode:
            # 在显存上直接生成随机噪声
            phase += torch.randn_like(phase) * 0.01
        C = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)

        # 2. 深度残差学习局部流形
        feat = self.embedding(C)
        feat = self.res_layers(feat)

        # 3. 构建动态雅可比场: z = x^T * J(x)
        dynamic_grad = self.head(feat)
        # 将输入与演化矩阵结合
        total_grad = dynamic_grad + (x @ self.base_trend)

        # 4. 几何内积投影
        z = torch.sum(total_grad * x, dim=1, keepdim=True)
        return z


# ==========================================
# 4. 训练引擎
# ==========================================
model = JacobianRegressor(input_dim=8).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
criterion = nn.MSELoss()

print(f"🏠 正在调教加州房价流形 (架构深度: {4})...")
for epoch in range(5001):
    model.train()
    optimizer.zero_grad()

    # 预测并反向传播
    pred = model(X_train, sample_mode=True)
    loss = criterion(pred, y_train)
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test, sample_mode=False)
            test_loss = criterion(test_pred, y_test)
            print(f"Epoch {epoch:4d} | 训练损耗: {loss.item():.4f} | 测试 MSE: {test_loss.item():.4f}")

# ==========================================
# 5. 可视化评估
# ==========================================
model.eval()
with torch.no_grad():
    final_pred = model(X_test, sample_mode=False).cpu().numpy()
    actual = y_test.cpu().numpy()

plt.figure(figsize=(10, 6), facecolor='#121212')
ax = plt.gca()
ax.set_facecolor('#121212')
plt.scatter(actual, final_pred, alpha=0.4, color='#00ffcc', s=10, label='Predicted Samples')
plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], '--', color='white', lw=1.5,
         label='Perfect Alignment')

plt.xlabel("Actual Price (Standardized)", color='white')
plt.ylabel("Jacobian Prediction (Standardized)", color='white')
plt.tick_params(colors='white')
plt.title("California Housing: Jacobian Manifold Regression", color='white', fontsize=14)
plt.legend()
plt.grid(alpha=0.1)
plt.show()