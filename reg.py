import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression

# 1. 准备模拟数据
# X: 学习时间, y: 0表示不通过, 1表示通过
X = np.array([1, 2, 3, 4, 6, 7, 8, 9]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# 2. 训练模型
lin_reg = LinearRegression().fit(X, y)
log_reg = LogisticRegression().fit(X, y)

# 3. 准备绘图用的测试点
X_test = np.linspace(0, 10, 100).reshape(-1, 1)
y_lin_pred = lin_reg.predict(X_test)
y_log_prob = log_reg.predict_proba(X_test)[:, 1] # 获取预测为1的概率

# 4. 绘图
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='black', label='Original Data (0=Fail, 1=Pass)')

# 绘制线性回归线
plt.plot(X_test, y_lin_pred, color='red', linestyle='--', label='Linear Regression')

# 绘制逻辑回归曲线 (Sigmoid)
plt.plot(X_test, y_log_prob, color='blue', linewidth=2, label='Logistic Regression (Sigmoid)')

# 添加辅助线
plt.axhline(0.5, color='gray', linestyle=':', label='Threshold (0.5)')
plt.title('Linear Regression vs Logistic Regression')
plt.xlabel('Hours Studied')
plt.ylabel('Outcome / Probability')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()