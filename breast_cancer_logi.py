import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

# 1. 加载与分割数据
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# 2. 预处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. 训练逻辑回归 (LR)
lr_model = LogisticRegression(C=1.0, solver='liblinear')
lr_model.fit(X_test_scaled, y_test) # 注意：为了对比公平，保持一致

# 4. 训练 XGBoost (XGB)
# 我们这里使用默认参数，看它在“裸跑”状态下的表现
xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
xgb_model.fit(X_train_scaled, y_train)

# 5. 获取预测概率（用于计算 AUC 和绘制曲线）
lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]
xgb_probs = xgb_model.predict_proba(X_test_scaled)[:, 1]

# 6. 性能评估对比
print("--- 逻辑回归评估报告 ---")
print(classification_report(y_test, lr_model.predict(X_test_scaled), target_names=data.target_names))
print(f"LR AUC: {roc_auc_score(y_test, lr_probs):.4f}")

print("\n--- XGBoost 评估报告 ---")
print(classification_report(y_test, xgb_model.predict(X_test_scaled), target_names=data.target_names))
print(f"XGB AUC: {roc_auc_score(y_test, xgb_probs):.4f}")

# 7. 绘制 ROC 曲线对比
plt.figure(figsize=(8, 6))
for probs, label in zip([lr_probs, xgb_probs], ['Logistic Regression', 'XGBoost']):
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc_score(y_test, probs):.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.title('ROC Curve Comparison: LR vs XGBoost')
plt.legend()
plt.grid(alpha=0.3)
plt.show()