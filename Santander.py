import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# 注意：由于这个数据集较大且通常需要从 Kaggle 下载，
# 我们这里使用 fetch_openml 获取一个类似难度的金融违约数据集 (ID 4135)
print("正在下载复杂金融数据集 (Credit Card Clients)...")
from sklearn.datasets import fetch_openml
data = fetch_openml(data_id=1597, as_frame=True, parser='auto') # Credit Card Default
X = data.data
y = data.target.astype(int)

# 1. 划分数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 逻辑回归：必须标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000, class_weight='balanced')
lr.fit(X_train_scaled, y_train)
lr_probs = lr.predict_proba(X_test_scaled)[:, 1]

# 3. XGBoost：调优以展示威力
# 我们模拟几个关键的调优方向
xgb = XGBClassifier(
    n_estimators=500, 
    max_depth=6, 
    learning_rate=0.05, 
    subsample=0.8, 
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='auc',
    scale_pos_weight=len(y[y==0])/len(y[y==1]) # 处理不平衡数据
)
xgb.fit(X_train, y_train) # 树模型不需要强制标准化
xgb_probs = xgb.predict_proba(X_test)[:, 1]

# 4. 结果对比
print(f"\n--- 性能对决 ---")
print(f"逻辑回归 AUC: {roc_auc_score(y_test, lr_probs):.4f}")
print(f"XGBoost  AUC: {roc_auc_score(y_test, xgb_probs):.4f}")

# 5. 可视化
plt.figure(figsize=(8, 6))
for probs, label in [(lr_probs, 'Logistic Regression'), (xgb_probs, 'XGBoost')]:
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc_score(y_test, probs):.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('Why XGBoost wins in complex datasets')
plt.legend()
plt.show()