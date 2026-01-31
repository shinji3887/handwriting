import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# 1. 加载指定的 OpenML 数据集
print("正在从 OpenML 加载 GMSC 数据集 (ID: 45577)...")
gmsc = fetch_openml(data_id=45577, as_frame=True, parser='auto')
X = gmsc.data
y = gmsc.target.astype(int)

# 2. 预处理 (处理风控数据中常见的缺失值)
# MonthlyIncome (月收入) 和 NumberOfDependents (家属人数) 是常有缺失的字段
X = X.copy()
if 'MonthlyIncome' in X.columns:
    X['MonthlyIncome'] = X['MonthlyIncome'].fillna(X['MonthlyIncome'].median())
if 'NumberOfDependents' in X.columns:
    X['NumberOfDependents'] = X['NumberOfDependents'].fillna(0)

# 3. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 训练 XGBoost 模型
# 金融场景中坏人极少，设置 scale_pos_weight 帮助模型识别逾期样本
print("正在训练 XGBoost 授信模型...")
model_gmsc = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='auc'
)
model_gmsc.fit(X_train, y_train)

# 5. 生成评估报告
y_pred = model_gmsc.predict(X_test)
y_prob = model_gmsc.predict_proba(X_test)[:, 1]

print("\n" + "="*30)
print("   模型详细评估报告")
print("="*30)
print(classification_report(y_test, y_pred))
# 只要违约概率大于 20%，我就认为他是坏人，不给他发卡
y_pred_new = (y_prob > 0.2).astype(int)
print(classification_report(y_test, y_pred_new))
print(f"AUC 曲线下面积: {roc_auc_score(y_test, y_prob):.4f}")

# 6. 信用评分转换函数 (Scaling)
def p_to_score(p, base_point=600, pdo=20, base_odds=1/60):
    B = pdo / np.log(2)
    A = base_point + B * np.log(base_odds)
    p = np.clip(p, 0.0001, 0.9999)
    # Score = A - B * ln(odds)
    score = A - B * np.log(p / (1 - p))
    return int(score)

# 7. 模拟三条数据进行评分
# 注意：特征顺序需与 X.columns 保持一致
# 特征示例: [RevolvingUtilization, age, 30-59DaysLate, DebtRatio, MonthlyIncome, 
#           NumberOfOpenCreditLines, 90DaysLate, NumberRealEstateLoans, 60-89DaysLate, Dependents]
data_samples = [
    [0.05, 45, 0, 0.3, 12000, 8, 0, 1, 0, 1], # 精英白领：低占用，高收入，无逾期
    [0.85, 28, 0, 0.5, 4000, 12, 0, 0, 0, 0], # 潜力青年：高占用，中收入，无逾期
    [0.95, 35, 2, 0.8, 5000, 5, 1, 0, 1, 2]   # 风险客户：刷爆卡，有逾期记录
]

X_sim = pd.DataFrame(data_samples, columns=X.columns)
probs = model_gmsc.predict_proba(X_sim)[:, 1]

print("\n" + "="*60)
print(f"{'客户背景':<12} | {'违约概率':<10} | {'信用得分':<10} | {'系统决策'}")
print("-" * 60)

labels = ["精英白领", "潜力青年", "风险客户"]
for label, p in zip(labels, probs):
    score = p_to_score(p)
    decision = "审批通过" if score > 600 else ("人工核验" if score > 500 else "直接拒绝")
    print(f"{label:<12} | {p:>10.2%} | {score:>10} | {decision}")