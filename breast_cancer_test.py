# 导入必要库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示和图形样式
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei UI', 'KaiTi', 'FangSong']  # 指定字体序列
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 加载数据
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='diagnosis')

print("=" * 60)
print("数据集概览:")
print("=" * 60)
print(f"特征数量: {X.shape[1]}")
print(f"样本数量: {X.shape[0]}")
print(f"特征名称: {list(X.columns[:5])}...")  # 显示前5个特征
print(f"目标变量分布:\n{y.value_counts()}")
print(f"恶性(0): {sum(y==0)} 个样本, 良性(1): {sum(y==1)} 个样本")

# 数据基本统计信息
print("\n" + "=" * 60)
print("数据基本统计信息:")
print("=" * 60)
print(X.describe().loc[['mean', 'std', 'min', 'max']].round(2))

# 特征相关性热图
plt.figure(figsize=(12, 10))
correlation_matrix = X.corr()
# 只显示相关性较强的部分
high_corr = correlation_matrix.abs() > 0.75
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, cmap='coolwarm', center=0,
            square=True, cbar_kws={"shrink": .8})
plt.title('特征相关性热图 (绝对值>0.75)')
plt.tight_layout()
plt.show()

# 特征分布可视化（选择几个关键特征）
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
key_features = ['mean radius', 'mean texture', 'mean perimeter', 
                'mean area', 'mean smoothness', 'mean concavity']

for idx, feature in enumerate(key_features):
    ax = axes[idx//3, idx%3]
    # 按诊断结果分别绘制分布
    for diagnosis_val in [0, 1]:
        subset = X[y == diagnosis_val]
        ax.hist(subset[feature], alpha=0.5, label=f'诊断:{diagnosis_val}', 
                bins=30, density=True)
    ax.set_xlabel(feature)
    ax.set_ylabel('密度')
    ax.legend()
    ax.set_title(f'{feature} 分布')

plt.suptitle('关键特征分布（按诊断结果）', fontsize=16)
plt.tight_layout()
plt.show()

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 60)
print("数据集划分情况:")
print("=" * 60)
print(f"训练集样本数: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"测试集样本数: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"训练集中各类比例: {pd.Series(y_train).value_counts(normalize=True).round(3).to_dict()}")
print(f"测试集中各类比例: {pd.Series(y_test).value_counts(normalize=True).round(3).to_dict()}")

# 特征标准化（对基于树的模型不是必须，但有时有帮助）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转换为XGBoost的DMatrix格式（可选，但可提升效率）
dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
dtest = xgb.DMatrix(X_test_scaled, label=y_test)

# 设置基础参数
base_params = {
    'objective': 'binary:logistic',  # 二分类问题
    'eval_metric': 'logloss',        # 评估指标
    'seed': 42,
    'verbosity': 0,                  # 不输出训练过程
    'n_jobs': -1                     # 使用所有CPU核心
}

# 基础模型训练
print("\n" + "=" * 60)
print("训练基础XGBoost模型...")
print("=" * 60)

base_model = xgb.XGBClassifier(**base_params)
base_model.fit(X_train_scaled, y_train)

# 基础模型预测
y_pred_base = base_model.predict(X_test_scaled)
y_pred_proba_base = base_model.predict_proba(X_test_scaled)[:, 1]

# 基础模型评估
print("\n基础模型性能评估:")
print("-" * 40)
print(f"准确率: {accuracy_score(y_test, y_pred_base):.4f}")
print(f"精确率: {precision_score(y_test, y_pred_base):.4f}")
print(f"召回率: {recall_score(y_test, y_pred_base):.4f}")
print(f"F1分数: {f1_score(y_test, y_pred_base):.4f}")
print(f"AUC分数: {roc_auc_score(y_test, y_pred_proba_base):.4f}")

# 定义参数网格
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'n_estimators': [100, 200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

print("\n" + "=" * 60)
print("使用网格搜索进行超参数调优...")
print("=" * 60)

# 创建XGBoost分类器
xgb_clf = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    seed=42,
    n_jobs=-1
)

# 网格搜索（这里使用随机搜索以节省时间，网格搜索会较慢）
from sklearn.model_selection import RandomizedSearchCV

random_search = RandomizedSearchCV(
    estimator=xgb_clf,
    param_distributions=param_grid,
    n_iter=20,  # 随机尝试20组参数
    scoring='roc_auc',
    cv=5,
    verbose=1,
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train_scaled, y_train)

print(f"\n最佳参数: {random_search.best_params_}")
print(f"最佳交叉验证AUC分数: {random_search.best_score_:.4f}")

# 使用最佳参数训练最终模型
best_model = random_search.best_estimator_

# 最终模型预测
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

print("\n" + "=" * 60)
print("调优后模型性能评估:")
print("=" * 60)

# 完整评估报告
print("\n分类报告:")
print("-" * 40)
print(classification_report(y_test, y_pred, target_names=['恶性', '良性']))

# 性能指标对比
base_metrics = {
    '准确率': accuracy_score(y_test, y_pred_base),
    '精确率': precision_score(y_test, y_pred_base),
    '召回率': recall_score(y_test, y_pred_base),
    'F1分数': f1_score(y_test, y_pred_base),
    'AUC': roc_auc_score(y_test, y_pred_proba_base)
}

tuned_metrics = {
    '准确率': accuracy_score(y_test, y_pred),
    '精确率': precision_score(y_test, y_pred),
    '召回率': recall_score(y_test, y_pred),
    'F1分数': f1_score(y_test, y_pred),
    'AUC': roc_auc_score(y_test, y_pred_proba)
}

metrics_df = pd.DataFrame({
    '基础模型': base_metrics,
    '调优模型': tuned_metrics,
    '提升': {k: tuned_metrics[k] - base_metrics[k] for k in base_metrics}
}).round(4)

print("\n性能指标对比:")
print("-" * 40)
print(metrics_df)

# 可视化1: 混淆矩阵
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 基础模型混淆矩阵
cm_base = confusion_matrix(y_test, y_pred_base)
sns.heatmap(cm_base, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['预测恶性', '预测良性'],
            yticklabels=['真实恶性', '真实良性'])
axes[0].set_title('基础模型混淆矩阵')
axes[0].set_ylabel('真实标签')
axes[0].set_xlabel('预测标签')

# 调优模型混淆矩阵
cm_tuned = confusion_matrix(y_test, y_pred)
sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['预测恶性', '预测良性'],
            yticklabels=['真实恶性', '真实良性'])
axes[1].set_title('调优模型混淆矩阵')
axes[1].set_ylabel('真实标签')
axes[1].set_xlabel('预测标签')

plt.suptitle('模型混淆矩阵对比', fontsize=16)
plt.tight_layout()
plt.show()

# 可视化2: ROC曲线
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 基础模型ROC曲线
fpr_base, tpr_base, _ = roc_curve(y_test, y_pred_proba_base)
roc_auc_base = roc_auc_score(y_test, y_pred_proba_base)

axes[0].plot(fpr_base, tpr_base, color='darkorange', lw=2,
             label=f'ROC曲线 (AUC = {roc_auc_base:.3f})')
axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.05])
axes[0].set_xlabel('假正率')
axes[0].set_ylabel('真正率')
axes[0].set_title('基础模型ROC曲线')
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

# 调优模型ROC曲线
fpr_tuned, tpr_tuned, _ = roc_curve(y_test, y_pred_proba)
roc_auc_tuned = roc_auc_score(y_test, y_pred_proba)

axes[1].plot(fpr_tuned, tpr_tuned, color='darkgreen', lw=2,
             label=f'ROC曲线 (AUC = {roc_auc_tuned:.3f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('假正率')
axes[1].set_ylabel('真正率')
axes[1].set_title('调优模型ROC曲线')
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)

plt.suptitle('模型ROC曲线对比', fontsize=16)
plt.tight_layout()
plt.show()

# 获取特征重要性
feature_importance = best_model.feature_importances_
importance_df = pd.DataFrame({
    '特征': data.feature_names,
    '重要性': feature_importance
}).sort_values('重要性', ascending=False)

print("\n" + "=" * 60)
print("特征重要性排名 (前10):")
print("=" * 60)
print(importance_df.head(10).to_string(index=False))

# 可视化特征重要性
plt.figure(figsize=(12, 8))
bars = plt.barh(importance_df['特征'][:15][::-1], 
                importance_df['重要性'][:15][::-1],
                color='steelblue')
plt.xlabel('特征重要性分数')
plt.title('Top 15 特征重要性')
plt.grid(True, alpha=0.3, axis='x')

# 在条形上添加数值
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.001, bar.get_y() + bar.get_height()/2,
             f'{width:.3f}', ha='left', va='center')

plt.tight_layout()
plt.show()

# 分析最相关特征
top_features = importance_df.head(5)['特征'].tolist()
print(f"\n最重要的5个特征: {top_features}")

# 查看这些特征的统计信息
print("\n重要特征的描述性统计:")
print(X[top_features].describe().round(3))

# 保存模型（可选）
import joblib
model_filename = 'xgboost_breast_cancer_model.pkl'
joblib.dump({
    'model': best_model,
    'scaler': scaler,
    'feature_names': data.feature_names.tolist()
}, model_filename)
print(f"\n模型已保存到: {model_filename}")

# 模拟新样本预测
print("\n" + "=" * 60)
print("模拟新样本预测:")
print("=" * 60)

# 创建虚拟的新样本（基于测试集平均值）
np.random.seed(42)
sample_idx = np.random.randint(0, len(X_test_scaled))
new_sample = X_test_scaled[sample_idx:sample_idx+1]
true_label = y_test.iloc[sample_idx]

# 进行预测
prediction = best_model.predict(new_sample)
prediction_proba = best_model.predict_proba(new_sample)

print(f"样本索引: {sample_idx}")
print(f"真实诊断: {'良性' if true_label == 1 else '恶性'} ({true_label})")
print(f"模型预测: {'良性' if prediction[0] == 1 else '恶性'} ({prediction[0]})")
print(f"预测概率: [恶性: {prediction_proba[0][0]:.3f}, 良性: {prediction_proba[0][1]:.3f}]")

# 解释预测（基于特征重要性）
if prediction[0] == 1:
    print("\n预测为良性的主要依据（前3个重要特征的值）:")
    for i, feature in enumerate(top_features[:3]):
        original_value = X_test.iloc[sample_idx][feature]
        print(f"  {feature}: {original_value:.3f} "
              f"(标准化后: {new_sample[0][list(X.columns).index(feature)]:.3f})")
else:
    print("\n预测为恶性的主要依据（前3个重要特征的值）:")
    for i, feature in enumerate(top_features[:3]):
        original_value = X_test.iloc[sample_idx][feature]
        print(f"  {feature}: {original_value:.3f} "
              f"(标准化后: {new_sample[0][list(X.columns).index(feature)]:.3f})")