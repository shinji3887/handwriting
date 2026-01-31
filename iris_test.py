# ==================== 1. 环境准备与数据加载 ====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 导入必要的库
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score)
import xgboost as xgb
from xgboost import plot_importance

# 设置中文字体和图形样式
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei UI', 'KaiTi', 'FangSong']  # 指定字体序列
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 加载数据集
print("=" * 60)
print("鸢尾花(Iris)数据集信息")
print("=" * 60)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='target')

# 创建包含目标列的完整DataFrame用于分析
iris_df = X.copy()
iris_df['species'] = y.map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# 显示基本信息
print(f"数据集形状: {X.shape}")
print(f"特征名称: {list(X.columns)}")
print(f"目标类别: {list(iris.target_names)}")
print(f"\n前5行数据:")
print(iris_df.head())

print(f"\n类别分布:")
species_counts = iris_df['species'].value_counts()
for species, count in species_counts.items():
    print(f"  {species}: {count}个样本 ({count/len(iris_df)*100:.1f}%)")

print(f"\n基本统计信息:")
print(X.describe().round(2))

# ==================== 2. 数据探索与可视化 ====================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. 特征分布直方图
features = iris.feature_names[:4]
colors = ['red', 'green', 'blue']

for i, feature in enumerate(features):
    ax = axes[0, i] if i < 2 else axes[1, i-2]
    for j, species in enumerate(['setosa', 'versicolor', 'virginica']):
        species_data = iris_df[iris_df['species'] == species][feature]
        ax.hist(species_data, alpha=0.5, label=species, bins=15, color=colors[j])
    ax.set_xlabel(feature, fontsize=10)
    ax.set_ylabel('频数', fontsize=10)
    ax.legend(fontsize=9)
    ax.set_title(f'{feature}分布', fontsize=11)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('鸢尾花各特征分布（按类别）', fontsize=14, y=1.02)
plt.show()

# 2. 特征相关性热图
plt.figure(figsize=(10, 8))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
            center=0, square=True, cbar_kws={"shrink": .8}, 
            fmt='.2f', linewidths=1)
plt.title('特征相关性热图', fontsize=14)
plt.tight_layout()
plt.show()

# 3. 散点图矩阵
plt.figure(figsize=(12, 10))
sns.pairplot(iris_df, hue='species', 
             diag_kind='kde', 
             palette='husl',
             plot_kws={'alpha': 0.7, 's': 60, 'edgecolor': 'k'})
plt.suptitle('鸢尾花特征散点图矩阵', y=1.02, fontsize=16)
plt.show()

# ==================== 3. 数据预处理与划分 ====================
print("\n" + "=" * 60)
print("数据预处理与划分")
print("=" * 60)

# 划分训练集和测试集（80%训练，20%测试）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"训练集样本数: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"测试集样本数: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")

print(f"\n训练集类别分布:")
train_counts = pd.Series(y_train).value_counts().sort_index()
for idx, count in train_counts.items():
    print(f"  {iris.target_names[idx]}: {count}个样本")

print(f"\n测试集类别分布:")  
test_counts = pd.Series(y_test).value_counts().sort_index()
for idx, count in test_counts.items():
    print(f"  {iris.target_names[idx]}: {count}个样本")

# 特征标准化（对XGBoost不是必须，但有时有帮助）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================== 4. 基础XGBoost模型训练 ====================
print("\n" + "=" * 60)
print("训练基础XGBoost模型")
print("=" * 60)

# 设置基础参数
base_params = {
    'objective': 'multi:softprob',  # 多分类问题
    'num_class': 3,                 # 类别数
    'eval_metric': 'mlogloss',      # 多分类对数损失
    'seed': 42,
    'verbosity': 0,
    'n_jobs': -1,
    'learning_rate': 0.1,
    'max_depth': 6,
    'n_estimators': 100
}

# 创建基础模型
base_model = xgb.XGBClassifier(**base_params)
base_model.fit(X_train_scaled, y_train)

# 基础模型预测
y_pred_base = base_model.predict(X_test_scaled)
y_pred_proba_base = base_model.predict_proba(X_test_scaled)

# 基础模型评估
print("\n基础模型性能评估:")
print("-" * 40)
base_accuracy = accuracy_score(y_test, y_pred_base)
print(f"准确率: {base_accuracy:.4f}")
print(f"精确率 (加权平均): {precision_score(y_test, y_pred_base, average='weighted'):.4f}")
print(f"召回率 (加权平均): {recall_score(y_test, y_pred_base, average='weighted'):.4f}")
print(f"F1分数 (加权平均): {f1_score(y_test, y_pred_base, average='weighted'):.4f}")

print("\n详细分类报告:")
print("-" * 40)
print(classification_report(y_test, y_pred_base, target_names=iris.target_names))

# ==================== 5. 超参数调优 ====================
print("\n" + "=" * 60)
print("超参数调优（使用网格搜索）")
print("=" * 60)

# 定义参数网格（为节省时间使用较小的网格）
param_grid = {
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.3],
    'n_estimators': [50, 100, 150],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# 创建XGBoost分类器
xgb_clf = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    seed=42,
    verbosity=0,
    n_jobs=-1
)

# 使用网格搜索（3折交叉验证）
grid_search = GridSearchCV(
    estimator=xgb_clf,
    param_grid=param_grid,
    scoring='accuracy',
    cv=3,
    verbose=1,
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证准确率: {grid_search.best_score_:.4f}")

# 使用最佳参数训练最终模型
best_model = grid_search.best_estimator_

# ==================== 6. 模型评估与比较 ====================
# 调优模型预测
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)

print("\n" + "=" * 60)
print("调优后模型性能")
print("=" * 60)

tuned_accuracy = accuracy_score(y_test, y_pred)
print(f"测试集准确率: {tuned_accuracy:.4f}")
print(f"相对于基础模型的提升: {tuned_accuracy - base_accuracy:.4f}")

print(f"\n调优模型详细分类报告:")
print("-" * 40)
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 性能对比
metrics_comparison = pd.DataFrame({
    '基础模型': [
        base_accuracy,
        precision_score(y_test, y_pred_base, average='weighted'),
        recall_score(y_test, y_pred_base, average='weighted'),
        f1_score(y_test, y_pred_base, average='weighted')
    ],
    '调优模型': [
        tuned_accuracy,
        precision_score(y_test, y_pred, average='weighted'),
        recall_score(y_test, y_pred, average='weighted'),
        f1_score(y_test, y_pred, average='weighted')
    ]
}, index=['准确率', '精确率', '召回率', 'F1分数']).round(4)

metrics_comparison['提升'] = (metrics_comparison['调优模型'] - metrics_comparison['基础模型']).round(4)

print("\n模型性能对比:")
print("-" * 40)
print(metrics_comparison)

# ==================== 7. 可视化分析 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 1. 混淆矩阵对比
cm_base = confusion_matrix(y_test, y_pred_base, normalize='true')
cm_tuned = confusion_matrix(y_test, y_pred, normalize='true')

disp_base = ConfusionMatrixDisplay(confusion_matrix=cm_base, 
                                   display_labels=iris.target_names)
disp_tuned = ConfusionMatrixDisplay(confusion_matrix=cm_tuned, 
                                    display_labels=iris.target_names)

disp_base.plot(ax=axes[0, 0], cmap='Blues', values_format='.2f')
axes[0, 0].set_title('基础模型混淆矩阵', fontsize=12)

disp_tuned.plot(ax=axes[0, 1], cmap='Greens', values_format='.2f')
axes[0, 1].set_title('调优模型混淆矩阵', fontsize=12)

# 2. 特征重要性
plot_importance(best_model, ax=axes[1, 0], importance_type='weight', 
                title='特征重要性 (基于权重)', xlabel='权重', 
                height=0.6, max_num_features=10)
axes[1, 0].grid(True, alpha=0.3, axis='x')

plot_importance(best_model, ax=axes[1, 1], importance_type='gain', 
                title='特征重要性 (基于信息增益)', xlabel='信息增益',
                height=0.6, max_num_features=10)
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.suptitle('XGBoost模型在鸢尾花数据集上的表现分析', fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# 3. 各类别预测概率分布
plt.figure(figsize=(12, 6))
prob_df = pd.DataFrame(y_pred_proba, columns=iris.target_names)
prob_df['真实类别'] = [iris.target_names[i] for i in y_test]

prob_melted = pd.melt(prob_df, id_vars='真实类别',
                     value_vars=iris.target_names,
                     var_name='预测类别', value_name='概率')

sns.boxplot(x='真实类别', y='概率', hue='预测类别', 
            data=prob_melted, palette='Set2')
plt.title('各类别预测概率分布', fontsize=14)
plt.ylabel('预测概率', fontsize=12)
plt.xlabel('真实类别', fontsize=12)
plt.legend(title='预测类别', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==================== 8. 交叉验证稳定性分析 ====================
print("\n" + "=" * 60)
print("交叉验证稳定性分析")
print("=" * 60)

# 使用完整数据（标准化后）
X_full_scaled = scaler.fit_transform(X)

# 5折交叉验证
cv_scores = cross_val_score(
    best_model, X_full_scaled, y,
    cv=5, scoring='accuracy', n_jobs=-1
)

print(f"5折交叉验证准确率: {cv_scores}")
print(f"平均准确率: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})")

# 可视化交叉验证结果
plt.figure(figsize=(8, 5))
bars = plt.bar(range(1, len(cv_scores)+1), cv_scores, 
               color='skyblue', edgecolor='black', alpha=0.8)
plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', 
            linewidth=2, label=f'平均准确率: {cv_scores.mean():.3f}')
plt.axhline(y=cv_scores.mean() + cv_scores.std(), color='orange', 
            linestyle=':', linewidth=1.5, alpha=0.7)
plt.axhline(y=cv_scores.mean() - cv_scores.std(), color='orange', 
            linestyle=':', linewidth=1.5, alpha=0.7)

# 在条形上添加数值
for bar, score in zip(bars, cv_scores):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{score:.3f}', ha='center', va='bottom', fontsize=9)

plt.xlabel('交叉验证折数', fontsize=12)
plt.ylabel('准确率', fontsize=12)
plt.title('5折交叉验证结果（模型稳定性分析）', fontsize=14)
plt.ylim([0.85, 1.02])
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# ==================== 9. 模型部署与推理示例 (修正版) ====================
print("\n" + "=" * 60)
print("模型部署与新样本预测")
print("=" * 60)

# 保存模型（修正后的代码）
import joblib
import numpy as np

model_filename = 'xgboost_iris_model.pkl'

# 关键修正：正确处理 feature_names 和 target_names
joblib.dump({
    'model': best_model,
    'scaler': scaler,
    'feature_names': iris.feature_names.tolist() if hasattr(iris.feature_names, 'tolist') else list(iris.feature_names),
    'target_names': iris.target_names.tolist() if hasattr(iris.target_names, 'tolist') else list(iris.target_names)
}, model_filename)

print(f"模型已保存到: {model_filename}")

# 模拟新样本预测 (后续代码保持不变)
print("\n模拟新样本预测示例:")
print("-" * 40)

# 创建几个虚拟的新样本
new_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # 类似setosa
    [6.0, 2.7, 5.1, 1.6],   # 类似virginica
    [5.5, 2.6, 4.4, 1.2],   # 类似versicolor/virginica边界
    [7.0, 3.2, 4.7, 1.4],   # 类似virginica
    [4.9, 3.0, 1.4, 0.2]    # 类似setosa
])

# 预处理新样本
new_samples_scaled = scaler.transform(new_samples)

# 进行预测
predictions = best_model.predict(new_samples_scaled)
prediction_probas = best_model.predict_proba(new_samples_scaled)

# 显示预测结果
for i, (sample, pred, proba) in enumerate(zip(new_samples, predictions, prediction_probas)):
    print(f"\n样本 {i+1}:")
    print(f"  特征值 [花萼长, 花萼宽, 花瓣长, 花瓣宽]: {sample}")
    print(f"  预测种类: {iris.target_names[pred]}")
    print(f"  各类别概率:")
    for j, species in enumerate(iris.target_names):
        print(f"    {species}: {proba[j]:.4f}")
    
    # 添加置信度判断
    max_proba = max(proba)
    if max_proba > 0.9:
        confidence = "高置信度"
    elif max_proba > 0.7:
        confidence = "中等置信度"
    else:
        confidence = "低置信度（可能存在分类模糊）"
    
    print(f"  置信度: {confidence} (最高概率: {max_proba:.4f})")