from sklearn.datasets import load_breast_cancer
import pandas as pd

# 加载数据集
data = load_breast_cancer()
# 将数据转换为DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = pd.Series(data.target)  # 添加目标列

# 查看数据形状和前几行
print(f"数据集形状: {df.shape}")  # 输出: (569, 31)
print(f"特征名称:\n{data.feature_names}")
print(f"\n前5行数据:")
print(df.head())

# 查看目标分布
print(f"\n目标变量分布:")
print(df['target'].value_counts())
print(f"良性(Benign): {sum(df['target']==0)}")
print(f"恶性(Malignant): {sum(df['target']==1)}")