import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.decomposition import PCA

# 1. 下载数据集 (这可能需要一点时间)
print("正在从 OpenML 下载成年人收入数据集...")
adult = fetch_openml(data_id=1590, as_frame=True, parser='auto')
X = adult.data
y = (adult.target == '>50K').astype(int) # 转换为 0 和 1

# 2. 识别数值型和类别型特征
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['category', 'object']).columns

# 3. 创建预处理流程 (数值标准化 + 类别独热编码)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 4. 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. 定义逻辑回归流水线
lr_pipe = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(max_iter=1000))
])

# 6. 定义 XGBoost 流水线
xgb_pipe = Pipeline([
    ('pre', preprocessor),
    ('clf', XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42))
])

# 7. 训练并评估
for name, pipe in [('Logistic Regression', lr_pipe), ('XGBoost', xgb_pipe)]:
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    print(f"\n--- {name} 评估报告 ---")
    print(classification_report(y_test, y_pred))
    print(f"AUC: {roc_auc_score(y_test, y_prob):.4f}")
