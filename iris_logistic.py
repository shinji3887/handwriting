from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# 1. 加载数据
iris = load_iris()
X, y = iris.data, iris.target

# 2. 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 特征标准化（对逻辑回归很重要）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 创建并训练逻辑回归模型（自动处理多分类）
#    multi_class='ovr': 采用“一对多”策略进行多分类
#    max_iter=200: 增加迭代次数确保收敛
#    C=1.0: 正则化强度（默认值，可调）
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. 预测与评估
y_pred = model.predict(X_test_scaled)
print(f"测试集准确率: {accuracy_score(y_test, y_pred):.2%}")
print("\n详细分类报告:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 6. 查看模型学到的“权重”（理解模型）
print("\n模型系数（权重）:")
for i, class_name in enumerate(iris.target_names):
    print(f"{class_name}: 截距 = {model.intercept_[i]:.3f}, 系数 = {model.coef_[i].round(3)}")

scores = cross_val_score(
    model, X, y, cv=10,  # 10折交叉验证
    scoring='accuracy'
)
print(f"交叉验证准确率: {scores.mean():.2%} (±{scores.std()*2:.2%})")