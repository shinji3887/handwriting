import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei UI', 'KaiTi', 'FangSong']  # 指定字体序列
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 1. 准备数据 - 加载MNIST手写数字数据集
print("正在加载数据...")
# transform = transforms.Compose([
#     transforms.ToTensor(),  # 将图片转为Tensor格式
#     transforms.Normalize((0.5,), (0.5,))  # 标准化到[-1, 1]范围
# ])
train_transform = transforms.Compose([
    # 1. 随机旋转（-15度到15度之间），对手写体非常有效
    transforms.RandomRotation(15), 
    # 2. 随机仿射变换：包含平移（上下左右10%）和缩放（0.9到1.1倍）
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    # 3. 转为张量
    transforms.ToTensor(),
    # 4. 归一化
    transforms.Normalize((0.1307,), (0.3081,))
])

# 测试集不需要做增强，保持原样即可
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 下载训练集和测试集
train_dataset = datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=train_transform
)
test_dataset = datasets.MNIST(
    root='./data', 
    train=False, 
    download=True, 
    transform=test_transform
)

# 创建数据加载器
train_loader = torch.utils.data.DataLoader(
    train_dataset, 
    batch_size=64, 
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    test_dataset, 
    batch_size=1000, 
    shuffle=False
)

print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")

# # 2. 定义一个简单的神经网络模型
# class SimpleNN(nn.Module):
#     def __init__(self):
#         super(SimpleNN, self).__init__()
#         # 定义网络层
#         self.fc1 = nn.Linear(28*28, 128)  # 输入层: 28x28=784像素, 输出128个神经元
#         self.fc2 = nn.Linear(128, 64)     # 隐藏层: 128 -> 64
#         self.fc3 = nn.Linear(64, 10)      # 输出层: 64 -> 10个数字(0-9)
#         self.dropout = nn.Dropout(0.2)    # 防止过拟合
    
#     def forward(self, x):
#         # 前向传播过程
#         x = x.view(-1, 28*28)  # 将图片展平成一维向量
#         x = F.relu(self.fc1(x))  # 第一层 + ReLU激活函数
#         x = self.dropout(x)      # Dropout
#         x = F.relu(self.fc2(x))  # 第二层 + ReLU
#         x = self.fc3(x)          # 输出层
#         return x

# 2. 定义一个卷积神经网络模型
class ImprovedConvNet(nn.Module):
    def __init__(self):
        super(ImprovedConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) # 加入BN层
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(torch.max_pool2d(self.conv1(x), 2)))
        x = torch.relu(self.bn2(torch.max_pool2d(self.conv2(x), 2)))
        x = x.view(-1, 64 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x # 使用 CrossEntropyLoss 时不需要加 log_softmax

# 3. 创建模型、损失函数和优化器
model = ImprovedConvNet()
criterion = nn.CrossEntropyLoss()  # 交叉熵损失函数（用于分类问题）
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam优化器

print("模型结构:")
print(model)

# 4. 训练模型
def train_model(epochs=5):
    train_losses = []
    
    for epoch in range(epochs):
        model.train()  # 设置模型为训练模式
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # 梯度清零
            optimizer.zero_grad()
            
            # 前向传播
            output = model(data)
            
            # 计算损失
            loss = criterion(output, target)
            
            # 反向传播
            loss.backward()
            
            # 更新参数
            optimizer.step()
            
            running_loss += loss.item()
            
            # 每100个batch打印一次进度
            if batch_idx % 100 == 99:
                print(f'  批次 [{batch_idx+1}/{len(train_loader)}], 损失: {loss.item():.4f}')
        
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f'第 {epoch+1}/{epochs} 轮, 平均损失: {avg_loss:.4f}')
    
    return train_losses

print("开始训练...")
train_losses = train_model(epochs=5)

# 5. 测试模型
def test_model():
    model.eval()  # 设置模型为评估模式
    correct = 0
    total = 0
    
    with torch.no_grad():  # 不计算梯度，节省内存
        for data, target in test_loader:
            output = model(data)
            _, predicted = torch.max(output.data, 1)  # 获取预测结果
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    print(f'测试准确率: {accuracy:.2f}%')
    return accuracy

print("正在测试模型...")
accuracy = test_model()

# 6. 可视化结果
def visualize_results():
    # 方案一：将两张图分开显示（推荐，更清晰）
    
    # 1. 单独绘制训练损失曲线
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(train_losses)+1), train_losses, 'b-')
    plt.xlabel('训练轮数')
    plt.ylabel('损失')
    plt.title('训练损失曲线')
    plt.grid(True)
    plt.show()  # 显示第一张图

    # 2. 单独绘制6个手写数字预测示例
    model.eval()
    data, target = next(iter(test_loader))
    with torch.no_grad():
        output = model(data[:6])  # 确保只取6个样本，与下面的range(6)匹配
        _, predicted = torch.max(output, 1)
    
    plt.figure(figsize=(10, 5))
    for i in range(6):
        plt.subplot(2, 3, i+1)  # 现在编号从1到6，完全正确
        plt.imshow(data[i][0], cmap='gray')
        plt.title(f'真实: {target[i]}\n预测: {predicted[i]}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 3. 显示一些错误预测的例子（这部分代码保持不变）
    print("\n寻找错误预测的例子...")
    model.eval()
    wrong_examples = []
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            _, predicted = torch.max(output, 1)
            
            for i in range(len(target)):
                if predicted[i] != target[i] and len(wrong_examples) < 5:
                    wrong_examples.append((data[i], predicted[i], target[i]))
            
            if len(wrong_examples) >= 5:
                break
    
    if wrong_examples:
        print(f"找到了 {len(wrong_examples)} 个错误预测的例子:")
        plt.figure(figsize=(10, 2))
        for i, (img, pred, true) in enumerate(wrong_examples):
            plt.subplot(1, 5, i+1)
            plt.imshow(img[0], cmap='gray')
            plt.title(f'预测: {pred}\n真实: {true}')
            plt.axis('off')
        plt.tight_layout()
        plt.show()

# 运行可视化
visualize_results()

# 7. 保存模型（可选）
save_model = input("是否保存模型? (y/n): ").lower()
if save_model == 'y':
    torch.save(model.state_dict(), 'handwriting_model.pth')
    print("模型已保存为 'handwriting_model.pth'")