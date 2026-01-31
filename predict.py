import torch
import torch.nn.functional as F
from torchvision import transforms
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei UI', 'KaiTi', 'FangSong']  # 指定字体序列
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# --- 1. 定义相同的模型结构（必须与训练时完全一致）---
# class SimpleNN(torch.nn.Module):
#     def __init__(self):
#         super(SimpleNN, self).__init__()
#         self.fc1 = torch.nn.Linear(28*28, 128)
#         self.fc2 = torch.nn.Linear(128, 64)
#         self.fc3 = torch.nn.Linear(64, 10)
#         self.dropout = torch.nn.Dropout(0.2)
    
#     def forward(self, x):
#         x = x.view(-1, 28*28)
#         x = F.relu(self.fc1(x))
#         x = self.dropout(x)
#         x = F.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x

class ImprovedConvNet(torch.nn.Module):
    def __init__(self):
        super(ImprovedConvNet, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(32) # 加入BN层
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(64)
        self.fc1 = torch.nn.Linear(64 * 7 * 7, 128)
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(torch.max_pool2d(self.conv1(x), 2)))
        x = torch.relu(self.bn2(torch.max_pool2d(self.conv2(x), 2)))
        x = x.view(-1, 64 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x # 使用 CrossEntropyLoss 时不需要加 log_softmax

# --- 2. 加载训练好的模型 ---
def load_model(model_path):
    """
    加载模型和权重
    """
    # 实例化模型
    model = ImprovedConvNet()
    # 加载状态字典（权重参数）
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'))) # 默认使用CPU
    # 设置为评估模式（这很重要，会关闭Dropout等训练专用层）
    model.eval()
    print(f"模型从 '{model_path}' 加载成功！")
    return model

# --- 3. 图片预处理函数 ---
def preprocess_image(image_path):
    """
    将手写数字图片处理成模型需要的格式
    输入：图片路径（最好是白底黑字，28x28像素左右）
    输出：处理好的张量
    """
    # 1. 用PIL打开图片并转为灰度图
    image = Image.open(image_path).convert('L')
    
    # 2. 调整大小到28x28（MNIST数据集标准尺寸）
    image = image.resize((28, 28))
    
    # 3. 反转颜色：如果背景是白色，数字是黑色，需要反转为黑底白字（像MNIST）
    # 你可以根据你的图片情况注释或取消注释下面这行
    image = Image.eval(image, lambda x: 255 - x)
    
    # 4. 转为numpy数组并归一化到[0, 1]
    image_array = np.array(image) / 255.0
    
    # 5. 标准化（必须与训练时使用相同的参数！）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 注意：ToTensor()会期望HWC格式，我们的image_array已经是HW格式，需要增加一个通道维度
    image_tensor = transform(image_array).unsqueeze(0) # 增加batch维度 -> [1, 1, 28, 28]
    image_tensor = image_tensor.float()
    return image_tensor, image_array

# --- 4. 预测函数 ---
def predict(model, image_tensor):
    """
    使用模型进行预测
    """
    with torch.no_grad(): # 不计算梯度，节省内存和计算
        output = model(image_tensor)
        # 获取预测结果（概率最大的类别）
        probabilities = F.softmax(output, dim=1) # 转换为概率
        confidence, predicted = torch.max(probabilities, 1)
    
    return predicted.item(), confidence.item()

# --- 5. 主程序：执行预测 ---
def main():
    # 设置路径
    model_path = 'handwriting_model.pth'  # 你的.pth模型文件路径
    image_path = input("请输入手写数字图片的路径（或直接拖拽图片到窗口）: ").strip('"')
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        print(f"错误：找不到模型文件 '{model_path}'，请确保它和脚本在同一个目录。")
        return
    if not os.path.exists(image_path):
        print(f"错误：找不到图片文件 '{image_path}'")
        return
    
    # 步骤1: 加载模型
    model = load_model(model_path)
    
    # 步骤2: 预处理图片
    image_tensor, original_image = preprocess_image(image_path)
    print("图片预处理完成。")
    
    # 步骤3: 进行预测
    predicted_num, confidence = predict(model, image_tensor)
    print(f"预测结果: 数字 {predicted_num}")
    print(f"置信度: {confidence:.2%}")
    
    # 步骤4: 显示结果
    plt.figure(figsize=(6, 3))
    
    plt.subplot(1, 2, 1)
    plt.imshow(original_image, cmap='gray')
    plt.title(f'输入图片 (28x28)')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    # 可以在这里添加一个简单的条形图显示各个数字的概率（可选）
    # 为了简化，我们只显示预测结果
    plt.text(0.5, 0.7, f'预测数字: {predicted_num}', fontsize=16, ha='center')
    plt.text(0.5, 0.5, f'置信度: {confidence:.2%}', fontsize=14, ha='center')
    plt.title('预测结果')
    plt.axis('off') # 关闭坐标轴
    
    plt.tight_layout()
    plt.show()
    
    # 返回预测结果，方便其他程序调用
    return predicted_num, confidence

if __name__ == '__main__':
    main()