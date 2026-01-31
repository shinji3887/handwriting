import torch
from torchvision import datasets
import matplotlib.pyplot as plt

# 1. 下载并加载 MNIST 训练集
dataset = datasets.MNIST(root='./data', train=True, download=True)

# 2. 筛选出所有标签为 1 的数据
# dataset.targets 是标签，dataset.data 是原始像素图片
idx = (dataset.targets == 1)
images_1 = dataset.data[idx]

print(f"找到数字 '1' 的样本总数: {len(images_1)}")

# 3. 可视化前 128 个样本
# 设置画布大小，8行16列
plt.figure(figsize=(16, 8)) 
plt.suptitle("MNIST Dataset: First 128 samples of Digit '1'", fontsize=16)

for i in range(128):
    plt.subplot(8, 16, i + 1) # 8行16列 = 128
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    
    # 显示图片，使用 gray 灰度颜色映射
    # 此时你会发现所有的 1 都是黑底白字
    plt.imshow(images_1[i], cmap='gray')

plt.tight_layout() # 自动调整间距
plt.subplots_adjust(top=0.9) # 给大标题留出空间
plt.show()