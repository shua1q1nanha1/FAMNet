import cv2
import matplotlib.pyplot as plt
import os

from datasets.msvr310 import MSVR310

# 假设你已经有 image_paths，一个图片路径 list
# 比如 image_paths = ["./img1.jpg", "./img2.jpg", ...]

widths = []
heights = []

dataset = MSVR310(root='../../datasets/msvr310', verbose=True)


for imgs in dataset.train:
    # 分割当前样本的三种模态图像
    path = imgs[0][0]
    img = cv2.imread(path)
    if img is not None:
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
    else:
        print(f"读取失败：{path}")

plt.rcParams['font.sans-serif'] = ['SimHei']        # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False          # 解决负号显示为方块的问题
# ✅ 方式1：绘制直方图（分布统计）
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(widths, bins=30, color='skyblue', edgecolor='black')
plt.title("图像宽度分布")
plt.xlabel("宽度 (pixels)")
plt.ylabel("数量")

plt.subplot(1, 2, 2)
plt.hist(heights, bins=30, color='salmon', edgecolor='black')
plt.title("图像高度分布")
plt.xlabel("高度 (pixels)")
plt.ylabel("数量")

plt.tight_layout()
plt.savefig("尺寸分布_直方图.png")
plt.show()

# ✅ 方式2：绘制折线图（按排序后趋势）
# widths_sorted = sorted(widths)
# heights_sorted = sorted(heights)
# plt.plot(widths_sorted, label="Width")
# plt.plot(heights_sorted, label="Height")
# plt.legend()
# plt.title("图像尺寸变化趋势")
# plt.xlabel("图像编号 (排序后)")
# plt.ylabel("像素大小")
# plt.savefig("尺寸趋势_折线图.png")
# plt.show()
