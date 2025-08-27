import time
from pathlib import Path

import cv2
import os

from datasets.RGBNT100 import RGBNT100
from datasets.msvr310 import MSVR310

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
# segment_anything 是SAM算法的依赖库
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
# 屏蔽后台警告
import warnings

warnings.filterwarnings("ignore")


# 输入： 原图 + 蒙版 -》 输出： 图像最终结果（数组形式）
def show_mask(image, mask):
    # mask 的形状是（1 X 图像高 X 图像宽）
    color_ = [255, 255, 255]  # 把mask做成 绿色蒙版
    color = np.array(color_)  # 把mask做成 绿色蒙版
    h, w = mask.shape[-2:]  # 从mask中 取出蒙版的 高 与 宽
    imageResult = mask[0].reshape(h, w, 1) * color.reshape(1, 1, -1)  # 把mask蒙版形状改为 （图像高 X 图像宽 X 3）
    imageResult_resized = cv2.resize(imageResult.astype(np.uint8), (256, 128))
    return imageResult_resized
    # # 便利原图像素点，将蒙版点更新到原图的
    # for i in range(0, h):
    #     for j in range(0, w):
    #         # 判断mask蒙版中的rbg是否为绿色
    #         if color_[0] == imageResult[i][j][0] and color_[1] == imageResult[i][j][1] and color_[2] == \
    #                 imageResult[i][j][2]:
    #             image[i][j] = color_  # 将image原图中对应mask蒙版的点，改为绿色
    # return image


sam_checkpoint = "../../models/sam_vit_h_4b8939.pth"  # 定义模型路径
model_type = "vit_h"  # 定义模型类型
device = "cuda"  # "cpu"  or  "cuda"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)  # 定义模型参数
predictor = SamPredictor(sam)  # 调用预测模型

mask_generator = SamAutomaticMaskGenerator(sam)

# 批量执行：
# 1. 读取图片路径
# dataset = MSVR310(root='../../datasets/msvr310', verbose=True)
dataset = RGBNT100(root='../../datasets/RGBNT100', verbose=True)

output_dir = "./segmented_results/msvr310/"
os.makedirs(output_dir, exist_ok=True)



def segment_mask(img_path, output_dir=None, input_point=None, input_label=None):
    # input_point 要与 input_label 数量对应
    # if input_point is None:
    #     input_point = np.array([[120, 120], [220, 220], [10, 10]])  # , [854,162], [186,318], [1005,384]]) # 给模型输入的提示点
    # if input_label is None:
    #     input_label = np.array([1, 1, 0])  # , 1, 0, 0])  # 1表示该坐标点为你想要分割出来的（增加）；0表示该坐标点内的图像不是你想要的图像（抑制）

    if output_dir is None:
        output_dir = "./segmented_results/"

    # for i in range(len(img_path)):
    # start_time = time.time()  # 记录代码运行时间：开始
    image = cv2.imread(img_path)  # opencv 方式读取图片
    image = cv2.resize(image, (256, 256))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像从BGR颜色空间转换为RGB颜色空间

    # 根据图像尺寸定义point
    lx, ly = image.shape[0], image.shape[1]
    x1, y1 = lx / 2, ly / 2
    # x2, y2 = lx-80, ly / 2  # 中间点往右一点
    # x3, y3 = 80, ly / 2  # 中间点往左一点
    # x4, y4 = lx / 2, 40  # 中间点往上一点
    # x5, y5 = lx / 2, ly / 2 - 40  # 中间点往下一点
    x2, y2 = lx / 3, ly / 3  # 中间点往右一点
    x3, y3 = lx * 2 / 3, ly / 3  # 中间点往左一点
    x4, y4 = lx / 3, ly * 2 / 3  # 中间点往上一点
    x5, y5 = lx * 2 / 3, ly * 2 / 3  # 中间点往下一点
    input_point = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4], [x5, y5],
                            [10, 10], [lx - 10, 10], [10, ly - 10], [lx - 10, ly - 10],  # 四个角落
                            [lx/2, 5], [5, ly/2], [lx - 5, ly/2], [lx/2, ly - 5],  # 上下左右
                           [lx / 4, 5], [lx / 4, ly-5], [5, ly / 4], [5, ly * 3/4],  #左边
                           [lx * 3/4, 5], [lx * 3/4, ly-5], [lx-5, ly / 4], [lx-5, ly * 3/4]])  # 右边

    input_label = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 1表示该坐标点为你想要分割出来的（增加）；0表示该坐标点内的图像不是你想要的图像（抑制）

    predictor.set_image(image)  # 预测图像

    # masks = mask_generator.generate(image)
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,  # 为True时会有三个mask结果，以及对应的mask得分；False时只有一个mask和其对应的一个得分
    )
    # masks, scores, logits = predictor.predict(box=np.array([lx / 15, ly / 15, lx * 14 / 15, ly * 14 / 15]))

    imageResult = show_mask(image, masks)  # imageResult是最后的结果（图片高 X 图片款 X 3），

    # file_name = os.path.basename(photoPath)
    # file_name_no_ext = os.path.splitext(file_name)[0]
    # out_path = os.path.join(output_dir, f"{file_name_no_ext}_seg.png")

    # 保存的路径是在train_mask文件夹下，文件名和原图一样
    output_dir = os.path.dirname(img_path)
    output_dir = output_dir.replace('train', 'train_mask')
    os.makedirs(output_dir, exist_ok=True)
    file_name = os.path.basename(img_path)
    output_dir = os.path.join(output_dir, file_name)
    plt.imsave(output_dir, imageResult.astype(np.uint8))


start_time = time.time()  # 记录代码运行时间：开始
i = 0
# MSVR310
# for imgs in dataset.train:  # dataset.train  gallery
#     # 分割当前样本的三种模态图像
#     rgb_path, nir_path, tir_path = imgs[0][0], imgs[0][1], imgs[0][2]
#     segment_mask(rgb_path)
#     segment_mask(nir_path)
#     segment_mask(tir_path)
#     print(i)
#     i += 1


def segment_mask_rgbnt100(image, output_dir=None):
    if output_dir is None:
        output_dir = "./segmented_results/"

    # for i in range(len(img_path)):
    # start_time = time.time()  # 记录代码运行时间：开始

    # 根据图像尺寸定义point
    lx, ly = image.shape[0], image.shape[1]
    x1, y1 = lx / 2, ly / 2
    # x2, y2 = lx-80, ly / 2  # 中间点往右一点
    # x3, y3 = 80, ly / 2  # 中间点往左一点
    # x4, y4 = lx / 2, 40  # 中间点往上一点
    # x5, y5 = lx / 2, ly / 2 - 40  # 中间点往下一点
    x2, y2 = lx / 3, ly / 3  # 中间点往右一点
    x3, y3 = lx * 2 / 3, ly / 3  # 中间点往左一点
    x4, y4 = lx / 3, ly * 2 / 3  # 中间点往上一点
    x5, y5 = lx * 2 / 3, ly * 2 / 3  # 中间点往下一点
    input_point = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4], [x5, y5],
                            [10, 10], [lx - 10, 10], [10, ly - 10], [lx - 10, ly - 10],  # 四个角落
                            [lx/2, 5], [5, ly/2], [lx - 5, ly/2], [lx/2, ly - 5],  # 上下左右
                           [lx / 4, 5], [lx / 4, ly-5], [5, ly / 4], [5, ly * 3/4],  #左边
                           [lx * 3/4, 5], [lx * 3/4, ly-5], [lx-5, ly / 4], [lx-5, ly * 3/4]])  # 右边

    input_label = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 1表示该坐标点为你想要分割出来的（增加）；0表示该坐标点内的图像不是你想要的图像（抑制）

    predictor.set_image(image)  # 预测图像

    # masks = mask_generator.generate(image)
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,  # 为True时会有三个mask结果，以及对应的mask得分；False时只有一个mask和其对应的一个得分
    )

    imageResult = show_mask(image, masks)  # imageResult是最后的结果（图片高 X 图片款 X 3），
    return imageResult
    # file_name = os.path.basename(photoPath)
    # file_name_no_ext = os.path.splitext(file_name)[0]
    # out_path = os.path.join(output_dir, f"{file_name_no_ext}_seg.png")

    # 保存的路径是在train_mask文件夹下，文件名和原图一样

# RGBNT100
for imgs in dataset.train:  # dataset.train  gallery
    # 分割当前样本的三种模态图像
    img_path = imgs[0]

    image = cv2.imread(img_path)  # opencv 方式读取图片
    image = cv2.resize(image, (768, 256))
    img1 = image[0:256, 0:256]  # (128, 256)
    img2 = image[0:256, 256:512]  # (128, 256)
    img3 = image[0:256, 512:768]  # (128, 256)

    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像从BGR颜色空间转换为RGB颜色空间
    img_res1 = segment_mask_rgbnt100(img1)
    img_res2 = segment_mask_rgbnt100(img2)
    img_res3 = segment_mask_rgbnt100(img3)

    imageResult = np.hstack([img_res1, img_res2, img_res3])

    output_dir = os.path.dirname(img_path)
    output_dir = output_dir.replace('train', 'train_mask')
    os.makedirs(output_dir, exist_ok=True)
    file_name = os.path.basename(img_path)
    output_dir = os.path.join(output_dir, file_name)
    plt.imsave(output_dir, imageResult.astype(np.uint8))
    print(i)
    i += 1



end_time = time.time()  # 记录代码运行时间：结束
execution_time = end_time - start_time  # 计算运行时间
print(execution_time, "s")  # 后台输出结果

#
#
# start_time = time.time()  # 记录代码运行时间：开始
#
# photoPath = "E:\study\PycharmProject\datasets\msvr310\\train\\0003\\th\\0003_s002_v4_001.jpg"  # 读片位置
# image = cv2.imread(photoPath)  # opencv 方式读取图片
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像从BGR颜色空间转换为RGB颜色空间
#
# predictor.set_image(image)  # 预测图像
#
# # input_point 要与 input_label 数量对应
# input_point = np.array([[120, 120], [220, 220]])  # , [854,162], [186,318], [1005,384]]) # 给模型输入的提示点
# input_label = np.array([1, 1])  # , 1, 0, 0])  # 1表示该坐标点为你想要分割出来的（增加）；0表示该坐标点内的图像不是你想要的图像（抑制）
#
# masks, scores, logits = predictor.predict(
#     point_coords=input_point,
#     point_labels=input_label,
#     multimask_output=False,  # 为True时会有三个mask结果，以及对应的mask得分；False时只有一个mask和其对应的一个得分
# )
#
# # masks, scores, logits = predictor.predict(
# #     box=np.array([0,0,256,256]),
# #     multimask_output=False, # 为True时会有三个mask结果，以及对应的mask得分；False时只有一个mask和其对应的一个得分
# # )
#
# imageResult = show_mask(image, masks)  # imageResult是最后的结果（图片高 X 图片款 X 3），
# plt.imshow(imageResult)  # 用matplotlib中plt的方法读取最后的结果，准备导出为图片
# plt.imsave("11111111.png", imageResult)  # 用matplotlib中plt的方法，将结果存为 xx.png图片
#
# end_time = time.time()  # 记录代码运行时间：结束
# execution_time = end_time - start_time  # 计算运行时间
# print("Socre:   ", scores, "   ", execution_time, "s")  # 后台输出结果
