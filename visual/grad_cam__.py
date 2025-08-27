import torch
import torch.nn.functional as F
from torch.autograd import Function
import numpy as np
import matplotlib.pyplot as plt
import cv2

from loss.softmax_loss import CrossEntropyLabelSmooth
def generate_grad_cam(model, inputs, target_layer_name, target, camids, loss_fn):
    """
    Generate Grad-CAM heatmap for the given model.

    Args:
        model: The PyTorch model.
        inputs: The input tensor (batch size, channels, height, width).
        target_layer_name: The name of the layer to visualize.
        target_class: The target class index for the heatmap.
        loss_fn: The loss function to use for backpropagation.

    Returns:
        Heatmap as a numpy array.
    """
    model.train()

    def forward_hook_1(module, input, output):
        nonlocal feature_maps_1
        feature_maps_1 = output

    def backward_hook_1(module, grad_in, grad_out):
        nonlocal gradients_1
        gradients_1 = grad_out[0]

    def forward_hook_2(module, input, output):
        nonlocal feature_maps_2
        feature_maps_2 = output

    def backward_hook_2(module, grad_in, grad_out):
        nonlocal gradients_2
        gradients_2 = grad_out[0]

    def forward_hook_3(module, input, output):
        nonlocal feature_maps_3
        feature_maps_3 = output

    def backward_hook_3(module, grad_in, grad_out):
        nonlocal gradients_3
        gradients_3 = grad_out[0]

    feature_maps_1, gradients_1 = None, None
    feature_maps_2, gradients_2 = None, None
    feature_maps_3, gradients_3 = None, None
    if isinstance(target_layer_name, tuple):
        target_layer = dict(model.named_modules())[target_layer_name[0]]
        target_layer.register_forward_hook(forward_hook_1)
        target_layer.register_backward_hook(backward_hook_1)

        target_layer = dict(model.named_modules())[target_layer_name[1]]
        target_layer.register_forward_hook(forward_hook_2)
        target_layer.register_backward_hook(backward_hook_2)

        target_layer = dict(model.named_modules())[target_layer_name[2]]
        target_layer.register_forward_hook(forward_hook_3)
        target_layer.register_backward_hook(backward_hook_3)
    else:
        target_layer = dict(model.named_modules())[target_layer_name]
        target_layer.register_forward_hook(forward_hook_1)
        target_layer.register_backward_hook(backward_hook_1)

    # Forward pass
    # cls_x1, x1, cls_x2, x2, cls_x3, x3, feat_3m = model(*inputs, target)  # baseline
    cm_x1, cm_x2, cm_x3, sp_x1, sp_x2, sp_x3, feat_3m, cls_score, (cls_x1, cls_x2, cls_x3) = model(*inputs)
    # if isinstance(outputs, tuple):  # Training mode
    #     outputs = outputs[0]

    loss = loss_fn(cls_x1, sp_x1, target) + loss_fn(cls_x2, sp_x2, target) + loss_fn(cls_x3, sp_x3, target)  # 交叉熵和三元组
    # loss = loss_fn(cls_x1, target) + loss_fn(cls_x2, target) + loss_fn(cls_x3, target)  # ce loss
    # loss = loss_fn(x1, target)[0]  # tripliet loss
    # loss = loss_fn(torch.cat((cm_x1, cm_x2, cm_x3), dim=0), target, camids)  # contrastive loss

    # Backward pass
    model.zero_grad()
    loss.backward()

    cam1 = compute_grad_cam(gradients_1, feature_maps_1, (inputs[0].shape[3], inputs[0].shape[2]))  #
    if feature_maps_2 is not None and feature_maps_3 is not None:
        cam2 = compute_grad_cam(gradients_2, feature_maps_2, (inputs[0].shape[3], inputs[0].shape[2]))  #
        cam3 = compute_grad_cam(gradients_3, feature_maps_3, (inputs[0].shape[3], inputs[0].shape[2]))  #
        return (cam1, cam2, cam3)
    return cam1

def compute_grad_cam(gradients, feature_maps, size):
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # Global average pooling on gradients
    cam = torch.sum(weights * feature_maps, dim=1, keepdim=True)  # Weighted sum of feature maps

    cam = F.relu(cam)  # ReLU to retain positive values only
    cam = cam[0].detach().cpu().numpy()  # Remove batch dimension and convert to numpy
    cam = cam[0]  # Remove channel dimension

    cam = cv2.resize(cam, (size[0], size[1]))  # Resize to match input dimensions
    cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))  # Normalize to [0, 1]
    return cam

def restore_img(img):
    img = img.cpu().numpy()[0]  # 每个 batch 取一个就够了，没必要看那么多
    img = img.transpose(1, 2, 0)
    restored_image = np.zeros_like(img)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    # for i in range(img[0].shape[0]):
    for j in range(3):  # 对每个通道进行还原
        restored_image[:, :, j] = img[:, :, j] * std[j] + mean[j]
    # 将像素值限制在 [0, 1] 范围内
    restored_image = np.clip(restored_image, 0, 1)
    return restored_image

def visualize_grad_cam(cam, img):
    """
    Visualize Grad-CAM heatmap over the original image.

    Args:
        cam: Grad-CAM heatmap as a numpy array.
        original_image: Original image as a numpy array (H, W, C).
    """
    restored_img1 = restore_img(img[0])
    restored_img2 = restore_img(img[1])
    restored_img3 = restore_img(img[2])
    if isinstance(cam, tuple):
        heatmap1 = cv2.applyColorMap(np.uint8(255 * cam[0]), cv2.COLORMAP_JET)
        heatmap1 = cv2.cvtColor(heatmap1, cv2.COLOR_BGR2RGB)
        superimposed_img1 = heatmap1 * 0.4 + np.asarray(restored_img1 * 255) * 0.6
        heatmap2 = cv2.applyColorMap(np.uint8(255 * cam[1]), cv2.COLORMAP_JET)
        heatmap2 = cv2.cvtColor(heatmap2, cv2.COLOR_BGR2RGB)
        superimposed_img2 = heatmap2 * 0.4 + np.asarray(restored_img2 * 255) * 0.6  # 如果是同一个分支的不同阶段，需要更改原图
        heatmap3 = cv2.applyColorMap(np.uint8(255 * cam[2]), cv2.COLORMAP_JET)
        # heatmap3 = cv2.cvtColor(heatmap3, cv2.COLOR_BGR2RGB)
        superimposed_img3 = heatmap3 * 0.4 + np.asarray(restored_img3 * 255) * 0.6
        plt.subplot(1, 3, 1)
        plt.imshow(np.uint8(superimposed_img1))
        plt.title('h1')
        plt.subplot(1, 3, 2)
        plt.imshow(np.uint8(superimposed_img2))
        plt.title('h2')
        plt.subplot(1, 3, 3)
        plt.imshow(np.uint8(superimposed_img3))
        plt.title('h3')
    else:
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        superimposed_img = heatmap * 0.4 + np.asarray(restored_img1 * 255) * 0.6
        plt.figure(1)
        plt.imshow(np.uint8(superimposed_img))
        plt.title('h1')

    # plt.axis('off')
    plt.show()


# Example usage:
# Assuming `model` is your model instance and `inputs` is a tuple of inputs (e.g., (x1, x2, x3)).
# target_layer = 'rgb_backbone.base.layer4'  # Adjust this to the layer you want to visualize
# target_class = 0  # Adjust this to the target class index
#
# cam = generate_grad_cam(model, inputs, target_layer, target_class)
# original_image = ...  # Preprocessed input image as a numpy array
# visualize_grad_cam(cam, original_image)



