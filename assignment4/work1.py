import matplotlib
matplotlib.use('TkAgg')  # 也可以尝试 'Qt5Agg' 或 'Agg'
import matplotlib.pyplot as plt
import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# ==============================
# 1. 读取图像（灰度）
# ==============================
img_path = r"C:\Users\32578\Desktop\lena_std.tif"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("图像读取失败，请检查路径")

img = img.astype(np.float32)

# ==============================
# 2. 高斯滤波
# ==============================
def gaussian_kernel(size=5, sigma=1.4):
    k = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            x, y = i - k, j - k
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel

def convolve(img, kernel):
    h, w = img.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    result = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            result[i, j] = np.sum(region * kernel)
    return result

gaussian = gaussian_kernel(5, 1.4)
img_blur = convolve(img, gaussian)

# ==============================
# 3. Sobel 梯度
# ==============================
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

sobel_y = np.array([[ 1,  2,  1],
                    [ 0,  0,  0],
                    [-1, -2, -1]], dtype=np.float32)

grad_x = convolve(img_blur, sobel_x)
grad_y = convolve(img_blur, sobel_y)

gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
gradient_magnitude = gradient_magnitude / gradient_magnitude.max() * 255

gradient_direction = np.arctan2(grad_y, grad_x)

# ==============================
# 4. 非极大值抑制（NMS）
# ==============================
def non_maximum_suppression(mag, angle):
    h, w = mag.shape
    nms = np.zeros((h, w), dtype=np.float32)

    angle = angle * 180.0 / np.pi
    angle[angle < 0] += 180

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            q = r = 0

            # 判断梯度方向
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = mag[i, j+1]
                r = mag[i, j-1]
            elif (22.5 <= angle[i,j] < 67.5):
                q = mag[i+1, j-1]
                r = mag[i-1, j+1]
            elif (67.5 <= angle[i,j] < 112.5):
                q = mag[i+1, j]
                r = mag[i-1, j]
            elif (112.5 <= angle[i,j] < 157.5):
                q = mag[i-1, j-1]
                r = mag[i+1, j+1]

            if mag[i, j] >= q and mag[i, j] >= r:
                nms[i, j] = mag[i, j]
            else:
                nms[i, j] = 0

    return nms

nms = non_maximum_suppression(gradient_magnitude, gradient_direction)

# ==============================
# 5. 双阈值
# ==============================
def double_threshold(img, low, high):
    strong = 255
    weak = 75

    res = np.zeros_like(img)
    strong_i, strong_j = np.where(img >= high)
    weak_i, weak_j = np.where((img >= low) & (img < high))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak
    return res, weak, strong

dt, weak, strong = double_threshold(nms, low=40, high=100)

# ==============================
# 6. 滞后阈值连接
# ==============================
def hysteresis(img, weak, strong):
    h, w = img.shape
    for i in range(1, h-1):
        for j in range(1, w-1):
            if img[i, j] == weak:
                if np.any(img[i-1:i+2, j-1:j+2] == strong):
                    img[i, j] = strong
                else:
                    img[i, j] = 0
    return img

canny_manual = hysteresis(dt, weak, strong)

# ==============================
# 7. OpenCV Canny
# ==============================
canny_opencv = cv2.Canny(img.astype(np.uint8), 40, 100)

# ==============================
# 8. 结果对比显示
# ==============================
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Manual Canny")
plt.imshow(canny_manual, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("OpenCV Canny")
plt.imshow(canny_opencv, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
