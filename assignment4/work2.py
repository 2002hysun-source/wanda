import matplotlib
matplotlib.use('TkAgg')  # 也可以尝试 'Qt5Agg' 或 'Agg'
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# ===============================
# 1. 读取图像（支持中文路径）
# ===============================
img_path = r"C:\Users\32578\Desktop\机器视觉\photo\lena_std.tif"
img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8),
                   cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("图像读取失败")

img = img.astype(np.float32)

# ===============================
# 2. 高斯滤波
# ===============================
def gaussian_kernel(size=5, sigma=1.2):
    k = size // 2
    kernel = np.zeros((size, size), np.float32)
    for i in range(size):
        for j in range(size):
            x, y = i - k, j - k
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()

def convolve(img, kernel):
    h, w = img.shape
    kh, kw = kernel.shape
    pad = kh // 2
    padded = np.pad(img, pad, mode='edge')
    out = np.zeros_like(img)
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(
                padded[i:i+kh, j:j+kw] * kernel
            )
    return out

blur = convolve(img, gaussian_kernel())

# ===============================
# 3. Scharr 梯度
# ===============================
def scharr_gradients(img):
    kx = np.array([[-3, 0, 3],
                   [-10, 0, 10],
                   [-3, 0, 3]], np.float32)
    ky = np.array([[3, 10, 3],
                   [0, 0, 0],
                   [-3, -10, -3]], np.float32)
    gx = convolve(img, kx)
    gy = convolve(img, ky)
    mag = np.hypot(gx, gy)
    mag = mag / mag.max() * 255
    angle = np.arctan2(gy, gx)
    return mag, angle

mag, angle = scharr_gradients(blur)

# ===============================
# 4. 插值版非极大值抑制
# ===============================
def non_maximum_suppression(mag, angle):
    h, w = mag.shape
    out = np.zeros_like(mag)
    angle = angle * 180 / np.pi
    angle[angle < 0] += 180

    for i in range(1, h-1):
        for j in range(1, w-1):
            a = angle[i, j]
            m = mag[i, j]

            if 0 <= a < 45:
                t = np.tan(np.deg2rad(a))
                q = (1-t)*mag[i, j+1] + t*mag[i-1, j+1]
                r = (1-t)*mag[i, j-1] + t*mag[i+1, j-1]
            elif 45 <= a < 90:
                t = 1/np.tan(np.deg2rad(a))
                q = (1-t)*mag[i-1, j] + t*mag[i-1, j+1]
                r = (1-t)*mag[i+1, j] + t*mag[i+1, j-1]
            elif 90 <= a < 135:
                t = 1/np.tan(np.deg2rad(a))
                q = (1-t)*mag[i-1, j] + t*mag[i-1, j-1]
                r = (1-t)*mag[i+1, j] + t*mag[i+1, j+1]
            else:
                t = np.tan(np.deg2rad(a))
                q = (1-t)*mag[i, j-1] + t*mag[i-1, j-1]
                r = (1-t)*mag[i, j+1] + t*mag[i+1, j+1]

            if m >= q and m >= r:
                out[i, j] = m
    return out

nms = non_maximum_suppression(mag, angle)

# ===============================
# 5. 自适应双阈值
# ===============================
high = nms.max() * 0.20
low = high * 0.08

# ===============================
# 6. BFS 滞后阈值
# ===============================
def hysteresis(img, low, high):
    h, w = img.shape
    res = np.zeros((h, w), np.uint8)
    strong = img >= high
    weak = (img >= low) & (img < high)
    res[strong] = 255

    visited = np.zeros_like(img, bool)
    q = deque(zip(*np.where(strong)))

    while q:
        x, y = q.popleft()
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < h and 0 <= ny < w:
                    if weak[nx, ny] and not visited[nx, ny]:
                        res[nx, ny] = 255
                        visited[nx, ny] = True
                        q.append((nx, ny))
    return res

canny_manual = hysteresis(nms, low, high)

# ===============================
# 7. OpenCV Canny
# ===============================
canny_cv = cv2.Canny(img.astype(np.uint8), 40, 100)

# ===============================
# 8. 结果对比
# ===============================
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Manual Canny (Improved)")
plt.imshow(canny_manual, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("OpenCV Canny")
plt.imshow(canny_cv, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
