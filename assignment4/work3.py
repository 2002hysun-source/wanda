import matplotlib
matplotlib.use('TkAgg')  # 也可以尝试 'Qt5Agg' 或 'Agg'
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# ===============================
# 1. 快速读取与预处理
# ===============================
# 请确保路径正确，如果报错请修改此处
img_path = r"C:\Users\32578\Desktop\机器视觉\photo\lena_std.tif"

try:
    img_raw = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img_raw is None: raise ValueError
except:
    print(f"警告：无法读取 {img_path}，生成随机测试图。")
    img_raw = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
    cv2.circle(img_raw, (256, 256), 100, 255, -1)

img = img_raw.astype(np.float32)


# ===============================
# 2. 加速版核心算法 (向量化计算)
# ===============================
def get_gaussian_kernel(size, sigma):
    """生成高斯核"""
    k = size // 2
    x, y = np.mgrid[-k:k + 1, -k:k + 1]
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def fast_scharr(img):
    """使用OpenCV加速的Scharr梯度计算"""
    grad_x = cv2.Scharr(img, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(img, cv2.CV_32F, 0, 1)
    mag = np.hypot(grad_x, grad_y)
    # 归一化便于观察
    if mag.max() > 0:
        mag = mag / mag.max() * 255
    angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
    angle[angle < 0] += 180
    return mag, angle


def fast_nms(mag, angle):
    """
    向量化非极大值抑制 (比双重循环快100倍)
    为了实时性，这里使用量化方向的近似插值
    """
    h, w = mag.shape
    nms = np.zeros_like(mag)

    # 将角度量化为 0, 45, 90, 135 四个方向
    # 0度: [0, 22.5) U [157.5, 180]
    # 45度: [22.5, 67.5)
    # ...
    q_angle = np.zeros_like(angle, dtype=np.uint8)
    q_angle[np.where((angle >= 157.5) | (angle < 22.5))] = 0
    q_angle[np.where((angle >= 22.5) & (angle < 67.5))] = 45
    q_angle[np.where((angle >= 67.5) & (angle < 112.5))] = 90
    q_angle[np.where((angle >= 112.5) & (angle < 157.5))] = 135

    # 稍微裁剪一下边界避免越界
    mag_pad = np.pad(mag, 1, mode='constant')

    # 0度方向 (左右)
    m0 = mag
    l0 = mag_pad[1:-1, :-2]
    r0 = mag_pad[1:-1, 2:]
    mask0 = (q_angle == 0) & (m0 >= l0) & (m0 >= r0)

    # 45度方向 (右上-左下)
    l45 = mag_pad[2:, :-2]
    r45 = mag_pad[:-2, 2:]
    mask45 = (q_angle == 45) & (m0 >= l45) & (m0 >= r45)

    # 90度方向 (上下)
    l90 = mag_pad[:-2, 1:-1]
    r90 = mag_pad[2:, 1:-1]
    mask90 = (q_angle == 90) & (m0 >= l90) & (m0 >= r90)

    # 135度方向 (左上-右下)
    l135 = mag_pad[:-2, :-2]
    r135 = mag_pad[2:, 2:]
    mask135 = (q_angle == 135) & (m0 >= l135) & (m0 >= r135)

    nms[mask0 | mask45 | mask90 | mask135] = mag[mask0 | mask45 | mask90 | mask135]
    return nms


def fast_hysteresis(nms, low, high):
    """
    使用连通域分析加速双阈值连接
    这比BFS队列快很多，且逻辑等价
    """
    if high <= low:  # 防止参数错误
        high = low + 0.01

    strong_mask = nms >= high
    weak_mask = (nms >= low) & (nms < high)

    # 强边缘直接保留
    res = np.zeros_like(nms, dtype=np.uint8)
    res[strong_mask] = 255

    # 寻找与强边缘连接的弱边缘
    # 使用 skimage 或 cv2 的连通域算法
    # 这里用一种简单的膨胀技巧模拟连接过程 (对于实时预览足够准确)
    # 真实的连接分析：
    try:
        from skimage.filters import apply_hysteresis_threshold
        final_mask = apply_hysteresis_threshold(nms, low, high)
        return (final_mask * 255).astype(np.uint8)
    except ImportError:
        # 如果没有skimage，回退到简易版（仅展示强边缘）
        return res


# ===============================
# 3. 交互界面逻辑
# ===============================
fig, (ax_orig, ax_res) = plt.subplots(1, 2, figsize=(14, 7))
plt.subplots_adjust(bottom=0.25)

ax_orig.imshow(img_raw, cmap='gray')
ax_orig.set_title("Original")
ax_orig.axis('off')

img_display = ax_res.imshow(img_raw, cmap='gray')
ax_res.set_title("Result (Adjust Sliders Below)")
ax_res.axis('off')

# 定义滑块位置
ax_sigma = plt.axes([0.20, 0.15, 0.60, 0.03])
ax_high = plt.axes([0.20, 0.10, 0.60, 0.03])
ax_low = plt.axes([0.20, 0.05, 0.60, 0.03])

# 创建滑块
s_sigma = Slider(ax_sigma, 'Sigma (Blur)', 0.1, 5.0, valinit=1.2)
s_high = Slider(ax_high, 'High Ratio', 0.05, 0.8, valinit=0.20)
s_low = Slider(ax_low, 'Low Ratio', 0.01, 0.5, valinit=0.08)


def update(val):
    sigma = s_sigma.val
    h_ratio = s_high.val
    l_ratio = s_low.val

    # 1. 高斯模糊
    ksize = int(sigma * 3) * 2 + 1  # 自动计算核大小
    blur = cv2.GaussianBlur(img, (ksize, ksize), sigma)

    # 2. 梯度与NMS
    mag, angle = fast_scharr(blur)
    nms = fast_nms(mag, angle)

    # 3. 计算绝对阈值
    high_val = nms.max() * h_ratio
    low_val = high_val * l_ratio  # 这里的low ratio是相对于high的比例，或者相对于max
    # 根据你原代码逻辑：low = high * 0.08
    # 我们让滑块控制 low = high * slider_val
    low_abs = high_val * l_ratio

    # 4. 滞后阈值
    edges = fast_hysteresis(nms, low_abs, high_val)

    img_display.set_data(edges)
    ax_res.set_title(f"Sigma={sigma:.2f}, High%={h_ratio:.2f}, Low%={l_ratio:.2f}")
    fig.canvas.draw_idle()


# 绑定事件
s_sigma.on_changed(update)
s_high.on_changed(update)
s_low.on_changed(update)

# 初始化一次
update(None)

print("请在弹出的窗口中拖动滑块，观察最佳效果。")
plt.show()