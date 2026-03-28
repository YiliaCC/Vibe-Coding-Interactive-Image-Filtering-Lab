import cv2
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st
import math
import io

# 全局配置
st.set_page_config(
    page_title="Vibe Coding: Interactive Image Filtering Lab",
    page_icon="🎨",
    layout="wide"
)

# 辅助函数

def preprocess_image(image, max_size=800):
    """预处理图像，限制最大尺寸"""
    height, width = image.shape[:2]
    if max(height, width) > max_size:
        scale = max_size / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = cv2.resize(image, (new_width, new_height))
    return image

def to_gray(image):
    """将图像转换为灰度图"""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def calculate_fft(image):
    """计算图像的FFT并返回幅度谱和相位谱"""
    # 转换为灰度图，因为FFT通常在灰度图上进行
    gray = to_gray(image)
    
    # 计算2D快速傅里叶变换
    # 结果是一个复数数组，包含频率域信息
    f = np.fft.fft2(gray)
    
    # 将零频率分量移到频谱中心
    # 这使得低频分量位于图像中心，高频分量位于边缘
    fshift = np.fft.fftshift(f)
    
    # 计算幅度谱（取绝对值并进行对数变换以增强可视化效果）
    # 对数变换公式：log(1 + |fshift|)
    magnitude_spectrum = np.log(np.abs(fshift) + 1)
    
    # 计算相位谱（取复数的角度）
    phase_spectrum = np.angle(fshift)
    
    return fshift, magnitude_spectrum, phase_spectrum

def ideal_low_pass_filter(shape, cutoff):
    """创建理想低通滤波器"""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    
    # 生成低通滤波器掩膜
    for i in range(rows):
        for j in range(cols):
            if math.sqrt((i - crow)**2 + (j - ccol)**2) <= cutoff:
                mask[i, j] = 1
    
    return mask

def apply_filter(image, filter_type, kernel_size=3, sigma=1):
    """应用不同类型的空间域滤波器"""
    gray = to_gray(image)
    
    if filter_type == "Box Filter":
        return cv2.blur(gray, (kernel_size, kernel_size))
    elif filter_type == "Gaussian Filter":
        return cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)
    elif filter_type == "Median Filter":
        return cv2.medianBlur(gray, kernel_size)
    elif filter_type == "Sobel X":
        return cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=kernel_size)
    elif filter_type == "Sobel Y":
        return cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=kernel_size)
    elif filter_type == "Sobel Combined":
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=kernel_size)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=kernel_size)
        return np.sqrt(sobelx**2 + sobely**2)
    return gray

def calculate_gradient(roi):
    """计算ROI区域的梯度"""
    # 转换为灰度图
    gray = to_gray(roi)
    
    # 使用Sobel算子计算梯度
    # 参数说明：
    # - gray: 输入灰度图像
    # - cv2.CV_64F: 输出数据类型，使用64位浮点型以避免溢出
    # - 1, 0: 计算x方向的梯度（水平方向）
    # - 0, 1: 计算y方向的梯度（垂直方向）
    # - ksize=3: Sobel核的大小
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # 计算梯度幅值
    # 公式：magnitude = sqrt(gx^2 + gy^2)
    magnitude = np.sqrt(gx**2 + gy**2)
    
    # 计算梯度方向
    # 使用arctan2函数计算角度，范围为[-π, π]
    # 然后转换为度数，范围为[-180, 180]
    angle = np.arctan2(gy, gx) * 180 / np.pi  # 转换为角度
    
    return gx, gy, magnitude, angle

def visualize_gradient(roi, magnitude, angle):
    """可视化梯度方向"""
    height, width = roi.shape[:2]
    result = cv2.cvtColor(to_gray(roi), cv2.COLOR_GRAY2BGR)
    
    # 绘制梯度方向
    step = max(1, min(height, width) // 20)
    for i in range(0, height, step):
        for j in range(0, width, step):
            if magnitude[i, j] > 10:  # 只绘制梯度较大的点
                theta = angle[i, j] * np.pi / 180
                length = min(10, magnitude[i, j] / 10)
                dx = int(length * np.cos(theta))
                dy = int(length * np.sin(theta))
                cv2.arrowedLine(result, (j, i), (j + dx, i + dy), (0, 0, 255), 1)
    
    return result

# Streamlit 页面布局
st.title("Vibe Coding: Interactive Image Filtering Lab")

# 侧边栏
with st.sidebar:
    st.header("Control Panel")
    
    # 图像上传
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    
    # 功能模块选择
    module = st.selectbox(
        "Select Module",
        ["Spatial Domain Filtering", "Gradient Orientation Demo", "Frequency Domain Filtering"]
    )
    
    # 重置按钮
    if st.button("Reset"):
        # 重置所有会话状态
        for key in st.session_state.keys():
            del st.session_state[key]
        st.experimental_rerun()

# 主内容区域
if uploaded_file is not None:
    # 读取图像
    image = np.array(Image.open(uploaded_file))
    # 转换颜色空间
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # 预处理图像
    image = preprocess_image(image)
    
    # 全局变量
    original_image = image.copy()
    
    # 下载处理结果按钮
    def download_image(img, filename):
        """将图像转换为可下载格式"""
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        buffer = io.BytesIO()
        img_pil.save(buffer, format="PNG")
        buffer.seek(0)
        return buffer
    
    # 模块一：空间域滤波器比较
    if module == "Spatial Domain Filtering":
        st.header("Spatial Domain Filtering")
        
        # 滤波器选择
        filter_type = st.selectbox(
            "Select Filter",
            ["Box Filter", "Gaussian Filter", "Median Filter", "Sobel X", "Sobel Y", "Sobel Combined"]
        )
        
        # 核大小调整
        kernel_size = st.slider("Kernel Size", 3, 15, 3, step=2)
        
        # 高斯滤波器的sigma调整
        sigma = 1.0
        if filter_type == "Gaussian Filter":
            sigma = st.slider("Sigma", 0.1, 5.0, 1.0, step=0.1)
        
        # 应用滤波器
        filtered_image = apply_filter(image, filter_type, kernel_size, sigma)
        
        # 显示结果
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col2:
            st.subheader(f"{filter_type} Result")
            # 处理Sobel结果的显示
            if "Sobel" in filter_type:
                # 归一化Sobel结果以便显示
                filtered_image = cv2.normalize(filtered_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            st.image(filtered_image, use_container_width=True, clamp=True)
        
        # 下载按钮
        st.download_button(
            label="Download Filtered Image",
            data=download_image(cv2.cvtColor(filtered_image, cv2.COLOR_GRAY2BGR), "filtered_image.png"),
            file_name="filtered_image.png",
            mime="image/png"
        )
        
        # 滤波器特性说明
        st.subheader("Filter Characteristics")
        if filter_type == "Box Filter":
            st.markdown("**Box Filter (Mean Filter):** Simple averaging filter that blurs the image. Larger kernel sizes result in more blurring.")
        elif filter_type == "Gaussian Filter":
            st.markdown("**Gaussian Filter:** Blurs the image while preserving edges better than box filter. Sigma controls the spread of the Gaussian kernel.")
        elif filter_type == "Median Filter":
            st.markdown("**Median Filter:** Excellent for removing salt-and-pepper noise. Replaces each pixel with the median value in its neighborhood.")
        elif "Sobel" in filter_type:
            if filter_type == "Sobel X":
                st.markdown("**Sobel X:** Detects horizontal edges by computing gradient in the x-direction.")
            elif filter_type == "Sobel Y":
                st.markdown("**Sobel Y:** Detects vertical edges by computing gradient in the y-direction.")
            else:
                st.markdown("**Sobel Combined:** Combines x and y gradients to detect edges in all directions.")
    
    # 模块二：图像梯度方向演示
    elif module == "Gradient Orientation Demo":
        st.header("Gradient Orientation Demo")
        
        # 使用滑块定义ROI
        st.subheader("Define ROI using sliders")
        
        # 获取图像尺寸
        height, width = image.shape[:2]
        
        # 创建滑块来定义ROI
        col1, col2 = st.columns(2)
        with col1:
            x = st.slider("ROI X (left)", 0, width-1, width//4)
            y = st.slider("ROI Y (top)", 0, height-1, height//4)
        with col2:
            roi_width = st.slider("ROI Width", 10, width-x, min(200, width-x))
            roi_height = st.slider("ROI Height", 10, height-y, min(200, height-y))
        
        # 确保ROI在图像范围内
        x = max(0, x)
        y = max(0, y)
        roi_width = min(roi_width, width - x)
        roi_height = min(roi_height, height - y)
        
        if roi_width > 0 and roi_height > 0:
            # 提取ROI
            roi = image[y:y+roi_height, x:x+roi_width]
            
            # 计算梯度
            gx, gy, magnitude, angle = calculate_gradient(roi)
            
            # 可视化梯度方向
            gradient_visualization = visualize_gradient(roi, magnitude, angle)
            
            # 显示结果
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image with ROI")
                # 在原图上绘制ROI框
                image_with_roi = image.copy()
                cv2.rectangle(image_with_roi, (x, y), (x+roi_width, y+roi_height), (0, 255, 0), 2)
                st.image(cv2.cvtColor(image_with_roi, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col2:
                st.subheader("Gradient Orientation")
                st.image(cv2.cvtColor(gradient_visualization, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # 显示梯度直方图
            st.subheader("Gradient Direction Histogram")
            # 准备直方图数据
            angles = angle.flatten()
            # 将角度转换到0-360范围
            angles = (angles + 360) % 360
            
            # 创建直方图
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.hist(angles, bins=36, range=(0, 360))
            ax.set_xlabel('Gradient Direction (degrees)')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Gradient Directions')
            ax.set_xticks(np.arange(0, 361, 45))
            st.pyplot(fig)
            
            # 下载按钮
            st.download_button(
                label="Download Gradient Visualization",
                data=download_image(gradient_visualization, "gradient_visualization.png"),
                file_name="gradient_visualization.png",
                mime="image/png"
            )
            
            # 实验报告辅助文本
            st.markdown("### Experiment Conclusion")
            st.markdown("The gradient orientation visualization shows the direction of intensity changes in the selected ROI.")
            st.markdown("The histogram displays the distribution of gradient directions, which can help identify dominant edge orientations in the image.")
    
    # 模块三：频率域滤波与谱图分析
    elif module == "Frequency Domain Filtering":
        st.header("Frequency Domain Filtering & FFT Analysis")
        
        # 子功能A: 频谱图绘制
        st.subheader("FFT Spectrum Analysis")
        
        # 计算FFT
        fshift, magnitude_spectrum, phase_spectrum = calculate_fft(image)
        
        # 显示频谱图
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Magnitude Spectrum")
            # 使用 matplotlib 绘制幅度谱
            fig, ax = plt.subplots(figsize=(10, 6))
            im = ax.imshow(magnitude_spectrum, cmap='gray')
            ax.set_title('Log-scaled Magnitude Spectrum')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        with col2:
            st.subheader("Phase Spectrum")
            # 使用 matplotlib 绘制相位谱
            fig, ax = plt.subplots(figsize=(10, 6))
            im = ax.imshow(phase_spectrum, cmap='gray')
            ax.set_title('Phase Spectrum')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        
        # 子功能B: 几何变换对频谱的影响
        st.subheader("Geometric Transformations & Spectrum Effects")
        
        # 变换参数
        col1, col2, col3 = st.columns(3)
        with col1:
            dx = st.slider("Translation X", -50, 50, 0)
            dy = st.slider("Translation Y", -50, 50, 0)
        with col2:
            rotation = st.slider("Rotation Angle", -180, 180, 0)
        with col3:
            scaling = st.slider("Scaling Factor", 0.5, 2.0, 1.0, step=0.1)
        
        # 应用变换
        transformed_image = image.copy()
        
        # 平移
        if dx != 0 or dy != 0:
            rows, cols = transformed_image.shape[:2]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            transformed_image = cv2.warpAffine(transformed_image, M, (cols, rows))
        
        # 旋转
        if rotation != 0:
            rows, cols = transformed_image.shape[:2]
            M = cv2.getRotationMatrix2D((cols/2, rows/2), rotation, 1)
            transformed_image = cv2.warpAffine(transformed_image, M, (cols, rows))
        
        # 缩放
        if scaling != 1.0:
            transformed_image = cv2.resize(transformed_image, None, fx=scaling, fy=scaling)
            # 保持与原图相同大小
            transformed_image = preprocess_image(transformed_image, max_size=max(image.shape[:2]))
        
        # 计算变换后图像的FFT
        _, transformed_magnitude, _ = calculate_fft(transformed_image)
        
        # 显示变换结果和频谱
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Transformed Image")
            st.image(cv2.cvtColor(transformed_image, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col2:
            st.subheader("Transformed Magnitude Spectrum")
            # 使用 matplotlib 绘制变换后的幅度谱
            fig, ax = plt.subplots(figsize=(10, 6))
            im = ax.imshow(transformed_magnitude, cmap='gray')
            ax.set_title('Transformed Magnitude Spectrum')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        
        # 实验现象说明
        st.subheader("Observation")
        if dx != 0 or dy != 0:
            st.markdown("**Translation Effect:** The magnitude spectrum remains unchanged, but the phase spectrum changes.")
        if rotation != 0:
            st.markdown(f"**Rotation Effect:** The spectrum rotates by the same angle ({rotation} degrees) as the image.")
        if scaling != 1.0:
            if scaling > 1.0:
                st.markdown("**Scaling Effect:** Image magnification results in spectrum contraction.")
            else:
                st.markdown("**Scaling Effect:** Image reduction results in spectrum expansion.")
        
        # 滤波操作
        st.subheader("Frequency Domain Filtering")
        
        # 理想低通滤波器
        cutoff = st.slider("Cutoff Frequency (D0)", 10, 200, 50)
        
        # 计算FFT
        gray = to_gray(image)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        
        # 创建低通滤波器
        rows, cols = gray.shape
        mask = ideal_low_pass_filter((rows, cols), cutoff)
        
        # 应用滤波器
        fshift_filtered = fshift * mask
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        # 取实部并归一化到 0-255 范围
        img_back = np.real(img_back)
        img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # 显示结果
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Grayscale")
            st.image(gray, use_container_width=True, clamp=True)
        with col2:
            st.subheader("Low Pass Filtered")
            st.image(img_back, use_container_width=True, clamp=True)
        
        # 下载按钮
        st.download_button(
            label="Download Filtered Image",
            data=download_image(cv2.cvtColor(img_back, cv2.COLOR_GRAY2BGR), "frequency_filtered.png"),
            file_name="frequency_filtered.png",
            mime="image/png"
        )
        
        # 实验报告辅助文本
        st.markdown("### Experiment Conclusion")
        st.markdown("Frequency domain filtering allows for more flexible and powerful image processing operations.")
        st.markdown("The ideal low pass filter demonstrates how high-frequency components (edges and details) can be removed to blur the image.")
        st.markdown("Geometric transformations of the image result in predictable changes in the frequency domain, which is crucial for understanding image processing principles.")

