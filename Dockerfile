# 基于NVIDIA Jetson JetPack 5.x的基础镜像
# L4T R35.x对应JetPack 5.x，Ubuntu 20.04，CUDA 11.4
FROM nvcr.io/nvidia/l4t-pytorch:r35.3.1-pth2.0-py3

# 设置维护者信息
LABEL maintainer="Crack Detection System"
LABEL version="1.0"
LABEL description="裂纹识别系统 - Jetson AGX Orin专用镜像"

# 设置工作目录
WORKDIR /app

# 安装系统依赖
# libjpeg-dev, zlib1g-dev, libpng-dev: 图像处理依赖
# mysql-client: MySQL客户端
# v4l-utils: USB摄像头工具
# python3-pip: Python包管理
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    libjpeg-dev \
    zlib1g-dev \
    libpng-dev \
    mysql-client \
    v4l-utils \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 升级pip和相关工具
RUN python3 -m pip install --upgrade pip setuptools wheel

# 安装PyTorch和TorchVision（基础镜像已包含，这里确保版本正确）
RUN pip3 install torch==2.0.0 torchvision==0.15.1 \
    --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v51

# 复制requirements.txt并安装Python依赖
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 设置环境变量
# PYTHONDONTWRITEBYTECODE: 禁止生成.pyc文件
# PYTHONUNBUFFERED: 禁用Python缓冲输出
# CUDA_VISIBLE_DEVICES: 指定使用的GPU设备
# LD_LIBRARY_PATH: 设置CUDA库路径
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH

# 创建必要的目录并设置权限
# media/inspections: 存放检测图片
# static: 存放静态文件（前端HTML/CSS/JS）
# model_path: 存放PyTorch模型文件
RUN mkdir -p /app/media/inspections \
    && mkdir -p /app/static \
    && mkdir -p /app/model_path \
    && chmod -R 755 /app \
    && chmod +x /app/start.sh

# 暴露端口（FastAPI默认端口）
EXPOSE 8000

# 设置启动命令
CMD ["bash", "/app/start.sh"]