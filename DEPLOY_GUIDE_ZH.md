# 裂纹识别系统 - Docker部署指南

## 1. 项目概述

本项目是一个基于PyTorch的裂纹识别系统，专为NVIDIA Jetson AGX Orin设备设计。系统包含：
- 后端：FastAPI/Python
- 前端：HTML/CSS/JS
- 数据库：MySQL
- AI模型：PyTorch

## 2. 文件结构

```
crack-detection/
├── Dockerfile              # Docker镜像配置
├── docker-compose.yml      # 容器编排配置
├── start.sh                # 启动脚本
├── requirements.txt        # Python依赖列表
├── app.py                  # 后端启动文件
├── model_path/             # 模型文件目录
│   ├── CF_M.pth           # 多任务识别模型
│   ├── CF_H_DU.pth        # DU类型检测模型
│   └── CF_H_HH.pth        # HH类型检测模型
├── static/                 # 前端静态文件
│   ├── index.html         # 前端主页
│   ├── style.css          # 样式文件
│   └── script.js          # JavaScript脚本
├── media/                  # 媒体文件目录
│   └── inspections/       # 检测图片存储
└── mysql-init/             # MySQL初始化脚本
    └── init.sql           # 数据库初始化
```

## 3. Dockerfile 详解

### 3.1 基础镜像
```dockerfile
FROM nvcr.io/nvidia/l4t-pytorch:r35.3.1-pth2.0-py3
```
- `nvcr.io/nvidia/l4t-pytorch`: NVIDIA官方Jetson PyTorch镜像
- `r35.3.1`: L4T版本，对应JetPack 5.x
- `pth2.0`: PyTorch 2.0版本
- `py3`: Python 3.x

### 3.2 系统依赖安装
```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip python3-dev \
    libjpeg-dev zlib1g-dev libpng-dev \
    mysql-client v4l-utils build-essential
```
- `python3-pip`: Python包管理工具
- `libjpeg-dev/zlib1g-dev/libpng-dev`: 图像处理依赖
- `mysql-client`: MySQL客户端工具
- `v4l-utils`: USB摄像头工具

### 3.3 环境变量配置
```dockerfile
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu
```
- `PYTHONDONTWRITEBYTECODE`: 禁止生成.pyc文件，减少磁盘IO
- `PYTHONUNBUFFERED`: 禁用缓冲输出，日志实时显示
- `CUDA_VISIBLE_DEVICES`: 指定使用GPU设备0
- `LD_LIBRARY_PATH`: 设置CUDA库路径

## 4. docker-compose.yml 详解

### 4.1 应用服务配置
```yaml
services:
  crack-detection:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: crack-detection
    ports:
      - "8000:8000"
```
- `build`: 从当前目录构建镜像
- `container_name`: 容器名称
- `ports`: 端口映射，宿主机8000→容器8000

### 4.2 USB摄像头和GPIO访问
```yaml
devices:
  - /dev/video0:/dev/video0
  - /dev/gpiochip0:/dev/gpiochip0
volumes:
  - /dev/video0:/dev/video0
```
- `devices`: 直接映射设备文件到容器内
- `volumes`: 挂载设备作为卷

### 4.3 GPU资源配置
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```
- 配置容器使用NVIDIA GPU资源

### 4.4 MySQL数据库服务
```yaml
mysql:
  image: mysql:8.0
  environment:
    - MYSQL_ROOT_PASSWORD=root@2024
    - MYSQL_USER=admin
    - MYSQL_PASSWORD=crack@2024
    - MYSQL_DATABASE=crack_db
  volumes:
    - mysql_data:/var/lib/mysql
    - ./mysql-init:/docker-entrypoint-initdb.d
```
- 使用MySQL 8.0官方镜像
- 配置数据库用户和密码
- 挂载初始化脚本目录

## 5. start.sh 详解

### 5.1 环境检查
```bash
echo "📦 检查CUDA环境..."
if command -v nvcc &> /dev/null; then
    echo "✅ CUDA编译器可用"
fi
```
检查CUDA环境是否正常

### 5.2 PyTorch检查
```bash
python3 -c "import torch; print(f'✅ PyTorch版本: {torch.__version__}'); print(f'✅ CUDA可用: {torch.cuda.is_available()}')"
```
验证PyTorch和CUDA是否正常工作

### 5.3 USB摄像头检查
```bash
if [ -e /dev/video0 ]; then
    echo "✅ USB摄像头设备存在"
fi
```
检查摄像头设备是否可用

### 5.4 启动服务
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
使用uvicorn启动FastAPI应用

## 6. 部署步骤

### 6.1 准备工作
```bash
# 1. 确保模型文件存在
ls -la model_path/
# 应包含: CF_M.pth, CF_H_DU.pth, CF_H_HH.pth

# 2. 确保前端文件存在
ls -la static/
```

### 6.2 构建镜像（在Jetson上执行）
```bash
# 进入项目目录
cd /home/jetson/crack-detection

# 构建镜像
docker-compose build

# 启动服务
docker-compose up -d
```

### 6.3 验证服务
```bash
# 查看容器状态
docker-compose ps

# 检查PyTorch CUDA
docker-compose exec crack-detection python3 -c "import torch; print(torch.cuda.is_available())"

# 测试API
curl http://localhost:8000/api/v1/health
```

## 7. 访问服务

| 服务 | 地址 | 说明 |
|------|------|------|
| 前端页面 | http://<jetson-ip>:8000 | 裂纹识别界面 |
| API文档 | http://<jetson-ip>:8000/docs | FastAPI自动生成的文档 |
| Django管理后台 | http://<jetson-ip>:8000/admin | 管理界面（如使用Django） |
| MySQL数据库 | localhost:3306 | 数据库端口 |

## 8. 注意事项

### 8.1 架构兼容性
- 此镜像专为ARM64架构设计（Jetson设备）
- 不能在x86_64架构的Windows/Linux上直接运行
- 如果需要在Windows上测试，需要使用x86_64版本的CUDA镜像

### 8.2 网络要求
- 首次构建需要从NVIDIA NGC下载约2GB的基础镜像
- 确保Jetson设备网络通畅

### 8.3 权限配置
```bash
# 如果需要访问USB设备，可能需要调整权限
sudo chmod 666 /dev/video0
sudo chmod 666 /dev/gpiochip0
```

### 8.4 性能优化
```bash
# 设置Jetson最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks
```

## 9. 常见问题

### 9.1 镜像拉取失败
```bash
# 登录NVIDIA NGC
docker login nvcr.io
# 用户名: $oauthtoken
# 密码: 从NVIDIA NGC获取的API Key
```

### 9.2 GPU不可用
```bash
# 检查NVIDIA Docker配置
docker run --rm --gpus all nvcr.io/nvidia/l4t-base:r35.3.1 nvidia-smi
```

### 9.3 摄像头无法访问
```bash
# 检查设备权限
ls -la /dev/video0
sudo chmod 666 /dev/video0
```

### 9.4 查看日志
```bash
# 查看应用日志
docker-compose logs -f crack-detection

# 查看MySQL日志
docker-compose logs -f mysql
```

## 10. 命令参考

```bash
# 构建镜像
docker-compose build

# 启动服务
docker-compose up -d

# 停止服务
docker-compose down

# 查看日志
docker-compose logs -f

# 进入容器
docker-compose exec crack-detection bash

# 查看GPU使用情况
nvidia-smi

# 备份数据库
docker-compose exec mysql mysqldump -u admin -p crack_db > backup.sql
```

---

**文档版本**: v1.0  
**创建日期**: 2024  
**适用设备**: NVIDIA Jetson AGX Orin Developer Kit
