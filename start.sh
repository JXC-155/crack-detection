#!/bin/bash

# 裂纹识别系统启动脚本
# 功能：初始化环境、检查依赖、启动后端服务

echo "======================================"
echo "  裂纹识别系统 - 启动脚本"
echo "  Jetson AGX Orin - Docker环境"
echo "  JetPack 5.x / CUDA 11.4 / PyTorch 2.0"
echo "======================================"

# 设置环境变量
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH

# 检查CUDA环境
echo ""
echo "📦 检查CUDA环境..."
if command -v nvcc &> /dev/null; then
    echo "✅ CUDA编译器可用"
    nvcc --version | head -1
else
    echo "⚠️  警告: CUDA编译器未找到"
fi

# 检查PyTorch
echo ""
echo "📦 检查PyTorch..."
python3 -c "import torch; print(f'✅ PyTorch版本: {torch.__version__}'); print(f'✅ CUDA可用: {torch.cuda.is_available()}')"

# 检查USB摄像头
echo ""
echo "📦 检查USB摄像头..."
if [ -e /dev/video0 ]; then
    echo "✅ USB摄像头设备存在 (/dev/video0)"
    # 尝试获取摄像头信息
    if command -v v4l2-ctl &> /dev/null; then
        v4l2-ctl --device=/dev/video0 --info 2>/dev/null || echo "⚠️  无法获取摄像头信息"
    fi
else
    echo "⚠️  警告: USB摄像头设备未找到 (/dev/video0)"
fi

# 检查模型文件
echo ""
echo "📦 检查模型文件..."
MODEL_FILES=("CF_M.pth" "CF_H_DU.pth" "CF_H_HH.pth")
for model in "${MODEL_FILES[@]}"; do
    if [ -f "/app/model_path/$model" ]; then
        echo "✅ $model 存在"
    else
        echo "⚠️  警告: $model 未找到"
    fi
done

# 创建必要的目录
echo ""
echo "📦 创建必要目录..."
mkdir -p /app/media/inspections /app/static/images /app/logs

# 检查数据库连接（可选）
echo ""
echo "📦 检查数据库连接..."
if [ -n "$MYSQL_HOST" ]; then
    mysql -h "$MYSQL_HOST" -u "$MYSQL_USER" -p"$MYSQL_PASSWORD" -e "SELECT 1" 2>/dev/null && echo "✅ 数据库连接成功" || echo "⚠️  数据库连接失败"
fi

# 启动后端服务
echo ""
echo "🚀 启动裂纹识别系统后端服务..."
echo "服务端口: 8000"
echo "前端访问: http://<jetson-ip>:8000"

# 使用uvicorn启动FastAPI应用（如果使用Flask请修改为flask run）
cd /app
uvicorn app:app --host 0.0.0.0 --port 8000 --reload