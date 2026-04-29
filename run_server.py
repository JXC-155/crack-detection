

# !/usr/bin/env python3
import os
import sys
import subprocess
import time
import webbrowser
from threading import Thread
import socket

CONDA_ENV_NAME = "cam"  # Conda环境名称
DJANGO_PROJECT_PATH = "/media/jiaxichen/SSD128/home/jetson/Desktop/Crack_integration"  # Django项目路径
ACTIVATE_PATH = "/home/jiaxichen/miniconda3/bin/activate"  # conda activate项目路径
PORT = 5173  # Django运行端口
RUNSERVER_COMMAND = f'''
cd {DJANGO_PROJECT_PATH}
source {ACTIVATE_PATH} {CONDA_ENV_NAME}
python manage.py runserver
'''


# ====================

def initialize_conda():
    """初始化conda环境"""
    # 尝试自动检测conda路径
    try:
        result = subprocess.run(
            ["conda", "info", "--base"],
            capture_output=True, text=True, check=True
        )
        conda_base = result.stdout.strip()
        conda_sh_path = os.path.join(conda_base, "etc", "profile.d", "conda.sh")

        if os.path.exists(conda_sh_path):
            print(f"✓ 使用conda基础路径: {conda_base}")
            # 加载conda初始化脚本
            init_cmd = f"source {conda_sh_path} && conda shell.bash hook"
            subprocess.run(init_cmd, shell=True, executable="/bin/bash", check=True)
            return True
    except:
        pass

    # 回退到常见路径
    conda_paths = [
        os.path.expanduser("~/anaconda3/etc/profile.d/conda.sh"),
        os.path.expanduser("~/miniconda3/etc/profile.d/conda.sh"),
        "/opt/anaconda3/etc/profile.d/conda.sh",
        "/opt/miniconda3/etc/profile.d/conda.sh"
    ]

    for path in conda_paths:
        if os.path.exists(path):
            print(f"✓ 使用conda初始化脚本: {path}")
            init_cmd = f"source {path} && conda shell.bash hook"
            subprocess.run(init_cmd, shell=True, executable="/bin/bash", check=True)
            return True

    print("❌ 找不到conda初始化脚本")
    return False


def activate_conda_env():
    """激活conda虚拟环境"""
    try:
        # 初始化conda
        if not initialize_conda():
            print("⚠️ 尝试直接激活环境（可能失败）")

        # 激活环境
        print(f"⌛ 激活 conda 环境: {CONDA_ENV_NAME}")
        activation_cmd = f"conda activate {CONDA_ENV_NAME}"
        subprocess.run(activation_cmd, shell=True, check=True, executable="/bin/bash")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Conda激活错误: {e.stderr}")
        # 尝试备用方法
        try:
            print("⚠️ 尝试备用激活方法: 'source /home/jiaxichen/miniconda3/bin/activate'")
            subprocess.run(f"source activate {CONDA_ENV_NAME}",
                           shell=True, executable="/bin/bash", check=True)
            return True
        except:
            print(f"❌ 备用激活方法失败")
            return False


def run_django_server():
    """运行Django服务器"""
    os.chdir(DJANGO_PROJECT_PATH)
    print(f"🚀 启动Django服务器 (端口: {PORT})")

    # 在后台线程中运行服务器
    def server_thread():
        #subprocess.run(["python", "manage.py", "runserver", str(PORT)],stdout=sys.stdout, stderr=subprocess.STDOUT)
        subprocess.run(RUNSERVER_COMMAND,shell = True , executable = '/bin/bash',stdout=sys.stdout, stderr=subprocess.STDOUT)
    #if not activate_conda_env():
    #    print("❌ 无法激活conda环境，尝试手动激活:")
    #    print(f"  1. 运行: conda activate {CONDA_ENV_NAME}")
    #    print(f"  2. 然后手动启动Django: python manage.py runserver {PORT}")
    #    sys.exit(1)
    Thread(target=server_thread, daemon=True).start()

    # 等待服务器启动 - 使用socket检查端口
    print("⏳ 等待服务器启动...", end="", flush=True)
    for _ in range(30):  # 最多等待30秒
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1)
                if s.connect_ex(('127.0.0.1', PORT)) == 0:
                    print("\n✅ Django服务器已就绪")
                    return True
        except:
            pass
        print(".", end="", flush=True)
        time.sleep(1)
    print("\n⚠️ 服务器启动可能超时，请手动检查")
    return False


def open_browser():
    """在浏览器中打开页面"""
    url = f"http://127.0.0.1:{PORT}"
    print(f"\n🌐 在浏览器中打开: {url}")

    #time.sleep(10)

    # 尝试多种方式打开浏览器
    try:
        subprocess.run(['chromium-browser',url],stderr=subprocess.DEVNULL,stdout=subprocess.PIPE)
        #browser = webbrowser.get()
        #browser.open_new(url)
    except webbrowser.Error:
        print("⚠️ 无法自动打开浏览器，请手动访问上述URL")


def main():
    print("=" * 50)
    print(f"🚀 Django项目启动器 - {CONDA_ENV_NAME}环境")
    print("=" * 50)

    # 激活conda环境
    #if not activate_conda_env():
    #    print("❌ 无法激活conda环境，尝试手动激活:")
    #    print(f"  1. 运行: conda activate {CONDA_ENV_NAME}")
    #    print(f"  2. 然后手动启动Django: python manage.py runserver {PORT}")
    #    sys.exit(1)

    # 运行Django服务器
    if run_django_server():
        # 打开浏览器
        open_browser()

        # 保持脚本运行直到用户中断
        try:
            print("\n🛑 按 Ctrl+C 停止服务器")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n👋 服务器已停止")
    else:
        print("❌ 启动Django服务器失败")


if __name__ == "__main__":
    main()
