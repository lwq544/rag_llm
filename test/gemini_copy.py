# -*- coding: utf-8 -*-
import os
import time

# 1. 设置 HuggingFace 镜像站 (必须在下载前设置)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("错误: 未找到 huggingface_hub 库。请运行: pip install huggingface_hub")
    exit(1)


def download_model_with_resume(repo_id, local_dir, max_retries=5):
    """
    从镜像站下载模型，支持断点续传和自动重试
    """
    print(f" 准备下载模型: {repo_id}")
    print(f" 保存路径: {local_dir}")
    print(f" 使用镜像: {os.environ.get('HF_ENDPOINT')}")

    for i in range(max_retries):
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                local_dir_use_symlinks=False,
                resume_download=True,
                max_workers=4,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"]
            )
            print(f"\n 模型 {repo_id} 下载成功！")
            return
        except Exception as e:
            print(f"\n 第 {i + 1}/{max_retries} 次尝试下载中断: {e}")
            print(" 3秒后自动重试...")
            time.sleep(3)

    print("\n 达到最大重试次数，下载失败。")


if __name__ == "__main__":
    # === 配置区域 ===
    # 需要下载的两个同级别竞品模型
    TARGET_MODELS = [
        "Qwen/Qwen2.5-14B-Instruct",
        "baichuan-inc/Baichuan2-13B-Chat"
    ]

    # --- 关键修改开始 ---
    # 强烈建议：将新文件夹建在 AutoDL 的数据盘下，防止 60GB 的模型撑爆系统盘
    BASE_SAVE_DIR = "/root/autodl-tmp/competitor_models"

    # 确保基础目录存在
    os.makedirs(BASE_SAVE_DIR, exist_ok=True)
    # --- 关键修改结束 ---

    # 循环执行下载
    for repo_id in TARGET_MODELS:
        # 提取模型名称作为子文件夹名 (例如: Qwen2.5-14B-Instruct)
        model_name = repo_id.split("/")[-1]
        save_path = os.path.join(BASE_SAVE_DIR, model_name)

        print(f"\n{'=' * 50}")
        print(f"开始处理: {model_name}")
        print(f"{'=' * 50}")

        # 执行下载
        download_model_with_resume(repo_id, save_path)