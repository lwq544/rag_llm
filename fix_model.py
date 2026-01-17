# -*- coding: utf-8 -*-
import os
from huggingface_hub import snapshot_download

# ================= 配置区域 =================

# 1. 设置模型 ID (你正在使用的 unsloth 模型)
repo_id = "unsloth/DeepSeek-R1-Distill-Qwen-14B"

# 2. 设置本地模型存放的文件夹路径
# 【重要】请修改为你实际存放模型的目录！
# 如果你是直接用 AutoModel.from_pretrained("unsloth/...") 且没指定路径，
# 这里就填 None，它会自动修复默认缓存目录 (~/.cache/huggingface/hub)
#local_dir = "/root/autodl-tmp/DeepSeek-R1-Distill-Qwen-14B"
# 修改 fix_model.py 中的这一行
local_dir = "./base_model"


# ===========================================

def fix_model_download():
    print(f" 正在准备修复模型: {repo_id}")

    # 启用国内镜像加速 (AutoDL 必备，速度极快)
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    try:
        print(" 开始校验并下载缺失/损坏的文件 (这可能需要几分钟)...")

        path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,  # 确保下载的是真实文件而不是链接
            resume_download=True,  # 断点续传

            # 只下载权重文件和配置，忽略不必要的大文件以节省时间
            #allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"]
        )

        print(f"\n 修复完成！模型完整路径位于:\n{path}")
        print(" 现在你可以重新运行微调脚本了 (记得用 resume_from_checkpoint=True)")

    except Exception as e:
        print(f"\n 下载失败: {e}")
        print("请检查网络连接或 local_dir 路径是否正确。")


if __name__ == "__main__":
    fix_model_download()