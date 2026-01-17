# -*- coding: utf-8 -*-
import os
#
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# from huggingface_hub import snapshot_download
#
# model_id = "unsloth/DeepSeek-R1-Distill-Qwen-14B"
#
# # 开始下载cp ./fine_tuned_lora/model-00002-of-00006.safetensors ./base_model/
# snapshot_download(
#     repo_id=model_id,
#     local_dir="./base_model",
#     local_dir_use_symlinks=False,  # 下载实际文件
#     resume_download=True,
#     revision="main"# 支持断点续传
# )
#
# print("模型下载完成！")

# 在 ablation_experiment.py 开头添加
#

# download_model.py

from sentence_transformers import SentenceTransformer

# 1. 定义保存路径
save_path = '../embedding_model/text2vec-base-chinese'

# 确保父目录存在
os.makedirs(save_path, exist_ok=True)

print(f"正在下载模型到: {save_path} ...")
print("这可能需要几分钟，取决于网速...")

# 2. 从 HuggingFace Hub 下载并加载
model = SentenceTransformer('shibing624/text2vec-base-chinese')

# 3. 将完整的模型文件保存到本地目录
model.save(save_path)

print("模型下载并保存成功！")
print("现在你可以去检查那个文件夹，应该里面有很多文件了。")
