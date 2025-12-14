# -*- coding: utf-8 -*-
# import os
#
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# from huggingface_hub import snapshot_download
#
# model_id = "unsloth/DeepSeek-R1-Distill-Qwen-14B"
#
# # 开始下载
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

import matplotlib as mpl
print(mpl.get_cachedir())
