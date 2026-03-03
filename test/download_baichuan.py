# -*- coding: utf-8 -*-
from modelscope.hub.snapshot_download import snapshot_download
import os

print(" 开始通过 ModelScope 高速下载 Baichuan2-13B-Chat...")

# 下载到你的数据盘指定目录
BASE_SAVE_DIR = "/root/autodl-tmp/project/competitor_models/baichuan"
os.makedirs(BASE_SAVE_DIR, exist_ok=True)

try:
    # ModelScope 的下载函数
    model_dir = snapshot_download(
        model_id='baichuan-inc/Baichuan2-13B-Chat',
        cache_dir=BASE_SAVE_DIR
    )
    print(f"\n 百川模型下载成功！")
    print(f" 它的绝对路径被保存在了: {model_dir}")
except Exception as e:
    print(f" 下载失败: {e}")