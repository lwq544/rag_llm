# -*- coding: utf-8 -*-
# ==========================================
# 1. 环境准备与模型加载
# ==========================================
# import wandb
# wandb.login(key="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")
import os
#设置国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from huggingface_hub import snapshot_download
import random # 记得导入这个库
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import get_chat_template

import json
import glob
from datasets import Dataset
from huggingface_hub import snapshot_download

# 【优化1】增加上下文长度，适配 DeepSeek-R1 的思维链
max_seq_length=4096
dtype= None
load_in_4bit=True
print("正在加载模型...")
model,tokenizer=FastLanguageModel.from_pretrained(
    "unsloth/DeepSeek-R1-Distill-Qwen-14B",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# ==========================================
# 2. 设置标准 Chat 模板 (关键优化)
# ==========================================
# 【优化2】使用 Unsloth 内置的 DeepSeek-R1 模板
# 这会自动处理 EOS token 和特殊符号，防止"复读机"
tokenizer=get_chat_template(
    tokenizer,
    chat_template="qwen-2.5",
    mapping={"role": "from", "content": "value", "user": "human", "assistant": "gpt"},
)
# 在 tokenizer = get_chat_template(...) 之后加入：

# 确保 bos_token 是字符串或 None，防止 Unsloth 把它当成 int 处理
if hasattr(tokenizer, "bos_token") and tokenizer.bos_token is None:
    # Qwen 通常不需要 bos_token，但为了防止报错，可以设为 unk 或 eos
    tokenizer.bos_token = tokenizer.eos_token
    print(f"已手动设置 BOS Token 为: {tokenizer.bos_token}")
# ==========================================
# 3. 数据加载与格式化
# ==========================================
# dataset_url = "https://hf-mirror.com/datasets/shibing624/medical/resolve/main/finetune/train_zh_0.json"
# # 【注意】建议至少用 2000-5000 条数据，200条太少会导致过拟合
# dataset = load_dataset('json', data_files=dataset_url, split='train[0:10000]')
#dataset=load_dataset("FreedomIntelligence/Medical-R1-Distill-Data-Chinese",split="train[0:15000]")

# ==========================================
# 替换原有的 dataset = load_dataset(...) 代码块
# ==========================================


print("1. 正在确保数据已下载...")
# 确保数据下载到了本地
try:
    local_dir = snapshot_download(
        repo_id="FreedomIntelligence/Medical-R1-Distill-Data-Chinese",
        repo_type="dataset",
        local_dir="./medical_data",
        resume_download=True
    )
except Exception as e:
    print(f"下载提示: 如果已下载可忽略报错。错误信息: {e}")
    local_dir = "./medical_data"

print(f"2. 正在使用原生 Python 读取 JSON (绕过 PyArrow 检查)...")

# 找到目录下所有的 json 文件
json_files = glob.glob(f"{local_dir}/*.json")
if not json_files:
    raise FileNotFoundError(f"在 {local_dir} 下没找到 json 文件，请检查下载路径")

all_data = []
for file_path in json_files:
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            # 尝试整体读取 (针对标准 JSON 列表)
            content = json.load(f)
            if isinstance(content, list):
                all_data.extend(content)
            else:
                all_data.append(content)
        except json.JSONDecodeError:
            # 如果整体读取失败，尝试按行读取 (针对 JSONL 格式)
            f.seek(0)
            for line in f:
                if line.strip():
                    try:
                        all_data.append(json.loads(line))
                    except:
                        continue

print(f" 数据读取完成，共 {len(all_data)} 条。正在转换为 Dataset 对象...")

# 将 Python 列表直接转换为 HuggingFace Dataset
# 这一步会自动处理格式不一致的问题，兼容性比 load_dataset 强得多
dataset = Dataset.from_list(all_data)



# ... (前面的读取代码保持不变) ...

print(f" 原始数据读取完成，总共: {len(all_data)} 条")

# 【步骤 A】 先打乱数据 (非常重要！)
# 设定种子确保每次结果一致，方便复现
random.seed(42)
random.shuffle(all_data)

# 【步骤 B】 再截取前 15000 条
# 如果总数不足 15000，切片操作也不会报错，它会返回所有数据
train_data = all_data[:15000]

print(f" 已截取前 {len(train_data)} 条用于微调")

# 【步骤 C】 转换为 Dataset
dataset = Dataset.from_list(train_data)

print("正在检查数据集字段...")
print(f"当前数据集包含的列名: {dataset.column_names}")
print(f"第一条数据示例: {dataset[0]}")
# ... (后面的 map 处理代码保持不变) ...

def formatting_prompts_func(examples):
    questions = examples["question"]
    cots = examples["reasoning (reasoning_content)"]
    responses=examples["response (content)"]


    texts=[]

    for q,cot,ans in zip(questions,cots,responses):
        # 1.构造用户输入
        user_msg=q

        # 2.构造助手回复
        assistant_msg=f"<think>\n{cot}\n</think>\n{ans}"

        # 3. 应用 Chat Template
        # 不需要 tokenize=True，因为 SFTTrainer 会自己做
        text=tokenizer.apply_chat_template([
            {"role":"user","content":user_msg},
            {"role":"assistant","content":assistant_msg}
        ],tokenize=False,add_generation_prompt=False)
        if isinstance(text, list):
            text = text[0]
        texts.append(text)

    return {"text": texts}

column_names = dataset.column_names
print("正在格式化数据并移除旧列...")
dataset = dataset.map(formatting_prompts_func,batched=True,remove_columns = column_names,load_from_cache_file= False)
print(f"数据处理完成！剩余列名: {dataset.column_names}")
print("正在检查第一条数据的内容和类型...")
sample_text = dataset[0]["text"]

print(f"数据类型: {type(sample_text)}")

# 如果这里打印出的类型不是 <class 'str'>，程序会在这里直接报错提醒你，而不是等到 Trainer 里面崩
if  isinstance(sample_text, str):
    print(f"数据内容: {sample_text[:100]}...")  # 打印前100个字符
else:
    raise ValueError(f"修正失败，数据类型依然是 {type(sample_text)}")

# ==========================================
# 4. LoRA 适配器配置
# ==========================================
model=FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,  # Unsloth 建议设为 0 以加速
    bias="none",
    use_gradient_checkpointing="unsloth",  # 开启显存优化
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

# ==========================================
# 5. 训练参数配置
# ==========================================
trainer=SFTTrainer(
    model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=4,
    packing=False,
    args=TrainingArguments(
        #显存优化参数
        per_device_train_batch_size=2,  # 根据显存调整，建议 2-4
        gradient_accumulation_steps=4,  # 累积梯度，模拟大 Batch

        num_train_epochs=1,  # 跑完这一波高质量数据足够了

        dataloader_num_workers=0,

        # --- 学习率与调度 ---
        warmup_steps=100,
        learning_rate=1e-4,  # 对于 14B 模型，1e-4 是比较安全的起点
        lr_scheduler_type="cosine",

        # --- 硬件加速 ---
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),

        # --- 日志与保存 ---
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        seed=3407,
        output_dir="outputs",


        # --- 硬盘空间保护 ---
        save_strategy="steps",
        save_steps=200,  # 每 200 步存一次检查点
        save_total_limit=2,  # 【关键】只保留最近的 2 个检查点，防止硬盘爆炸

        # --- 训练监控 ---
        report_to="wandb",
        run_name="medical-tuning"

    ),
)
# 开始训练
print("训练开始...")
trainer_stats = trainer.train(resume_from_checkpoint=True)

# 6. 保存 LoRA 权重 (节省空间)
# ==========================================
# 【优化4】只保存 LoRA Adapter，不保存合并后的大模型
# 这样只会产生 ~100MB 的文件，而不是 20GB
model.save_pretrained_merged("fine_tuned_lora", tokenizer, save_method="lora")
# tokenizer 也需要保存，方便推理时加载
tokenizer.save_pretrained("fine_tuned_lora")

print("LoRA 权重已保存至 ./fine_tuned_lora")

# 保存完整模型（包括 LoRA 权重）
model.save_pretrained("./fine-tuned-model")  # 保存到当前目录下的 fine-tuned-model 文件夹

# 保存分词器
tokenizer.save_pretrained("./fine-tuned-model")  # 与模型保存到同一目录

print("完整模型已保存至 ./fine-tuned-model")
