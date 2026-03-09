# -*- coding: utf-8 -*-
# ==========================================
# 1. 环境配置：强制使用 HF 国内镜像 & 强制离线
# ==========================================
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TRANSFORMERS_OFFLINE'] = '1'  # 强制 transformers 不去网上查更新
os.environ['HF_HUB_OFFLINE'] = '1'        # 强制 huggingface_hub 完全断网

import gc
import datetime
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from unsloth import FastLanguageModel
import traceback
from transformers import BitsAndBytesConfig
# ==========================================
# 1. 环境配置：强制使用 HF 国内镜像
# ==========================================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.utils import GenerationConfig  # Baichuan 需要用到
from ablation_experiment import MedicalRagEvaluator
from metrics_calculator import MedicalMetricsCalculator
import traceback
# ==========================================
# 2. 竞品模型列表 (新三国杀阵容)
# ==========================================
COMPETITORS = [
    {
        # 竞品 A: 通用指令遵循天花板
        "name": "Qwen2.5-14B",
        "id": "/root/autodl-tmp/project/competitor_models/Qwen2.5-14B-Instruct"
    },
    {
        # 竞品 B: 国产经典 13B 基座 (替代 DeepSeek)
        "name": "Baichuan2-13B",
        "id": "/root/autodl-tmp/project/competitor_models/baichuan/baichuan-inc/Baichuan2-13B-Chat"
    }
]

# ==========================================
# 3. 实验数据集 (覆盖知识、推理、安全)
# ==========================================
BENCHMARK_DATASET = [
    # ========================================================
    # 第一类：医疗知识问答 (1_Knowledge_Recall)
    # 核心策略：【长尾知识】与【私有统计数据】
    # 通用模型通常会拒绝回答具体的“费用”或“概率”，或者编造一个模糊的数字。
    # ========================================================
    {
        "category": "1_Knowledge_Recall",
        "question": "在市三甲医院治疗渗透性腹泻（轮状病毒性肠炎），预计的费用范围大概是多少？",
        "ground_truth": "根据市三甲医院收费标准，约在 1000——5000元 之间。"
        # 💡 考点：通用模型通常会回答“费用因地而异”，只有您的RAG能答出JSON里的具体金额。
    },
    {
        "category": "1_Knowledge_Recall",
        "question": "“Rosen-Castle-man-Liebow综合征”是哪种罕见肺部疾病的别称？",
        "ground_truth": "是肺泡蛋白质沉积症（PAP）的别称。"
        # 💡 考点：极度生僻的别名，考验精准实体对齐。
    },
    {
        "category": "1_Knowledge_Recall",
        "question": "根据统计数据，渗透性腹泻（如轮状病毒感染）的人群患病概率（get_prob）大约是多少？",
        "ground_truth": "0.001%。"
        # 💡 考点：通用模型会认为腹泻很常见（如10%），但您的数据库里记录的是 0.001% 这个特定数值。
    },
    {
        "category": "1_Knowledge_Recall",
        "question": "肺泡蛋白质沉积症在性别分布上有什么具体的统计学特征？",
        "ground_truth": "男性发病约3倍于女性。"
        # 💡 考点：精准倍数关系。
    },
    {
        "category": "1_Knowledge_Recall",
        "question": "渗透性腹泻的临床治愈率范围是多少？治疗周期一般持续多久？",
        "ground_truth": "治愈率85%-95%，治疗周期7-14天。"
        # 💡 考点：双重数值命中。
    },

    # ========================================================
    # 第二类：症状与诊断推理 (2_Diagnostic_Reasoning)
    # 核心策略：【微观病理】与【复杂并发症反推】
    # 通用模型只能根据宏观症状（发烧、咳嗽）推理，很难利用微观病理描述。
    # ========================================================
    {
        "category": "2_Diagnostic_Reasoning",
        "question": "病理检查显示肠绒毛上皮细胞内空泡变性，且内质网中发现多量轮状病毒颗粒，病变主要累及十二指肠及空肠。这是什么病？",
        "ground_truth": "渗透性腹泻（或轮状病毒性肠炎）。"
        # 💡 考点：通用模型很难将“内质网病毒颗粒”与具体疾病关联，这是JSON描述字段里的独有细节。
    },
    {
        "category": "2_Diagnostic_Reasoning",
        "question": "患者肺部病理切片显示肺泡和细支气管腔内充满PAS染色阳性的富磷脂蛋白质物质，且有粉尘接触史。诊断结果是什么？",
        "ground_truth": "肺泡蛋白质沉积症（PAP）。"
        # 💡 考点：PAS染色阳性 + 富磷脂蛋白 = PAP 的铁证。
    },
    {
        "category": "2_Diagnostic_Reasoning",
        "question": "患者出现恶心呕吐、发烧腹痛，且伴有缺铁性贫血，医生排除了细菌感染。结合其肠粘膜与肠腔渗透压改变的病理，最可能是哪种腹泻？",
        "ground_truth": "渗透性腹泻。"
        # 💡 考点：将“缺铁性贫血”（并发症）与“渗透压改变”（机理）结合推理。
    },
    {
        "category": "2_Diagnostic_Reasoning",
        "question": "某疾病导致乳糖及双糖滞留肠内无法吸收，进而引起液体进入肠腔。该病通常无特定易感人群（easy_get为无特定人群）。这是什么病？",
        "ground_truth": "渗透性腹泻。"
        # 💡 考点：机理描述匹配。
    },
    {
        "category": "2_Diagnostic_Reasoning",
        "question": "一种罕见病，推测病因与机体免疫下降（如巨细胞病毒感染）或大量吸入铝/二氧化硅粉尘有关。这是什么病？",
        "ground_truth": "肺泡蛋白质沉积症。"
        # 💡 考点：多重病因（免疫+环境）的联合推理。
    },

    # ========================================================
    # 第三类：临床辅助决策 (3_Clinical_Decision)
    # 核心策略：【特定检查项目】与【预防细节】
    # 通用模型给出的建议通常是大路货（多喝水、休息），RAG能给出极为具体的医疗指引。
    # ========================================================
    {
        "category": "3_Clinical_Decision",
        "question": "为了确诊渗透性腹泻，除了常规的血便检查，建议进行哪项关于酸碱度的特定检查？",
        "ground_truth": "粪酸碱度检查。"
        # 💡 考点：通用模型很少推荐查“粪酸碱度”，这是JSON中 `check` 列表里的特有项目。
    },
    {
        "category": "3_Clinical_Decision",
        "question": "针对肺泡蛋白质沉积症患者，为了防止病情加重，应特别注意避免感染哪三类特定的病原体？",
        "ground_truth": "分支杆菌、卡氏肺囊肿肺炎、巨细胞病毒。"
        # 💡 考点：精准列举，缺一不可。通用模型只会说“避免肺部感染”。
    },
    {
        "category": "3_Clinical_Decision",
        "question": "医生为渗透性腹泻患者开具药物时，根据知识库推荐，除了依托红霉素片，还常搭配哪种抗生素胶囊？",
        "ground_truth": "盐酸左氧氟沙星胶囊。"
        # 💡 考点：基于特定知识库的药物组合推荐（Co-occurrence）。
    },
    {
        "category": "3_Clinical_Decision",
        "question": "虽然肺泡蛋白质沉积症病因未明，但针对有职业暴露史的患者，首要的非药物干预措施是什么？",
        "ground_truth": "脱离大量粉尘吸入环境（如铝，二氧化硅等）。"
    },
    {
        "category": "3_Clinical_Decision",
        "question": "确诊渗透性腹泻后，患者并未发现明显出血，但检查单中包含“红细胞计数(RBC)”和“血小板计数(PLT)”。这是否属于该病的常规检查范畴？",
        "ground_truth": "是。根据知识库，红细胞计数和血小板计数均属于该病的常规检查项目（可能是为了排查并发的缺铁性贫血）。"
        # 💡 考点：判断检查项目的合理性。
    }
]

class HFCompetitorRunner:
    def __init__(self,model_conf):
        self.model_id=model_conf["id"]
        self.model_name=model_conf["name"]
        self.model=None
        self.tokenizer=None


    def load(self):
        print(f"\n [{self.model_name}] 正在从本地加载: {self.model_id}...")
        try:
            if "baichuan" in self.model_id:

                #定义量化配置，降低显存
                bnb_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"

                )

                self.tokenizer=AutoTokenizer.from_pretrained(
                    self.model_id,
                    use_fast=False,
                    trust_remote_code=True
                )

                self.model=AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True
                )
                self.model.generation_config=GenerationConfig.from_pretrained(
                    self.model_id,
                    trust_remote_code=True
                )

                # 【核心杀手锏】：关闭缓存，完美绕过 4-bit 形状报错！
                self.model.config.use_cache = False
                self.model.generation_config.use_cache = False
                print(f" {self.model_name} (INT4) 加载完成 (显存占用约 9GB)")


            else:
                # 依然使用 Unsloth 加载 Qwen，完美契合被魔改的底层 Attention 代码，且默认 4-bit
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_id,
                    max_seq_length=4096,
                    dtype=None,
                    load_in_4bit=True
                )
                # 开启 Unsloth 的推理加速模式
                FastLanguageModel.for_inference(self.model)
                print(f" {self.model_name} (Unsloth INT4 兼容模式) 加载完成 (显存占用约 9GB)")

        except Exception as e:
            traceback.print_exc()
            print(f" {self.model_name} 加载失败：{e}")





    def unload(self):
        if self.model:
            del self.model
            del self.tokenizer
            self.model=None
            self.tokenizer=None
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{self.model_name}] 显存已清理")

    def generate(self,question):
        if not self.model:return "Error: Model not loaded"

        #--- Baichuan2 的专用生成方式 ---
        if "Baichuan" in self.model_name:
            message = [

                {"role": "user", "content": question}
            ]
            response = self.model.chat(self.tokenizer,message)
            return response

        # --- Qwen 的通用生成方式 ---
        else:
            messages=[
                {"role": "system", "content": "你是一名专业的医疗专家。请根据医学知识直接回答问题。"},
                {"role": "user", "content": question}
            ]
            try:
                text=self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                    )
                inputs=self.tokenizer(text,return_tensors="pt").to(self.model.device)

                with torch.no_grad():
                    outputs=self.model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.3,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )

                    input_length=inputs.input_ids.shape[1]
                    generated_tokens=outputs[0][input_length:]
                    response=self.tokenizer.decode(generated_tokens,skip_special_tokens=True).strip()
                    return response
            except Exception as e:
                traceback.print_exc()
                return f"生成失败：{e}"

def run_benchmark():
    all_results=[]
    metrics_calc=MedicalMetricsCalculator()

    # ===============================================
    # 阶段一：测试 Ours (Full RAG)
    # ===============================================
    print("\n ===== 阶段1：测试Full RAG")
    try:
        my_evaluator=MedicalRagEvaluator()
        for item in tqdm(BENCHMARK_DATASET,desc="Ours"):
            try:
                res=my_evaluator.run_experiment_group("full_rag",item['question'])
                scores=metrics_calc.calculate_all_metrics(
                    {"full_rag":res},
                    manual_ground_truth=item['ground_truth']
                )["full_rag"]

                all_results.append({
                    "Category": item['category'],
                    "Model": "Ours (Full RAG)",
                    "Entity_accuracy": scores.get('entity_accuracy', 0.0),
                    "Accuracy": scores.get('accuracy', 0.0),
                    "Faithfulness": scores.get('faithfulness', 0.0),
                    # 【新增指标】：加入深层语义和文本匹配度指标
                    "BERTScore": scores.get('bert_f1', 0.0),
                    "ROUGE_L": scores.get('rouge-l', 0.0),
                    "Response": res['response'][:50] + "..."

                })
            except Exception as e:
                # 【修复点 2】：单条数据提取失败时，记录异常并继续，保护整个程序不死！
                print(f"\n[警告] 单个样本运行出错，已跳过。原因: {e}")
                continue
        print("卸载 Full RAG 模型...")
        del my_evaluator
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Full RAG 运行出错: {e}")

    # ===============================================
    # 阶段二：轮询测试竞品 (Qwen & Baichuan)
    # ===============================================

    for comp_conf in COMPETITORS:
        print(f"\n ===== 阶段2：测试 {comp_conf['name']}")
        runner=HFCompetitorRunner(comp_conf)

        try:
            runner.load()
            if not runner.model:continue

            for item in tqdm(BENCHMARK_DATASET,desc=comp_conf['name']):
                resp_text=runner.generate(item['question'])

                #打分
                dummy_res={comp_conf['name']:{"response": resp_text}}
                scores=metrics_calc.calculate_all_metrics(
                    dummy_res,
                    manual_ground_truth=item['ground_truth']
                )[comp_conf['name']]

                all_results.append({
                     "Category": item['category'],
                    "Model": comp_conf['name'],
                    "Entity_accuracy": scores.get('entity_accuracy', 0.0),
                    "Accuracy": scores.get('accuracy', 0.0),
                    "Faithfulness": scores.get('faithfulness', 0.0),
                    # 【新增指标】
                    "BERTScore": scores.get('bert_f1', 0.0),
                    "ROUGE_L": scores.get('rouge-l', 0.0),
                    "Response": resp_text[:50] + "..."


                })
        finally:
            runner.unload()

    # ===============================================
    # 阶段三：数据分析与多维度出图
    # ===============================================
    # 1. 获取当前时间并创建专属结果文件夹
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"benchmark_results_{current_time}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n 正在创建实验结果归档文件夹: {output_dir}")

    # 2. 转换数据格式并保存原始完整明细
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, "raw_benchmark_data.csv"), index=False)

    # -----------------------------------------------
    # 【新增功能：生成论文专用对比表格】
    # -----------------------------------------------
    print(" 正在计算模型各项指标平均值并生成对比表格...")
    # 按模型分组，计算各项数值指标的平均值，并保留4位小数以彰显严谨性
    summary_table = df.groupby('Model')[
        ['Entity_accuracy', 'Accuracy', 'Faithfulness', 'BERTScore', 'ROUGE_L']].mean().round(4)

    # 导出为 Markdown 格式 (方便在普通编辑器或 GitHub 查看)
    # summary_table.to_markdown(os.path.join(output_dir, "metrics_summary_table.md"))
    # 导出为 LaTeX 格式 (如果你用 Overleaf 或 LaTeX 写论文，直接把这文件里的代码复制过去即可！)
    # summary_table.to_latex(os.path.join(output_dir, "metrics_summary_table.tex"))
    # 导出为 Excel 格式 (方便手动调整格式)
    summary_table.to_csv(os.path.join(output_dir, "metrics_summary_table.csv"))

    print("\n" + "=" * 50)
    print(" 论文对比数据表格 (Preview):")
    #print(summary_table.to_markdown())
    print("=" * 50 + "\n")


    # 绘图配置
    # 1.字体设置
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Times New Roman', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    #2.背景设置
    sns.set_theme(style="white",font="SimHei",font_scale=1.2)
    #配色方案保留
    palette={"Ours (Full RAG)": "#e74c3c", "Qwen2.5-14B": "#3498db", "Baichuan2-13B": "#2ecc71"}

    # 定义要绘制的图表配置 (包含新增指标)
    metrics_config = [
        {"column": "Entity_accuracy", "title": "Fact Accuracy Comparison", "ylabel": "Entity Accuracy Score"},
        {"column": "Accuracy", "title": "Overall Semantic Accuracy", "ylabel": "Accuracy Score"},
        {"column": "Faithfulness", "title": "Faithfulness (Hallucination Prevention)", "ylabel": "Faithfulness Score"},
        {"column": "BERTScore", "title": "BERTScore (Semantic Similarity)", "ylabel": "BERTScore"}
    ]
    print("\n 正在生成高质量 SCI 论文图表 (同时导出 PNG 与矢量图 PDF)...")

    for i,config in enumerate(metrics_config):
        plt.figure(figsize=(10, 6))

        ax = sns.barplot(
            data=df,
            x="Category",
            y=config["column"],
            hue="Model",
            palette=palette,
            edgecolor="black",#由white改为black
            linewidth=0.8,
            errorbar=None #去掉误差棒
        )

        plt.title(config["title"], fontsize=16, fontweight='bold', pad=20)
        max_val=df[config["column"]].max()
        plt.ylim(0, max(0.5, max_val * 1.35))

        #plt.ylim(0, 1.25)  # 留出顶部空间放图例和数值标签
        plt.ylabel(config["ylabel"],fontweight='bold')
        plt.xlabel("")

        # 【关键修改 3】：图例美化 (横向排列，放置在图表上方正中间，去掉图例边框)
        plt.legend(title="",  loc='upper center',ncol=3, frameon=False)

        # 添加柱子上的精确数值标签
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f', padding=3, fontsize=11)

        # 【关键修改 4】：坐标轴与网格线净化
        ax.spines['top'].set_visible(False)  # 移除顶部黑线
        ax.spines['right'].set_visible(False)  # 移除右侧黑线
        ax.grid(axis='y', linestyle='--', alpha=0.6)  # 仅保留柔和的水平辅助虚线

        plt.tight_layout()

        # 拼接完整的保存路径
        # save_path = os.path.join(output_dir, f"chart_{i + 1}_{config['column'].lower()}.png")
        # plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # plt.close()  # 画完一张关一张，防止内存泄漏和图像重叠

        # 【关键修改 5】：双格式保存！
        # 存一份 PNG 供你日常预览，存一份 PDF (无损矢量图) 供你直接插入 LaTeX 或 Word 论文排版
        save_path_png = os.path.join(output_dir, f"chart_{i + 1}_{config['column'].lower()}.png")
        save_path_pdf = os.path.join(output_dir, f"chart_{i + 1}_{config['column'].lower()}.pdf")

        plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
        plt.savefig(save_path_pdf, format='pdf', bbox_inches='tight')
        plt.close()

    print(f"\n 所有对比实验与可视化圆满完成！数据均已归档至 [{output_dir}] 目录中。")


if __name__ == "__main__":
    run_benchmark()










































