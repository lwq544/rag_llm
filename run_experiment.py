# -*- coding: utf-8 -*-
import os
# 【新增】强制使用国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import os

import torch
# 设置使用所有GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

# 设置内存优化环境变量
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
#plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimSun', 'DejaVu Sans']
import seaborn as sns
from datetime import datetime
from ablation_experiment import MedicalRagEvaluator
from metrics_calculator import MedicalMetricsCalculator



class ExperimentRunner:
    def __init__(self):
        self.evaluator = MedicalRagEvaluator()
        self.metrics_calculator = MedicalMetricsCalculator()
        self.results = {}
        self.output_dir="."

    def run_full_experiment(self,questions):
        """运行完整实验"""
        experiment_results = {}

        for i,question in enumerate(questions):
            print(f"\n处理问题{i+1}/{len(questions)}:{question}")
            question_results={}


            experiment_groups = ["full_rag", "rag_only", "lora_only", "base_model"]
            for group_name in experiment_groups:
                print(f"  -> 正在运行实验组: {group_name} ...", end="", flush=True)

                try:
                    response_data=self.evaluator.run_experiment_group(group_name,question)
                    if response_data is  None:
                        raise ValueError(f"实验组{group_name}响应为空")
                    question_results[group_name]={
                        'response':response_data['response'],
                        'response_time':response_data['response_time'],
                        'entities':response_data.get('entities',{}),
                        'disease_info':response_data.get('disease_info',{}),
                        'related_info':response_data.get('related_info',[]),
                        'model_used':response_data.get('model_used','unknown'),
                        'prompt_length':len(response_data.get('prompt',''))

                    }
                    print(f"响应时间：{response_data['response_time']:.2f}秒")
                    print(f"回答长度：{len(response_data['response'])}字")

                except Exception as e:
                    print(f"运行组{group_name}时出错：{str(e)}")
                    question_results[group_name]={
                        'response':f"运行出错:{str(e)}",
                        'response_time':-1,
                        'entities':{},
                        'disease_info':{},
                        'relation_info':[],
                        'model_used':'error',
                        'prompt_length':-1
                    }
            experiment_results[question]=question_results
            self.save_intermediate_results(experiment_results,f"intermediate_{i+1}")

        self.results=experiment_results
        return experiment_results

    def evaluate_responses(self,ground_truths=None):
        """评估所有响应"""
        all_metrics={}

        # 确保 ground_truths 是一个字典，防止传 None 报错
        if ground_truths is None:
            ground_truths = {}

        for question,groups in self.results.items():
            print(f"评估问题:{question}")
            # 1. 获取手工金标准 (必须优先！)
            manual_gt = ground_truths.get(question, None)

            # 定义标准参考信息（仅用于无金标准时的兜底，或者辅助分析）
            # 如果有 manual_gt，这些变量在 metrics_calculator 里的核心计算中会被忽略
            stf_disease_info = {}
            std_related_info = []

            if not manual_gt:
                # [Fallback] 只有真的没有金标准时，才勉强用 full_rag 的检索结果充当“参考背景”
                # 这种做法仅限用于评估“检索利用率”，不能用于评估“准确率”
                ref_source = groups.get('full_rag') or groups.get('rag_only') or list(groups.values())[0]
                stf_disease_info = ref_source.get('disease_info', {})
                std_related_info = ref_source.get('related_info', []) or ref_source.get('relation_info', [])
                print(f"[警告] 问题 '{question[:10]}...' 缺失手工金标准，正在使用模型检索结果作为伪参照（不推荐）")

            # === 2.调用计算器时，必须传入这两个参数 ===
            calculated_metrics=self.metrics_calculator.calculate_all_metrics(
                groups,
                question,
                standard_related_info=std_related_info,
                standard_disease_info=stf_disease_info,
                manual_ground_truth=manual_gt

            )

            # 3. 回填元数据
            # 因为 metrics_calculator 只管计算，不负责透传原始数据，所以这里要手动 merge 回去
            for group,metrics in calculated_metrics.items():
                if  group in groups:

                    raw_data=groups[group]
                    metrics['response_time']=raw_data.get('response_time',0)
                    metrics['model_used']=raw_data.get('model_used','unknown')
                    metrics['prompt_length']=raw_data.get('prompt_length',0)
            all_metrics[question]=calculated_metrics

        return all_metrics

    def save_intermediate_results(self,results,suffix=""):
        """保存中间结果"""
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        filename=os.path.join(self.output_dir,f"experiment_results_{suffix}_{timestamp}.json")

        with open(filename,'w',encoding='utf-8') as f:
            #转化无法序列化的对象
            serializable_results={}
            for question,groups in results.items():
                serializable_results[question]={}
                for group,data in groups.items():
                    serializable_results[question][group]={
                        'response':data.get('response',''),
                        'response_time':data. get('response_time',0),
                        'model_used':data.get('model_used','unknown')

                    }

            json.dump(serializable_results,f,ensure_ascii=False,indent=2)
        print(f"中间结果已保存到{filename}")

    def generate_report(self,metrics_results):
        """生成报告"""
        report_data=[]

        # 1. 空数据检查：如果输入为空，直接返回
        if not metrics_results:
            print(" [警告] metrics_results 为空！这说明实验没有产生任何评估结果。")
            return pd.DataFrame(), pd.DataFrame()

        for question,question_metrics in metrics_results.items():
            if not question_metrics:
                continue
            for group,metrics in question_metrics.items():
                entry={
                    'question':question,
                    'group':group,

                    # --- 1. 核心事实与准确性 (最重要的部分) ---
                    'accuracy': metrics.get('accuracy', 0),
                    'entity_accuracy': metrics.get('entity_accuracy', 0),  # [新增] 必须有
                    'faithfulness': metrics.get('faithfulness', 0),  # [新增] 忠实度
                    'hallucination_score': metrics.get('hallucination_score', 0),  # 幻觉率

                    # --- [SCI Group 2] 高级语义 (BERTScore) ---
                    'semantic_score': metrics.get('semantic_score', 0),  # Cosine
                    'bert_f1': metrics.get('bert_f1', 0),  # [新增]
                    'bert_recall': metrics.get('bert_recall', 0),  # [新增]

                    # --- 3. 检索质量 ---
                    'kg_f1': metrics.get('kg_f1', 0),
                    'kg_precision': metrics.get('kg_precision',0),
                    'kg_recall':metrics.get('kg_recall',0),

                    # --- 4. 传统nlp ---
                    'bleu-4': metrics.get('bleu-4', 0),
                    'rouge-l': metrics.get('rouge-l', 0),

                    # --- 5. 统计信息 ---
                    'response_time': metrics.get('response_time', 0),
                    'response_length': metrics.get('response_length', 0),



                }
                report_data.append(entry)

        df=pd.DataFrame(report_data)


        numeric_cols=df.select_dtypes(include=['float64','int64']).columns
        summary=df.groupby('group')[numeric_cols].mean().round(3)

        return  df,summary


    def visualize_results(self,summary_df):
        """
    可视化结果 (SCI 顶刊风格优化版)
    特点：Nature/Science 配色、去边框设计、双格式保存(PDF+PNG)
    """
        #plt.rcParams['font.sans-serif'] = ['SimHei']#显示中文
        # 1. 设置全局绘图风格 (Seaborn Whitegrid + 字体优化)
        sns.set_theme(style="white", font="SimHei", font_scale=1.1)
        plt.rcParams['axes.unicode_minus'] = False#显示负号
        plt.rcParams['figure.dpi'] = 300  # 屏幕显示高清

        # 调试：打印一下列名，看看指标到底算出来没
        print("DEBUG: Summary Columns ->", summary_df.columns.tolist())
        #palette='viridis'

        # ================= PART 1: 保存独立精美子图 =================
        print("\n 正在拆分并单独保存各个实验指标子图...")
        individual_plots = [
            ("chart_1_factual_accuracy", ['entity_accuracy', 'faithfulness'], 'Factual Consistency & Entity Accuracy',
             'Score (0-1)', 'viridis'),
            ("chart_2_semantic_similarity", ['bert_f1', 'semantic_score'], 'Semantic Similarity (BERT vs Cosine)',
             'Score (0-1)', 'Set2'),
            ("chart_3_retrieval_quality", ['kg_f1', 'kg_precision', 'kg_recall'], 'Knowledge Retrieval Performance',
             'Score (0-1)', 'RdYlGn'),
            ("chart_4_hallucination", ['hallucination_score'], 'Hallucination Rate (Lower is Better)', 'Score (0-1)',
             '#e74c3c'),
            ("chart_5_inference_latency", ['response_time'], 'Inference Latency (Seconds)', 'Seconds', '#34495e'),
            ("chart_6_response_length", ['response_length'], 'Avg Response Length (Chars)', 'Chars', '#95a5a6')
        ]

        for filename, cols, title, ylabel, palette in individual_plots:
            valid_cols = [c for c in cols if c in summary_df.columns]
            if not valid_cols: continue

            plt.figure(figsize=(9, 6))
            if isinstance(palette, str) and palette.startswith('#'):
                ax = summary_df[valid_cols].plot(kind='bar', color=palette, width=0.4, edgecolor='black', linewidth=0.8)
            else:
                ax = summary_df[valid_cols].plot(kind='bar', colormap=palette, width=0.6, edgecolor='black',
                                                 linewidth=0.8)

            plt.title(title, fontsize=15, fontweight='bold', pad=20)

            # 动态Y轴限制，给图例留出上方空间
            max_val = summary_df[valid_cols].max().max()
            plt.ylim(0, max(0.5, max_val * 1.35))

            plt.ylabel(ylabel, fontweight='bold')
            plt.xlabel("")

            # 将图例横向居中放置在图表内部上方
            if len(valid_cols) > 1:
                plt.legend(loc='upper center', ncol=len(valid_cols), frameon=False, fontsize=10)
            else:
                if ax.get_legend(): ax.get_legend().remove()

            # 标注数值
            for container in ax.containers:
                ax.bar_label(container, fmt='%.3f', padding=3, fontsize=11)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(axis='y', linestyle='--', alpha=0.6)
            plt.setp(ax.get_xticklabels(), rotation=0)

            plt.tight_layout()
            # 保存到时间戳文件夹
            plt.savefig(os.path.join(self.output_dir, f"{filename}.png"), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, f"{filename}.pdf"), format='pdf', bbox_inches='tight')
            plt.close()

        # ================= PART 2: 六宫格汇总图 (可选用于大纲) =================
        # 3. 创建画布 (2行3列, 宽20英寸, 高12英寸)
        fig,axes=plt.subplots(2,3,figsize=(20,12))
        plt.subplots_adjust(wspace=0.3, hspace=0.4)  # 调整子图间距

        def plot_group(metrics,ax,title,ylabel="Score(0-1)",palette='viridis'):
            valid=[c for c in metrics if c in summary_df.columns]
            if valid:
                summary_df[valid].plot(kind='bar',ax=ax,width=0.8,
                                     colormap=palette, edgecolor='white', linewidth=0.5,alpha=0.9)
                ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
                ax.set_ylim(0,1.15)
                ax.legend(frameon=False, fontsize=10, loc='upper center',
                          bbox_to_anchor=(0.5, 1.05), ncol=3)
                ax.set_xlabel("Experiment Group", fontsize=11)
                ax.set_ylabel(ylabel)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.grid(True, linestyle='--', alpha=0.3, axis='y')
                plt.setp(ax.get_xticklabels(), rotation=0)

        # --- 子图 1: 核心准确性 (Accuracy & Semantic) ---
        # 使用深色系区分：准确率、语义、相关性

        plot_group([ 'entity_accuracy','faithfulness'],
                          axes[0,0],'Factual Consistency & Entity Accuracy',palette='viridis')

        # 2. --- 图2: 高级语义 (BERTScore vs Cosine) ---


        plot_group(['bert_f1','semantic_score'],
                          axes[0, 1], 'Semantic Similarity (BERT vs Cosine)', palette='Set2')

        # --- 图3: 检索质量 (KG Performance) ---
        plot_group(['kg_f1', 'kg_precision', 'kg_recall'],
                          axes[0, 2], 'Knowledge Retrieval Performance', palette='RdYlGn')
        # 如果你用了 factuality，这里会自动画出 factuality (越高越好)

        # --- 子图 4: 幻觉率---

        ax_hal = axes[1, 0]
        if 'hallucination_score' in summary_df.columns:
            summary_df[['hallucination_score']].plot(kind='bar', ax=ax_hal, color='#e74c3c', width=0.5)
            ax_hal.set_title('Hallucination Rate (Lower is Better)', fontsize=14, fontweight='bold', pad=10)
            ax_hal.set_ylim(0, 1.0)
            ax_hal.spines['top'].set_visible(False)
            ax_hal.spines['right'].set_visible(False)
            plt.setp(ax_hal.get_xticklabels(), rotation=0)



        # --- 子图 5: 推理延迟 ---
        # ax_len = axes[1, 1]
        # # 柱状图：简洁性 (颜色 1)
        # summary_df[['conciseness']].plot(kind='bar', ax=ax_len, color='#4DBBD5',
        #                                  width=0.4, legend=False)
        # ax_len.set_title('Conciseness vs Length', fontsize=14, fontweight='bold', pad=15)
        # ax_len.set_ylabel("Conciseness (0-1)", color='#4DBBD5', fontweight='bold')
        # ax_len.set_ylim(0, 1.2)
        # ax_len.spines['top'].set_visible(False)

        ax_time = axes[1, 1]
        if 'response_time' in summary_df.columns:
            summary_df['response_time'].plot(kind='bar', ax=ax_time, color='#34495e', width=0.5)
            ax_time.set_title('Inference Latency (Seconds)', fontsize=13, fontweight='bold', pad=10)
            ax_time.set_ylabel("Seconds")
            ax_time.spines['top'].set_visible(False)
            ax_time.spines['right'].set_visible(False)
            # 标注数值
            for p in ax_time.patches:
                ax_time.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                                 ha='center', va='bottom', fontsize=9)
            plt.setp(ax_time.get_xticklabels(), rotation=0)


        #6.[性能] 响应时间
        ax_len = axes[1, 2]
        if 'response_length' in summary_df.columns:
            summary_df['response_length'].plot(kind='bar', ax=ax_len, color='#95a5a6', width=0.5)
            ax_len.set_title('Avg Response Length (Chars)', fontsize=13, fontweight='bold', pad=10)
            ax_len.spines['top'].set_visible(False)
            ax_len.spines['right'].set_visible(False)
            plt.setp(ax_len.get_xticklabels(), rotation=0)

        # 保存
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,'sci_experiment_result.pdf'), format='pdf', bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir,'sci_experiment_result.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # ================= PART 2: 能力全景热力图 (Heatmap) =================
        plt.figure(figsize=(14, 9))

        # 1. 准备数据：为了让热力图颜色一致（越深越好），我们需要反转“幻觉分”
        heatmap_df = summary_df.copy()
        if 'hallucination_score' in heatmap_df.columns:
            # 新增一列 Factuality (真实度) = 1 - 幻觉分
            heatmap_df['Factuality'] = 1 - heatmap_df['hallucination_score']

        # 2. 筛选要在热力图中展示的指标 (排除绝对数值如长度、时间)
        target_cols = [
            'accuracy', 'entity_accuracy', 'Factuality', 'faithfulness',  # 核心质量
            'semantic_score', 'bert_f1', 'bert_recall',  # 语义
            'kg_f1', 'kg_precision',  # 检索
            'bleu-4', 'rouge-l'  # 传统
        ]
        valid_heatmap_cols = [c for c in target_cols if c in heatmap_df.columns]

        if valid_heatmap_cols:
            # 3. 绘制热力图 (.T 转置让模型在X轴，指标在Y轴，更易读)
            sns.heatmap(heatmap_df[valid_heatmap_cols].T,
                        annot=True,
                        cmap='YlGnBu',  # 黄-绿-蓝 渐变，颜色越深分数越高
                        fmt=".3f",
                        linewidths=1,
                        cbar_kws={'label': 'Score (0-1)'},
                        square=False)

            plt.title('Comprehensive Model Capability Landscape', fontsize=16, fontweight='bold', pad=20)
            plt.xticks(fontsize=12, rotation=0)
            plt.yticks(fontsize=12)
            plt.tight_layout()

            # 保存热力图
            plt.savefig(os.path.join(self.output_dir,'sci_experiment_heatmap.pdf'), format='pdf', bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir,'sci_experiment_heatmap.png'), dpi=300, bbox_inches='tight')
            plt.close()



def main():
    """主函数"""
    #1.定义测试集
    test_suite=[

        {
            "question": "肺出血－肾炎综合征的治愈率大约是多少？治疗周期通常需要多久？",
            # 金标准：包含图谱里的精确数字
            "ground_truth": "肺出血－肾炎综合征的治愈率大约是60%-70%。治疗周期通常需要3-6个月。需要配合免疫抑制剂治疗。"
        },
        {
            "question": "治疗二硫化碳中毒的常用药物是由哪些特定厂家生产的？请列出药名和对应的生产企业。",
            # 金标准：包含生僻的厂商名 (请根据你的 data/medical.json 实际内容微调这里)
            "ground_truth": "治疗二硫化碳中毒的常用药物包括乙酰胺注射液。其生产厂家包括上海及江苏的制药企业，如江苏大丰制药厂等（具体需根据图谱数据）。"
        },
        {
            "question": "大叶性肺炎患者推荐吃哪些具体的蔬菜？忌吃什么水果？",
            # 金标准：包含具体的食物实体
            "ground_truth": "大叶性肺炎患者推荐吃多汁和维生素丰富的蔬菜，如黄瓜、冬瓜、西红柿、芹菜。忌吃辛辣刺激或生冷的食物，如辣椒、生梨、西瓜等寒性水果。"
        },
        {
            "question": "百日咳如果治疗不及时，最容易引发哪三种具体的并发症？",
            # 金标准
            "ground_truth": "百日咳如果治疗不及时，最容易引发的并发症包括：支气管肺炎、肺不张、以及皮下或纵隔气肿。严重时可导致脑病。"
        }
    ]

    test_questions = [item["question"] for item in test_suite]
    ground_truths = {item["question"]: item["ground_truth"] for item in test_suite}



    current_time=datetime.now().strftime("%Y%m%d-%H%M")
    output_dir=f"ablation_results_{current_time}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n 正在创建实验结果归档文件夹: {output_dir}")

    runner=ExperimentRunner()
    runner.output_dir=output_dir

    #2.运行实验
    print(">>>开始消融实验...")
    #运行实验
    results=runner.run_full_experiment(test_questions)

    #3.评估结果
    print(">>>开始计算SCI评估指标...")
    metrics_results=runner.evaluate_responses(ground_truths=ground_truths)

    #4.生成报告
    detailed_df,summary_df=runner.generate_report(metrics_results)

    #5.保存与展示
    detailed_df.to_csv(os.path.join(output_dir,'detailed_experiment_sci.csv'), encoding='utf-8', index=False)
    summary_df.to_csv(os.path.join(output_dir,'experiment_summary_sci.csv'), encoding='utf-8')

    #显示结果
    print("\n=== 实验汇总结果 ===")
    print(summary_df)
    #可视化
    print("\n生成可视化图表...")
    runner.visualize_results(summary_df)

    #保存完整结果
    with open(os.path.join(output_dir,'full_experiment_results.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'results': {
                question: {
                    group: {k: v for k, v in data.items() if k != 'prompt'}  # 排除过长的prompt
                    for group, data in groups.items()
                }
                for question, groups in results.items()
            },
            'metrics': metrics_results,
            'summary': summary_df.to_dict()
        }, f, ensure_ascii=False, indent=2)

    print("\n实验完成！结果已保存到文件。")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"当前设备: {torch.cuda.current_device()}")
    print(f"设备名称: {torch.cuda.get_device_name()}")

    # 显示各GPU内存使用情况
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  总内存: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        print(f"  已分配: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB")
        print(f"  缓存: {torch.cuda.memory_reserved(i) / 1e9:.2f} GB")
        print(f"  最大缓存: {torch.cuda.max_memory_allocated(i) / 1e9:.2f} GB")

if __name__ == '__main__':
    main()






