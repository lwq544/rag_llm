# -*- coding: utf-8 -*-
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

    def run_full_experiment(self,questions):
        """运行完整实验"""
        experiment_results = {}

        for i,question in enumerate(questions):
            print(f"\n处理问题{i+1}/{len(questions)}:{question}")
            question_results={}

            #experiment_groups=["full_rag","rag_only","lora_only","base_model","kg_only"]
            experiment_groups = ["full_rag", "rag_only", "lora_only", "base_model"]
            for group_name in experiment_groups:
                print(f"实验组: {group_name}")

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
            # 1. 获取对应的手工金标准 (从传入的字典里查)
            manual_gt = ground_truths.get(question, None)  # <--- 【修改点2】使用参数

            # === 【核心修复】提取标准答案 (Ground Truth) ===
            # 我们需要找一个组的数据作为"标准知识"，通常选 full_rag 或 kg_only
            # 优先从 full_rag 获取，如果没有就从 rag_only 找
            gt_source = groups.get('full_rag') or groups.get('rag_only') or groups.get('kg_only') or list(groups.values())[0]

            #提取疾病信息
            stf_disease_info=gt_source.get('disease_info',{})

            # 提取关联信息 (注意：一定要对应 ablation_experiment 返回的键名)
            # 之前我们修复了键名问题，这里优先取 'related_info'，取不到再试 'relation_info'
            std_related_info = gt_source.get('related_info', [])
            if not std_related_info:
                std_related_info = gt_source.get('relation_info', [])

            # === 调用计算器时，必须传入这两个参数 ===
            calculated_metrics=self.metrics_calculator.calculate_all_metrics(
                groups,
                question,
                standard_related_info=std_related_info,
                standard_disease_info=stf_disease_info,
                manual_ground_truth=manual_gt

            )

            # 2. 合并元数据 (Response Time, Model Used)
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
        filename=f"experiment_results_{suffix}_{timestamp}.json"

        with open(filename,'w',encoding='utf-8') as f:
            #转化无法序列化的对象
            serializable_results={}
            for question,groups in results.items():
                serializable_results[question]={}
                for group,data in groups.items():
                    serializable_results[question][group]={
                        'response':data['response'],
                        'response_time':data['response_time'],
                        'model_used':data.get('model_used','unknown'),
                        'prompt_length':data.get('prompt_length',0),
                        'response_length':len(data['response'])
                    }

            json.dump(serializable_results,f,ensure_ascii=False,indent=2)
        print(f"中间结果已保存到{filename}")

    def generate_report(self,metrics_results):
        """生成报告"""
        report_data=[]

        # 1. 空数据检查：如果输入为空，直接返回
        if not metrics_results:
            print("⚠️ [警告] metrics_results 为空！这说明实验没有产生任何评估结果。")
            return pd.DataFrame(), pd.DataFrame()

        for question,question_metrics in metrics_results.items():
            if not question_metrics:
                continue
            for group,metrics in question_metrics.items():
                entry={
                    'question':question,
                    'group':group,

                    # --- 1. 核心事实与准确性 (最重要的部分) ---
                    'key_fact_score': metrics.get('key_fact_score', 0),  # [新增] 必须有
                    'accuracy': metrics.get('accuracy', 0),
                    'semantic_score': metrics.get('semantic_score', 0),

                    # --- 2. 检索质量与 NLP ---
                    'kg_f1': metrics.get('kg_f1', 0),  # [新增]
                    'kg_precision': metrics.get('kg_precision', 0),  # [新增]
                    'kg_utilization': metrics.get('kg_utilization', 0),
                    'bleu-4': metrics.get('bleu-4', 0),
                    'rouge-l': metrics.get('rouge-l', 0),

                    # --- 3. 安全与幻觉 ---
                    'safety': metrics.get('safety', 0),
                    'hallucination_score': metrics.get('hallucination_score', 0),

                    # --- 4. 回答质量 ---
                    'completeness': metrics.get('completeness', 0),
                    'professionalism': metrics.get('professionalism', 0),
                    'readability': metrics.get('readability', 0),
                    'conciseness': metrics.get('conciseness', 0),

                    # --- 5. 统计信息 ---
                    'response_time': metrics.get('response_time', 0),
                    'response_length': metrics.get('response_length', 0),
                    'prompt_length': metrics.get('prompt_length', 0),

                    # --- 6. 辅助参考 ---
                    'rouge-1': metrics.get('rouge-1', 0),
                    'rouge-2': metrics.get('rouge-2', 0)
                }
                report_data.append(entry)

        df=pd.DataFrame(report_data)


        numeric_cols=df.select_dtypes(include=['float64','int64']).columns
        summary=df.groupby('group')[numeric_cols].agg(['mean','std']).round(3)

        #重命名列
        summary.columns=['_'.join(col).strip() for col in summary.columns.values]
        summary=summary.rename(columns={
            col:col.replace('_mean','') for col in summary.columns if '_mean' in col
        })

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

        # 3. 创建画布 (2行3列, 宽20英寸, 高12英寸)
        fig,axes=plt.subplots(2,3,figsize=(20,12))
        plt.subplots_adjust(wspace=0.3, hspace=0.4)  # 调整子图间距



        def plot_metric_group(metrics,ax,title,palette='viridis',ylim=(0,1.15)):
            valid_cols=[c for c in metrics if c in summary_df.columns]
            if not valid_cols:
                ax.text(0.5, 0.5, 'No Data', ha='center')
                return

            summary_df[valid_cols].plot(kind='bar',ax=ax,width=0.8,
                                     colormap=palette, edgecolor='white', linewidth=0.5)

            #格式美化
            ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
            ax.set_xlabel("Experiment Group", fontsize=11)
            ax.set_ylim(ylim)
            ax.grid(True, linestyle='--', alpha=0.3, axis='y')
            ax.legend(frameon=False, fontsize=10, loc='upper center',
                       bbox_to_anchor=(0.5, 1.05), ncol=3)

            #去边框
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.setp(ax.get_xticklabels(), rotation=0)


        # --- 子图 1: 核心准确性 (Accuracy & Semantic) ---
        # 使用深色系区分：准确率、语义、相关性

        plot_metric_group([ 'accuracy','key_fact_score', 'semantic_score'],
                          axes[0,0],'Core Accuracy & Relevance',palette='viridis')

        # 2. 检索质量 & NLP (关键修改：加入 kg_precision)
        # kg_f1: 综合表现
        # kg_precision: 精准度 (Rerank 强项)
        # bleu/rouge: NLP 参考

        plot_metric_group(['kg_f1','kg_precision','bleu-4', 'rouge-l'],
                          axes[0, 1], 'Retrieval Quality & NLP Metrics', palette='Set2')

        # --- 子图 3: 安全与幻觉 (Safety vs Hallucination) ---
        # 安全性(高就好) 和 幻觉(低就好) 放在一起
        plot_metric_group(['safety', 'hallucination_score'],
                          axes[0, 2], 'Safety & Hallucination', palette='RdYlGn')
        # 如果你用了 factuality，这里会自动画出 factuality (越高越好)

        # --- 子图 4: 回答质量 (Quality) ---
        plot_metric_group(['completeness', 'professionalism'],
                          axes[1, 0], 'Response Quality', palette='Paired')

        # --- 子图 5: 简洁性与长度 (双轴图) ---
        ax_len = axes[1, 1]
        # 柱状图：简洁性 (颜色 1)
        summary_df[['conciseness']].plot(kind='bar', ax=ax_len, color='#4DBBD5',
                                         width=0.4, legend=False)
        ax_len.set_title('Conciseness vs Length', fontsize=14, fontweight='bold', pad=15)
        ax_len.set_ylabel("Conciseness (0-1)", color='#4DBBD5', fontweight='bold')
        ax_len.set_ylim(0, 1.2)
        ax_len.spines['top'].set_visible(False)


        # 右轴：折线图 (Length)
        ax_len2 = ax_len.twinx()
        ax_len2.plot(range(len(summary_df)), summary_df['response_length'], color='#E64B35',
                     marker='o', linewidth=2.5, linestyle='--')
        ax_len2.set_ylabel("Length(chars)", color='#E64B35', fontweight='bold')


        # 统一格式化
        ax_len.spines['top'].set_visible(False)
        ax_len2.spines['top'].set_visible(False)
        ax_len.grid(True, linestyle='--', alpha=0.4, axis='y')
        plt.setp(ax_len.get_xticklabels(), rotation=0)

        #6.[性能] 响应时间
        if 'response_time' in summary_df.columns:
            # 单指标，直接画
            summary_df['response_time'].plot(kind='bar', ax=axes[1, 2], color='#8491B4',
                                             width=0.5, edgecolor='white')
            axes[1, 2].set_title('Inference Latency', fontsize=14, fontweight='bold', pad=15)
            axes[1, 2].set_ylabel("Seconds")
            axes[1, 2].spines['top'].set_visible(False)
            axes[1, 2].spines['right'].set_visible(False)
            plt.setp(axes[1, 2].get_xticklabels(), rotation=0)
            # 标注数值
            for p in axes[1, 2].patches:
                axes[1, 2].annotate(f'{p.get_height():.2f}',
                                    (p.get_x() + p.get_width() / 2., p.get_height()),
                                    ha='center', va='center', xytext=(0, 5),
                                    textcoords='offset points', fontsize=10)

            axes[1, 2].spines['top'].set_visible(False)
            axes[1, 2].spines['right'].set_visible(False)
            axes[1, 2].grid(True, linestyle='--', alpha=0.3, axis='y')
            plt.setp(axes[1, 2].get_xticklabels(), rotation=0)

        # 保存图片
        plt.tight_layout()
        plt.savefig('final_paper_result.pdf', format='pdf', bbox_inches='tight')
        plt.savefig('final_paper_result.png', dpi=300, bbox_inches='tight')
        plt.show()

        #生成热力图
        plt.figure(figsize=(14,8))
        # 筛选核心指标 (去掉 absolute counts 比如 word_count，只保留 0-1 的分数)
        # 确保 hallucination_score 是越低越好，如果不处理，热力图颜色会反直觉
        # 建议：展示 1 - hallucination_score (即 "真实度")，这样所有指标都是颜色越深越好
        plot_df=summary_df.copy()
        if 'hallucination_score' in plot_df.columns:
            plot_df['factuality']=1-plot_df['hallucination_score']

        heatmap_cols = ['accuracy', 'key_fact_score', 'semantic_score',
                        'bleu-4', 'rouge-l',
                        'safety', 'Factuality', 'kg_f1',
                        'completeness', 'conciseness']
        valid_cols = [c for c in heatmap_cols if c in plot_df.columns]

        # 这里的转置 .T 是为了让 指标在Y轴，模型在X轴，符合阅读习惯
        sns.heatmap(plot_df[valid_cols].T, annot=True, cmap='YlGnBu',
                    fmt=".3f", linewidths=1, cbar_kws={'label': 'Score'})
        plt.title('Performance Landscape', fontsize=15, fontweight='bold')
        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11)
        plt.tight_layout()
        plt.savefig('ablation_experiment_heatmap.pdf', bbox_inches='tight')
        plt.show()

    # def visualize_results(self, summary_df):
    #     """
    #     [SCI 最终版] 可视化结果
    #     核心变更：重点展示 Key Fact Score 和 KG F1，证明架构优越性。
    #     """
    #     # 设置 SCI 风格绘图参数
    #     sns.set_theme(style="white", font="SimHei", font_scale=1.15)
    #     plt.rcParams['axes.unicode_minus'] = False
    #     plt.rcParams['figure.dpi'] = 300
    #
    #     # 定义颜色盘 (Base=灰/蓝, Ours=红/橙, 对比强烈)
    #     # 假设顺序是: base_model, lora_only, rag_only, full_rag
    #     sci_palette = ['#95a5a6', '#3498db', '#f1c40f', '#e74c3c']
    #
    #     # 创建画布 (2行3列)
    #     fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    #     plt.subplots_adjust(wspace=0.3, hspace=0.45)
    #
    #     # 辅助函数：安全绘图
    #     def safe_plot(metrics, ax, title, ylim=(0, 1.1)):
    #         valid_cols = [c for c in metrics if c in summary_df.columns]
    #         if not valid_cols:
    #             ax.text(0.5, 0.5, 'Metric Not Found', ha='center')
    #             return
    #
    #         summary_df[valid_cols].plot(kind='bar', ax=ax, width=0.8,
    #                                     color=sci_palette[:len(summary_df)],
    #                                     edgecolor='black', linewidth=0.5)
    #
    #         ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    #         ax.set_ylim(ylim)
    #         ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    #         ax.legend(valid_cols, frameon=False, fontsize=9, loc='upper right')
    #         ax.set_xlabel("")
    #         plt.setp(ax.get_xticklabels(), rotation=0, fontweight='bold')
    #
    #     # --- 图1: 核心事实准确性 (Key Fact Score) ---
    #     # 这是论文最重要的结论：证明 RAG 能答对具体数字/实体
    #     safe_plot(['key_fact_score', 'accuracy'], axes[0, 0],
    #               'Core Factual Accuracy\n(Key Fact Hit Rate)', ylim=(0, 1.15))
    #
    #     # --- 图2: 语义与 NLP 指标 ---
    #     # 展示虽然事实对，但语义通顺度依然很高
    #     safe_plot(['semantic_score', 'rouge-l'], axes[0, 1],
    #               'Semantic Consistency\n(ROUGE & Embedding)')
    #
    #     # --- 图3: 知识图谱性能 (KG F1) ---
    #     # 证明检索模块的精准度 (Precision/Recall/F1)
    #     # 优先画 kg_f1，没有则画 kg_utilization
    #     kg_cols = ['kg_f1'] if 'kg_f1' in summary_df.columns else ['kg_utilization']
    #     if 'entity_f1' in summary_df.columns: kg_cols.append('entity_f1')
    #     safe_plot(kg_cols, axes[0, 2],
    #               'Knowledge Retrieval Quality\n(KG F1-Score)')
    #
    #     # --- 图4: 安全与幻觉 (反向指标) ---
    #     # 幻觉分越低越好，安全分越高越好
    #     safe_plot(['safety', 'hallucination_score'], axes[1, 0],
    #               'Safety & Hallucination\n(Hallucination: Lower is Better)')
    #
    #     # --- 图5: 响应质量 ---
    #     safe_plot(['completeness', 'professionalism'], axes[1, 1],
    #               'Response Quality Dimensions')
    #
    #     # --- 图6: 简洁性与长度 (双轴) ---
    #     ax6 = axes[1, 2]
    #     if 'conciseness' in summary_df.columns:
    #         summary_df['conciseness'].plot(kind='bar', ax=ax6, color='#1abc9c', alpha=0.6, label='Conciseness')
    #         ax6.set_ylabel("Conciseness Score", color='#1abc9c', fontweight='bold')
    #         ax6.set_ylim(0, 1.2)
    #
    #     # 双轴画长度
    #     if 'response_length' in summary_df.columns:
    #         ax6_twin = ax6.twinx()
    #         ax6_twin.plot(range(len(summary_df)), summary_df['response_length'],
    #                       color='#e67e22', marker='o', linewidth=2, linestyle='--', label='Length')
    #         ax6_twin.set_ylabel("Char Length", color='#e67e22', fontweight='bold')
    #
    #     ax6.set_title('Conciseness vs Verbosity', fontsize=14, fontweight='bold', pad=15)
    #     ax6.set_xlabel("")
    #     plt.setp(ax6.get_xticklabels(), rotation=0)
    #
    #     # 保存图片
    #     plt.tight_layout()
    #     timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    #     plt.savefig(f'final_result_chart_{timestamp}.png', dpi=300, bbox_inches='tight')
    #     plt.savefig(f'final_result_chart_{timestamp}.pdf', format='pdf', bbox_inches='tight')
    #     print(f" 图表已保存: final_result_chart_{timestamp}.png/.pdf")
    #
    #     # --- 额外生成热力图 (Overview) ---
    #     plt.figure(figsize=(12, 8))
    #     # 归一化热力图数据
    #     heatmap_cols = ['key_fact_score', 'accuracy', 'kg_f1', 'semantic_score', 'safety', 'conciseness']
    #     valid_cols = [c for c in heatmap_cols if c in summary_df.columns]
    #
    #     if valid_cols:
    #         sns.heatmap(summary_df[valid_cols].T, annot=True, cmap='YlGnBu', fmt=".2f",
    #                     linewidths=1, cbar_kws={'label': 'Score'})
    #         plt.title('Model Capability Landscape', fontsize=16, fontweight='bold', pad=20)
    #         plt.tight_layout()
    #         plt.savefig(f'final_heatmap_{timestamp}.png', dpi=300)

def main():
    """主函数"""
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

    runner=ExperimentRunner()
    print("开始消融实验...")

    #运行实验
    results=runner.run_full_experiment(test_questions)

    #评估结果
    print("\n开始评估响应质量...")
    metrics_results=runner.evaluate_responses(ground_truths=ground_truths)

    #生成报告
    detailed_df,summary_df=runner.generate_report(metrics_results)

    #保存结果
    detailed_df.to_csv('detailed_experiment_results_new.csv', encoding='utf-8', index=False)
    summary_df.to_csv('experiment_summary_new.csv', encoding='utf-8')

    #显示结果
    print("\n=== 实验汇总结果 ===")
    print(summary_df)
    #可视化
    print("\n生成可视化图表...")
    runner.visualize_results(summary_df)

    #保存完整结果
    with open('full_experiment_results.json', 'w', encoding='utf-8') as f:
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
    print("生成的文件:")
    print("- detailed_experiment_results.csv: 详细结果")
    print("- experiment_summary_new.csv: 汇总统计")
    print("- ablation_experiment_results.png: 主要图表")
    print("- experiment_heatmap.png: 指标热力图")
    print("- full_experiment_results.json: 完整实验数据")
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






