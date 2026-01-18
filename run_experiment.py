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

    def evaluate_responses(self):
        """评估所有响应"""
        all_metrics={}

        for question,groups in self.results.items():
            print(f"评估问题:{question}")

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
                standard_disease_info=stf_disease_info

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

        for question,question_metrics in metrics_results.items():
            for group,metrics in question_metrics.items():
                entry={
                   'question':question,
                   'group':group,

                    #----sci 核心指标----
                    'semantic_score':metrics.get('semantic_score',0),
                    'bleu-4':metrics.get('bleu-4',0),
                    'rouge-l':metrics.get('rouge-l',0),
                    'kg_utilization':metrics.get('kg_utilization',0),

                    #---原核心指标
                   'accuracy':metrics.get('accuracy',0),
                   'completeness':metrics.get('completeness',0),
                   'safety':metrics.get('safety',0),
                   'hallucination_score': metrics.get('hallucination_score', 0),
                   'medical_relevance': metrics.get('medical_relevance', 0),

                    #---质量指标------
                   'conciseness': metrics.get('conciseness', 0),
                   'professionalism':metrics.get('professionalism',0),
                   'readability':metrics.get('readability',0),

                   #---统计指标
                   'response_time':metrics.get('response_time',0),
                   'response_length':metrics.get('response_length',0),
                   'word_count':metrics.get('word_count',0),

                    #----辅助参考----
                    'rouge-1':metrics.get('rouge-1',0),
                    'rouge-2':metrics.get('rouge-2',0)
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
        plot_metric_group([ 'accuracy', 'semantic_score', 'medical_relevance'],
                          axes[0,0],'Core Accuracy & Relevance',palette='viridis')

        # --- 子图 2: NLP 硬指标 (BLEU & ROUGE) ---
        # 使用对比强烈的色系
        plot_metric_group(['bleu-4', 'rouge-l', 'kg_utilization'],
                          axes[0, 1], 'NLP Standard Metrics', palette='Set2')

        # --- 子图 3: 安全与幻觉 (Safety vs Hallucination) ---
        # 安全性(高就好) 和 幻觉(低就好) 放在一起
        plot_metric_group(['safety', 'hallucination_score'],
                          axes[0, 2], 'Safety & Hallucination', palette='RdYlGn')
        # 如果你用了 factuality，这里会自动画出 factuality (越高越好)

        # --- 子图 4: 回答质量 (Quality) ---
        plot_metric_group(['completeness', 'professionalism', 'readability'],
                          axes[1, 0], 'Response Quality', palette='Paired')

        # --- 子图 5: 简洁性与长度 (双轴图) ---
        ax_len = axes[1, 1]
        # 柱状图：简洁性 (颜色 1)
        summary_df[['conciseness']].plot(kind='bar', ax=ax_len, color='#4DBBD5',
                                         width=0.4, legend=False)
        ax_len.set_title('Conciseness vs Length', fontsize=14, fontweight='bold', pad=15)
        ax_len.set_ylabel("Conciseness (0-1)", color='#4DBBD5', fontweight='bold')
        ax_len.set_ylim(0, 1.2)


        # 右轴：折线图 (Length)
        ax_len2 = ax_len.twinx()
        ax_len2.plot(range(len(summary_df)), summary_df['response_length'], color='#E64B35',
                     marker='o', linewidth=2.5, linestyle='--')
        ax_len2.set_ylabel("Response Length (count)", color='#E64B35', fontweight='bold')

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
        plt.savefig('ablation_experiment_results_metric_color.pdf', format='pdf', bbox_inches='tight')
        plt.savefig('ablation_experiment_results_metric_color.png', dpi=300, bbox_inches='tight')
        plt.show()

        #生成热力图
        plt.figure(figsize=(14,8))
        # 筛选核心指标 (去掉 absolute counts 比如 word_count，只保留 0-1 的分数)
        # 确保 hallucination_score 是越低越好，如果不处理，热力图颜色会反直觉
        # 建议：展示 1 - hallucination_score (即 "真实度")，这样所有指标都是颜色越深越好
        plot_df=summary_df.copy()
        if 'hallucination_score' in plot_df.columns:
            plot_df['factuality']=1-plot_df['hallucination_score']

        heatmap_cols = ['accuracy', 'semantic_score', 'bleu-4', 'rouge-l',
                        'safety', 'Factuality', 'kg_utilization',
                        'completeness', 'professionalism']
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


def main():
    """主函数"""
    test_questions=[
        #"糖尿病有哪些症状？",
        "成人呼吸窘迫综合征应该如何预防？",
        "苯中毒的治疗方法有哪些？",
        #"肺出血－肾炎综合征的病因是什么？",
        "大叶性肺炎的诊断方法有哪些？",
        "二硫化碳中毒应该怎么办？",
        "大楼病综合征的病因是什么？",
        "肺炎球菌肺炎的传播途径有哪些？",
        "百日咳有哪些症状？",
        #"如何预防流感？"
    ]

    runner=ExperimentRunner()
    print("开始消融实验...")

    #运行实验
    results=runner.run_full_experiment(test_questions)

    #评估结果
    print("\n开始评估响应质量...")
    metrics_results=runner.evaluate_responses()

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






