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
                        'relation_info':response_data.get('relation_info',[]),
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
            question_metrics={}

            #计算指标
            metrics=self.metrics_calculator.calculate_all_metrics(groups,question)


            all_metrics[question]=metrics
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
                report_data.append({
                   'question':question,
                   'group':group,
                   'accuracy':metrics.get('accuracy',0),
                   'completeness':metrics.get('completeness',0),
                   'safety':metrics.get('safety',0),
                   'conciseness':metrics.get('conciseness',0),
                   'professionalism':metrics.get('professionalism',0),
                   'readability':metrics.get('readability',0),
                   'medical_relevance':metrics.get('medical_relevance',0),
                   'hallucination_score':metrics.get('hallucination_score',0),
                   'response_time':metrics.get('response_time',0),
                    'response_length':metrics.get('response_length',0),
                   'word_count':metrics.get('word_count',0)
                })

        df=pd.DataFrame(report_data)

        #生成汇总统计
        summary=df.groupby('group').agg({
            'accuracy':['mean','std'],
            'completeness':['mean','std'],
            'safety':['mean','std'],
            'conciseness':['mean','std'],
            'professionalism':['mean','std'],
            'readability':['mean','std'],
            'medical_relevance':['mean','std'],
            'hallucination_score':['mean','std'],
            'response_time':'mean',
            'response_length':'mean',
            'word_count':'mean'
        }).round(3)

        #重命名列
        summary.columns=['_'.join(col).strip() for col in summary.columns.values]
        summary=summary.rename(columns={
            col:col.replace('_mean','') for col in summary.columns if '_mean' in col
        })

        return  df,summary


    def visualize_results(self,summary_df):
        """可视化结果"""
        plt.rcParams['font.sans-serif'] = ['SimHei']#显示中文
        plt.rcParams['axes.unicode_minus'] = False#显示负号

        fig,axes=plt.subplots(2,2,figsize=(16,12))

        #主要指标对比图
        #main_metrics=['accuracy','completeness','safety','professionalism']
        main_metrics = [ 'completeness', 'safety', 'professionalism']
        summary_df[main_metrics].plot(kind='bar',ax=axes[0,0],rot=45)
        axes[0,0].set_title('主要对比指标')#主要对比指标
        axes[0,0].set_ylabel('分数')
        axes[0,0].grid(True,alpha=0.3)
        axes[0,0].legend(bbox_to_anchor=(1.05,1),loc='upper left')

        #可读性相关指标
        readability_metrics=['conciseness','readability','medical_relevance']
        summary_df[readability_metrics].plot(kind='bar',ax=axes[0,1],rot=45)
        axes[0,1].set_title('可读性指标')#可读性
        axes[0,1].set_ylabel('分数')
        axes[0,1].grid(True,alpha=0.3)
        axes[0,1].legend(bbox_to_anchor=(1.05,1),loc='upper left')

        #幻觉分数对比
        summary_df['hallucination_score'].plot(kind='bar',ax=axes[1,0],color='red',rot=45)
        axes[1,0].set_title('幻觉对比')#幻觉对比
        axes[1,0].set_ylabel('幻觉分数')
        axes[1,0].grid(True,alpha=0.3)

        #回答长度对比
        response_metrics=['response_length','word_count']
        summary_df[response_metrics].plot(kind='bar',ax=axes[1,1],rot=45)
        axes[1,1].set_title('回答长度对比')#回答长度对比
        axes[1,1].set_ylabel('回答长度')
        axes[1,1].grid(True,alpha=0.3)
        axes[1,1].legend(['字符数','单词数'])

        plt.tight_layout()
        plt.savefig('ablation_experiment_results.png',dpi=300,bbox_inches='tight')
        plt.show()

        #生成热力图
        plt.figure(figsize=(10,8))
        heatmap_data=summary_df[['accuracy', 'completeness', 'safety', 'professionalism',
                                 'conciseness', 'readability', 'medical_relevance']]
        sns.heatmap(heatmap_data.T,annot=True,cmap='YlGnBu',fmt=".3f")
        plt.title('Heatmaps of indicators for each experimental group')#各组实验指标热力图
        plt.tight_layout()
        plt.savefig('ablation_experiment_heatmap.png',dpi=300,bbox_inches='tight')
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






