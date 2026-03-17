class ExperimentRunner:
    def __init__(self):
        self.evaluator = MedicalRagEvaluator()
        self.metrics_calculator = MedicalMetricsCalculator()
        self.results = {}
        # 初始化输出目录，将在 main 函数中被动态赋值
        self.output_dir = "."

    def run_full_experiment(self, questions):
        """运行完整实验"""
        experiment_results = {}

        for i, question in enumerate(questions):
            print(f"\n处理问题{i + 1}/{len(questions)}:{question}")
            question_results = {}

            experiment_groups = ["full_rag", "rag_only", "lora_only", "base_model"]
            for group_name in experiment_groups:
                print(f"  -> 正在运行实验组: {group_name} ...", end="", flush=True)

                try:
                    response_data = self.evaluator.run_experiment_group(group_name, question)
                    if response_data is None:
                        raise ValueError(f"实验组{group_name}响应为空")
                    question_results[group_name] = {
                        'response': response_data['response'],
                        'response_time': response_data['response_time'],
                        'entities': response_data.get('entities', {}),
                        'disease_info': response_data.get('disease_info', {}),
                        'related_info': response_data.get('related_info', []),
                        'model_used': response_data.get('model_used', 'unknown'),
                        'prompt_length': len(response_data.get('prompt', ''))
                    }
                    print(f"响应时间：{response_data['response_time']:.2f}秒")
                    print(f"回答长度：{len(response_data['response'])}字")

                except Exception as e:
                    print(f"运行组{group_name}时出错：{str(e)}")
                    question_results[group_name] = {
                        'response': f"运行出错:{str(e)}",
                        'response_time': -1,
                        'entities': {},
                        'disease_info': {},
                        'relation_info': [],
                        'model_used': 'error',
                        'prompt_length': -1
                    }
            experiment_results[question] = question_results
            self.save_intermediate_results(experiment_results, f"intermediate_{i + 1}")

        self.results = experiment_results
        return experiment_results

    def evaluate_responses(self, ground_truths=None):
        """评估所有响应"""
        all_metrics = {}

        if ground_truths is None:
            ground_truths = {}

        for question, groups in self.results.items():
            print(f"评估问题:{question}")
            manual_gt = ground_truths.get(question, None)
            stf_disease_info = {}
            std_related_info = []

            if not manual_gt:
                ref_source = groups.get('full_rag') or groups.get('rag_only') or list(groups.values())[0]
                stf_disease_info = ref_source.get('disease_info', {})
                std_related_info = ref_source.get('related_info', []) or ref_source.get('relation_info', [])
                print(f"[警告] 问题 '{question[:10]}...' 缺失手工金标准，正在使用模型检索结果作为伪参照（不推荐）")

            calculated_metrics = self.metrics_calculator.calculate_all_metrics(
                groups,
                question,
                standard_related_info=std_related_info,
                standard_disease_info=stf_disease_info,
                manual_ground_truth=manual_gt
            )

            for group, metrics in calculated_metrics.items():
                if group in groups:
                    raw_data = groups[group]
                    metrics['response_time'] = raw_data.get('response_time', 0)
                    metrics['model_used'] = raw_data.get('model_used', 'unknown')
                    metrics['prompt_length'] = raw_data.get('prompt_length', 0)
            all_metrics[question] = calculated_metrics

        return all_metrics

    def save_intermediate_results(self, results, suffix=""):
        """保存中间结果 (定向到专属文件夹)"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 修改为保存到时间戳文件夹
        filename = os.path.join(self.output_dir, f"experiment_results_{suffix}_{timestamp}.json")

        with open(filename, 'w', encoding='utf-8') as f:
            serializable_results = {}
            for question, groups in results.items():
                serializable_results[question] = {}
                for group, data in groups.items():
                    serializable_results[question][group] = {
                        'response': data.get('response', ''),
                        'response_time': data.get('response_time', 0),
                        'model_used': data.get('model_used', 'unknown')
                    }
            json.dump(serializable_results, f, ensure_ascii=False, indent=2)
        print(f"中间结果已保存到{filename}")

    def generate_report(self, metrics_results):
        """生成报告"""
        report_data = []
        if not metrics_results:
            print(" [警告] metrics_results 为空！这说明实验没有产生任何评估结果。")
            return pd.DataFrame(), pd.DataFrame()

        for question, question_metrics in metrics_results.items():
            if not question_metrics:
                continue
            for group, metrics in question_metrics.items():
                entry = {
                    'question': question,
                    'group': group,
                    'accuracy': metrics.get('accuracy', 0),
                    'entity_accuracy': metrics.get('entity_accuracy', 0),
                    'faithfulness': metrics.get('faithfulness', 0),
                    'hallucination_score': metrics.get('hallucination_score', 0),
                    'semantic_score': metrics.get('semantic_score', 0),
                    'bert_f1': metrics.get('bert_f1', 0),
                    'bert_recall': metrics.get('bert_recall', 0),
                    'kg_f1': metrics.get('kg_f1', 0),
                    'kg_precision': metrics.get('kg_precision', 0),
                    'kg_recall': metrics.get('kg_recall', 0),
                    'bleu-4': metrics.get('bleu-4', 0),
                    'rouge-l': metrics.get('rouge-l', 0),
                    'response_time': metrics.get('response_time', 0),
                    'response_length': metrics.get('response_length', 0),
                }
                report_data.append(entry)

        df = pd.DataFrame(report_data)
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        summary = df.groupby('group')[numeric_cols].mean().round(3)

        return df, summary

    def visualize_results(self, summary_df):
        """
        可视化结果 (包含：总览大图 + 独立子图 + 热力图)
        """
        sns.set_theme(style="white", font="SimHei", font_scale=1.1)
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['figure.dpi'] = 300

        print("DEBUG: Summary Columns ->", summary_df.columns.tolist())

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
        print("\n 正在生成全景汇总大图...")
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        plt.subplots_adjust(wspace=0.3, hspace=0.4)

        def plot_group(metrics, ax, title, ylabel="Score(0-1)", palette='viridis'):
            valid = [c for c in metrics if c in summary_df.columns]
            if valid:
                summary_df[valid].plot(kind='bar', ax=ax, width=0.8, colormap=palette, edgecolor='white', linewidth=0.5,
                                       alpha=0.9)
                ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
                ax.set_ylim(0, 1.15)
                ax.legend(frameon=False, fontsize=10, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3)
                ax.set_xlabel("Experiment Group", fontsize=11)
                ax.set_ylabel(ylabel)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.grid(True, linestyle='--', alpha=0.3, axis='y')
                plt.setp(ax.get_xticklabels(), rotation=0)

        plot_group(['entity_accuracy', 'faithfulness'], axes[0, 0], 'Factual Consistency & Entity Accuracy',
                   palette='viridis')
        plot_group(['bert_f1', 'semantic_score'], axes[0, 1], 'Semantic Similarity (BERT vs Cosine)', palette='Set2')
        plot_group(['kg_f1', 'kg_precision', 'kg_recall'], axes[0, 2], 'Knowledge Retrieval Performance',
                   palette='RdYlGn')

        ax_hal = axes[1, 0]
        if 'hallucination_score' in summary_df.columns:
            summary_df[['hallucination_score']].plot(kind='bar', ax=ax_hal, color='#e74c3c', width=0.5)
            ax_hal.set_title('Hallucination Rate (Lower is Better)', fontsize=14, fontweight='bold', pad=10)
            ax_hal.set_ylim(0, 1.0)
            ax_hal.spines['top'].set_visible(False)
            ax_hal.spines['right'].set_visible(False)
            plt.setp(ax_hal.get_xticklabels(), rotation=0)

        ax_time = axes[1, 1]
        if 'response_time' in summary_df.columns:
            summary_df['response_time'].plot(kind='bar', ax=ax_time, color='#34495e', width=0.5)
            ax_time.set_title('Inference Latency (Seconds)', fontsize=13, fontweight='bold', pad=10)
            ax_time.set_ylabel("Seconds")
            ax_time.spines['top'].set_visible(False)
            ax_time.spines['right'].set_visible(False)
            for p in ax_time.patches:
                ax_time.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center',
                                 va='bottom', fontsize=9)
            plt.setp(ax_time.get_xticklabels(), rotation=0)

        ax_len = axes[1, 2]
        if 'response_length' in summary_df.columns:
            summary_df['response_length'].plot(kind='bar', ax=ax_len, color='#95a5a6', width=0.5)
            ax_len.set_title('Avg Response Length (Chars)', fontsize=13, fontweight='bold', pad=10)
            ax_len.spines['top'].set_visible(False)
            ax_len.spines['right'].set_visible(False)
            plt.setp(ax_len.get_xticklabels(), rotation=0)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'sci_experiment_result_combined.pdf'), format='pdf',
                    bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'sci_experiment_result_combined.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # ================= PART 3: 能力全景热力图 =================
        plt.figure(figsize=(14, 9))
        heatmap_df = summary_df.copy()
        if 'hallucination_score' in heatmap_df.columns:
            heatmap_df['Factuality'] = 1 - heatmap_df['hallucination_score']

        target_cols = ['accuracy', 'entity_accuracy', 'Factuality', 'faithfulness', 'semantic_score', 'bert_f1',
                       'bert_recall', 'kg_f1', 'kg_precision', 'bleu-4', 'rouge-l']
        valid_heatmap_cols = [c for c in target_cols if c in heatmap_df.columns]

        if valid_heatmap_cols:
            sns.heatmap(heatmap_df[valid_heatmap_cols].T, annot=True, cmap='YlGnBu', fmt=".3f", linewidths=1,
                        cbar_kws={'label': 'Score (0-1)'}, square=False)
            plt.title('Comprehensive Model Capability Landscape', fontsize=16, fontweight='bold', pad=20)
            plt.xticks(fontsize=12, rotation=0)
            plt.yticks(fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'sci_experiment_heatmap.pdf'), format='pdf', bbox_inches='tight')
            plt.savefig(os.path.join(self.output_dir, 'sci_experiment_heatmap.png'), dpi=300, bbox_inches='tight')
            plt.close()


def main():
    """主函数"""
    test_suite = [
        {
            "question": "肺出血－肾炎综合征的治愈率大约是多少？治疗周期通常需要多久？",
            "ground_truth": "肺出血－肾炎综合征的治愈率大约是60%-70%。治疗周期通常需要3-6个月。需要配合免疫抑制剂治疗。"
        },
        {
            "question": "百日咳如果治疗不及时，最容易引发哪三种具体的并发症？",
            "ground_truth": "百日咳如果治疗不及时，最容易引发的并发症包括：支气管肺炎、肺不张、以及皮下或纵隔气肿。严重时可导致脑病。"
        }
    ]

    test_questions = [item["question"] for item in test_suite]
    ground_truths = {item["question"]: item["ground_truth"] for item in test_suite}

    # ==========================================
    # 创建带时间戳的专属目录
    # ==========================================
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"ablation_results_{current_time}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 正在创建实验结果归档文件夹: {output_dir}")

    runner = ExperimentRunner()
    # 将输出目录传递给 runner
    runner.output_dir = output_dir

    print(">>>开始消融实验...")
    results = runner.run_full_experiment(test_questions)

    print(">>>开始计算SCI评估指标...")
    metrics_results = runner.evaluate_responses(ground_truths=ground_truths)

    detailed_df, summary_df = runner.generate_report(metrics_results)

    # 保存 CSV 至专属目录
    detailed_df.to_csv(os.path.join(output_dir, 'detailed_experiment_sci.csv'), encoding='utf-8', index=False)
    summary_df.to_csv(os.path.join(output_dir, 'experiment_summary_sci.csv'), encoding='utf-8')

    print("\n=== 实验汇总结果 ===")
    print(summary_df)

    print("\n>>>开始生成可视化图表...")
    runner.visualize_results(summary_df)

    # 保存完整 JSON 至专属目录
    with open(os.path.join(output_dir, 'full_experiment_results.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'results': {
                question: {
                    group: {k: v for k, v in data.items() if k != 'prompt'}
                    for group, data in groups.items()
                }
                for question, groups in results.items()
            },
            'metrics': metrics_results,
            'summary': summary_df.to_dict()
        }, f, ensure_ascii=False, indent=2)

    print(f"\n🎉 实验圆满完成！所有数据和图片均已安全保存至文件夹: [{output_dir}] 中。")


if __name__ == '__main__':
    main()