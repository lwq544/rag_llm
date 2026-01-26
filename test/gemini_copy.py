def generate_report(self, metrics_results):
    """
    [SCI 严谨版] 生成实验报告 (含空数据防御)
    """
    report_data = []

    # 1. 空数据检查：如果输入为空，直接返回
    if not metrics_results:
        print("⚠️ [警告] metrics_results 为空！这说明实验没有产生任何评估结果。")
        return pd.DataFrame(), pd.DataFrame()

    for question, question_metrics in metrics_results.items():
        # 二次检查：如果某个问题下没有实验组数据
        if not question_metrics:
            continue

        for group, metrics in question_metrics.items():
            entry = {
                'question': question,
                'group': group,

                # --- 1. 核心事实与准确性 ---
                'key_fact_score': metrics.get('key_fact_score', 0),
                'accuracy': metrics.get('accuracy', 0),
                'semantic_score': metrics.get('semantic_score', 0),

                # --- 2. 检索质量与 NLP ---
                'kg_f1': metrics.get('kg_f1', 0),
                'kg_precision': metrics.get('kg_precision', 0),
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

    # 2. 再次防御：如果提取后列表仍为空
    if not report_data:
        print("⚠️ [警告] report_data 为空！没有提取到有效的指标数据。")
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(report_data)

    # 3. 安全计算统计摘要
    try:
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        # 只有当 df 不为空且包含 'group' 列时才分组
        if 'group' in df.columns:
            summary = df.groupby('group')[numeric_cols].agg(['mean', 'std']).round(3)

            # 扁平化列名
            summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
            summary = summary.rename(columns={
                col: col.replace('_mean', '') for col in summary.columns if '_mean' in col
            })
        else:
            summary = pd.DataFrame()  # 兜底
    except Exception as e:
        print(f"⚠️ [警告] 统计摘要计算失败: {e}")
        summary = pd.DataFrame()

    return df, summary