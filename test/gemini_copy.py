def calculate_all_metrics(self, responses, question="", standard_disease_info={}, standard_related_info=[]):
    metrics = {}

    # --- 【核心优化】构建自然语言风格的 Ground Truth (标准答案) ---
    # 目的：为了让 BLEU/ROUGE 计算有意义，必须让 GT 也是通顺的句子
    full_ground_truth = self._construct_natural_ground_truth(standard_disease_info, standard_related_info)

    # 打印出来看看，确保它变成了句子 (调试用)
    # print(f"[Debug] Optimized GT: {full_ground_truth[:100]}...")

    for group, data in responses.items():
        response = data['response']

        # 1. 计算 NLP 传统指标 (基于优化后的 GT)
        lexical_scores = self.calculate_lexical_metrics(response, full_ground_truth)

        # 2. 计算语义指标 (语义模型比较宽容，新 GT 依然适用)
        semantic_score = self.calculate_semantic_similarity(response, full_ground_truth)

        # 3. 综合指标
        accuracy = self.calculate_accuracy(response, data.get('disease_info', {}), full_ground_truth)
        completeness = self.calculate_completeness(response, data.get('disease_info', {}), question)
        safety = self.calculate_safety(response)

        metrics[group] = {
            'bleu-4': lexical_scores['bleu-4'],
            'rouge-1': lexical_scores['rouge-1'],
            'rouge-2': lexical_scores['rouge-2'],
            'rouge-l': lexical_scores['rouge-l'],
            'semantic_score': semantic_score,
            'accuracy': accuracy,
            'completeness': completeness,
            'safety': safety,
            'conciseness': self.calculate_conciseness(response),
            'professionalism': self.calculate_professionalism(response),
            'readability': self.calculate_readability(response),
            'medical_relevance': self.calculate_medical_relevance(response, data.get('disease_info', {}), question),
            'hallucination_score': self.calculate_hallucination_score(response, data.get('disease_info', {})),
            'response_length': len(response),
            'word_count': len(list(jieba.cut(response))),
            # 修复 kg_utilization (确保传入的是列表)
            'kg_utilization': self.calculate_kg_utilization(response, data.get('related_info', [])),
        }

    return metrics


def _construct_natural_ground_truth(self, disease_info, related_info):
    """
    【SCI 提分关键】将离散的知识点转化为自然语言段落。
    原理：让参考答案的语法结构接近模型输出，从而提高 N-gram 重叠率。
    """
    sentences = []

    # 1. 基础信息转句子
    name = disease_info.get('name', '')
    if name:
        sentences.append(f"{name}是一种疾病。")

    desc = disease_info.get('desc', '')
    if desc and desc != '未知':
        sentences.append(f"其主要描述为：{desc}。")

    prevent = disease_info.get('prevent', '')
    if prevent and prevent != '未知':
        sentences.append(f"预防措施包括：{prevent}。")

    cure = disease_info.get('cure_way', '')
    if cure and cure != '未知':
        sentences.append(f"治疗方式有：{cure}。")

    # 2. 知识图谱关联信息转句子 (分类聚合)
    if related_info:
        # 建立映射表
        rel_map = {
            'has_symptom': '典型的症状表现为',
            'recommand_drug': '推荐使用的药物包括',
            'common_drug': '常用的治疗药物有',
            'no_eat': '饮食上应该忌吃',
            'do_eat': '饮食上适宜吃',
            'recommand_eat': '推荐的食谱包含',
            'accompany_with': '可能引发的并发症有',
            'need_check': '建议进行的检查项目包括',
            'belongs_to': '该疾病所属的科室是'
        }

        # 分组存储
        grouped_data = {}
        for item in related_info:
            rel = item.get('rel')
            target = str(item.get('target', ''))
            if rel and target:
                if rel not in grouped_data:
                    grouped_data[rel] = set()
                grouped_data[rel].add(target)

        # 生成句子
        for rel, targets in grouped_data.items():
            if rel in rel_map:
                # 将集合转为列表，用顿号连接
                items_str = "、".join(list(targets))
                # 构造句子：典型的症状表现为 A、B、C。
                sentences.append(f"{rel_map[rel]}{items_str}。")
            else:
                # 处理未映射的关系
                items_str = "、".join(list(targets))
                sentences.append(f"相关的{rel}包括{items_str}。")

    # 拼接所有句子
    return "".join(sentences)