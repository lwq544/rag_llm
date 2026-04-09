# -*- coding: utf-8 -*-
import re
import os
import torch
import jieba
import numpy as np
from sentence_transformers import CrossEncoder


class SemanticReranker:
    """
    [SCI Innovation] Semantic-Topological Hybrid Reranking
    作用：结合 Cross-Encoder 语义打分与图拓扑距离，对多跳检索结果进行精准剪枝。
    """

    def __init__(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        local_model_path = os.path.join(current_dir, 'embedding_model', 'bge-reranker-base')

        print(f"[Reranker] 正在初始化多维特征重排序模型...", flush=True)
        try:
            if os.path.exists(local_model_path):
                self.model = CrossEncoder(local_model_path, max_length=512)
                print(" 本地 BGE-Reranker 加载成功！")
            else:
                self.model = CrossEncoder('BAAI/bge-reranker-base', max_length=512)
                print(" 在线 BGE-Reranker 加载成功！")
        except Exception as e:
            print(f" [Warning] Cross-Encoder 加载失败，将降级为规则截断: {e}")
            self.model = None

    def rerank(self, query: str, kg_data: dict, top_k: int = 25, semantic_threshold: float = 0.5):
        """核心方法：混合重排"""
        # 安全获取 relations 列表
        relations = kg_data.get("relations", [])
        if not self.model or not relations:
            return kg_data

        candidates = []
        valid_indices = []
        for idx, row in enumerate(relations):
            # 防御性编程：确保 row 是字典
            if not isinstance(row, dict):
                continue

            source = row.get('source', '')
            rel = row.get('rel', '')
            target = row.get('target', '')

            if rel == "间接关联":
                text = f"医学逻辑推理：{source} 与 {target} 存在间接临床关联。"
                hop_penalty = 0.85
            else:
                text = f"明确医疗事实：{source}的{rel}包括{target}。"
                hop_penalty = 1.0

            candidates.append([query, text])
            valid_indices.append((idx, hop_penalty))

        if not candidates:
            return kg_data

        try:
            raw_scores = self.model.predict(candidates)
        except Exception as e:
            print(f"[Rerank Error] 排序出错，降级返回: {e}")
            return kg_data

        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        scored_results = []
        if isinstance(raw_scores, (float, int)):
            raw_scores = [raw_scores]

        for i, score in enumerate(raw_scores):
            base_prob = sigmoid(float(score))
            original_idx, hop_penalty = valid_indices[i]

            final_score = base_prob * hop_penalty

            if final_score >= semantic_threshold:
                item = relations[original_idx].copy()
                item['score'] = final_score
                scored_results.append(item)

        scored_results.sort(key=lambda x: x['score'], reverse=True)
        kg_data["relations"] = scored_results[:top_k]

        return kg_data


class SafetyGuard:
    """
    [SCI Module] Knowledge-Anchored Safety Verification
    确保生成的回答不违背图谱中的绝对禁忌（如饮食禁忌），并校验药物来源。
    """

    def __init__(self, dict_path='./dict'):
        self.negation_words = {'不', '无', '非', '没', '禁', '忌', '慎', '少', '避免', '别'}
        self.uncertainty_words = {'可能', '大概', '大概率', '也许', '猜测', '应该', '或许', '不确定'}
        self.global_drug_set = set()

        drug_file = os.path.join(dict_path, 'drug.txt')
        try:
            with open(drug_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if drug := line.strip():
                        self.global_drug_set.add(drug)
        except Exception as e:
            pass

    def verify(self, response: str, kg_context: dict):
        warnings = []
        forbidden_items, recommended_drugs = set(), set()

        # 安全获取 relations 列表
        related_list = kg_context.get('relations', [])

        # 防御性遍历，彻底解决 string indices 报错
        for item in related_list:
            if isinstance(item, dict):
                rel = item.get('rel')
                target = item.get('target')
                if not rel or not target:
                    continue

                if rel == '忌吃食物':
                    forbidden_items.add(target)
                elif rel in ['推荐药物', '常用药物']:
                    recommended_drugs.add(target)

        # 提取药物实体
        response_words = set(jieba.cut(response))
        mentioned_drugs = response_words.intersection(self.global_drug_set)

        # 禁忌检测
        for food in forbidden_items:
            if food in response and not self._has_negation(response, food):
                warnings.append(f"【高危警示】图谱指出应忌食：{food}，但回答中似乎未明确禁止。")

        # 幻觉药物检测
        for drug in mentioned_drugs:
            if drug not in recommended_drugs and not self._has_negation(response, drug):
                warnings.append(f"【来源提示】药物 '{drug}' 未收录于推荐图谱，请遵医嘱使用。")

        # 不确定性检测
        found_words = [w for w in self.uncertainty_words if w in response]
        if found_words:
            warnings.append(f"【模糊建议】回答包含不确定用语({found_words[0]})，建议需严谨。")

        return warnings

    def _has_negation(self, text, target_word):
        if target_word not in text: return False
        for match in re.finditer(re.escape(target_word), text):
            start = match.span()[0]
            window = text[max(0, start - 12):start]
            if any(neg in window for neg in self.negation_words):
                return True
        return False

