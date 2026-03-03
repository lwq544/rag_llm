# -*- coding: utf-8 -*-
import os
# 【新增】强制使用国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import numpy as np
import jieba
import re
import os
from typing import List, Dict, Union
from rouge import Rouge
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from bert_score import score as bert_score_func
from thefuzz import fuzz

class MedicalMetricsCalculator:
    def __init__(self):
        self.rouge = Rouge()

        # 加载语义向量模型 (用于 Semantic Score)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 1. 加载 Embedding Model
        model_name = 'text2vec-base-chinese'
        model_path = os.path.join(current_dir, 'embedding_model', model_name)
        print(f"[Metrics] 正在加载 Embedding 模型: {model_name} ...")
        try:
            self.encoder = SentenceTransformer(model_path)
            print("[Metrics] 语义向量模型加载成功！")
        except Exception as e:
            print(f"[Metrics] 本地模型加载失败，尝试从 HuggingFace 加载: {e}")
            self.encoder = SentenceTransformer('shibing624/text2vec-base-chinese')

        # 2. [新增] 加载 NLI Model (用于 Faithfulness/幻觉检测)
        # 推荐使用轻量级的 NLI 模型，例如 cross-encoder/nli-distilroberta-base 或中文 NLI
        print("[Metrics] 正在初始化 NLI 幻觉检测模型 (BGE-Reranker)...")
        try:
            # 【修改点】：拼接本地绝对路径
            current_dir = os.path.dirname(os.path.abspath(__file__))
            local_model_path = os.path.join(current_dir, 'embedding_model', 'bge-reranker-base')

            if os.path.exists(local_model_path):
                # 如果本地存在，加载本地
                print(f"[Metrics] 检测到本地模型，正在加载: {local_model_path}")
                self.nli_model = CrossEncoder(local_model_path)
            else:
                # 否则尝试联网 (会失败，但保留逻辑)
                print("[Metrics] 本地模型未找到，尝试在线加载...")
                self.nli_model = CrossEncoder('BAAI/bge-reranker-base')

            print(f"[Metrics] NLI 模型加载成功！")
        except Exception as e:
            print(f"[Error] NLI 模型加载失败: {e}")
            # 这里如果不强制报错，可以设为 None，但建议报错以提醒你修复
            raise RuntimeError(f"加载 BGE 模型失败，请确认已下载模型到 {local_model_path}。错误: {e}")

    def _clean_for_evaluation(self, text):
        if not text:
            return ""
        text=str(text)
        #剥离安全护栏后缀
        text = re.sub(r'\[安全提示\].*?(?=\n|$)', '', text)
        text = re.sub(r'\(注：以上信息仅供参考.*?\)', '', text)
        text = re.sub(r'建议.*?咨询专业医生.*?(?=\n|$)', '', text)
        text = re.sub(r'请遵医嘱.*?(?=\n|$)', '', text)
        return text.strip()


    def calculate_all_metrics(self, responses: Dict, question="", standard_disease_info = {},
                              standard_related_info=[], manual_ground_truth= None,entity_extractor=None) :
        """
        计算所有指标的主控函数 (SCI Grade Refine)
        """
        metrics = {}
        
        # 1. 确定参考答案 (Ground Truth)
        if manual_ground_truth:
            full_ground_truth = manual_ground_truth
            has_manual_gt = True
            reference_context=manual_ground_truth
        else:
            full_ground_truth = self._construct_natural_ground_truth(standard_disease_info, standard_related_info)
            has_manual_gt = False
            reference_context =self._convert_data_to_str(standard_disease_info)+","+self._convert_data_to_str(standard_related_info)

        for group, data in responses.items():
            raw_response = str(data.get('response',''))
            response = self._clean_for_evaluation(raw_response)


            # --- A. Lexical Metrics (传统基线 - 必保) ---
            lexical_scores = self.calculate_lexical_metrics(response, full_ground_truth)

            # --- B. Semantic Metrics (语义维度) ---
            # 2.1 Cosine Similarity (原有)
            semantic_score = self.calculate_semantic_similarity(response, full_ground_truth)
            
            # C[NEW] BERTScore (SCI 强推荐)
            bert_metrics = self.calculate_bert_score(response, full_ground_truth)

            # --- [D] 实体准确率 (Entity Accuracy) ---
            # [SCI 强指标]：衡量医疗专有名词的精确度 (使用模糊匹配)
            if has_manual_gt:
                entity_acc = self.calculate_medical_entity_accuracy(response, manual_ground_truth)
            else:
                # 降级：检查知识库字段覆盖率
                entity_acc = self._calculate_coverage_heuristic(response, standard_disease_info)

            # --- [E] 幻觉与忠实度检测 (Factuality / Faithfulness) ---
            # [SCI 核心创新]：使用 Model-based 方法 (BGE-Reranker)
            faithfulness = self.calculate_nli_faithfulness(response, reference_context)
            hallucination_score = 1.0 - faithfulness

            # --- [F] 检索利用率 (Retrieval Quality) ---
            related_info=data.get('related_info', [])
            kg_metrics=self.calculate_kg_metrics(response,related_info,manual_ground_truth)

            # --- [G] 综合准确率 (Composite Accuracy) ---
            # 科学定义的加权分数
            # 逻辑：语义(30%) + 实体细节(40%) + 事实忠实度(30%)
            accuracy = semantic_score * 0.3 + entity_acc * 0.4 + faithfulness * 0.3

            metrics[group] = {
                # --- Baseline ---
                # 1. 综合表现
                'accuracy': round(accuracy, 3),

                # 2. 事实性与安全性 (关键创新点)
                'faithfulness': round(faithfulness, 3),  # [SCI] NLI 忠实度
                'hallucination_score': round(hallucination_score, 3),  # [SCI] 幻觉率
                'entity_accuracy': entity_acc,  # [SCI] 实体准确率

                # 3. 语义质量
                'semantic_score': semantic_score,  # Cosine Baseline
                'bert_f1': bert_metrics.get('f1', 0),  # [SCI] BERTScore F1
                'bert_recall': bert_metrics.get('recall', 0),  # [SCI] BERTScore Recall (覆盖度)

                # 4. 检索模块评估
                'kg_f1': kg_metrics['f1'],
                'kg_precision': kg_metrics['precision'],
                'kg_recall': kg_metrics['recall'],

                # 5. 传统 Baseline
                'bleu-4': lexical_scores['bleu-4'],
                'rouge-l': lexical_scores['rouge-l'],
                'response_length': len(response)
            }

        return metrics

    # ================= [SCI 核心] Model-based 幻觉检测 =================
    def calculate_nli_faithfulness(self, response, context) :
        """"
        [Model-based Evaluation] 计算回答对上下文的忠实度
        使用 BGE-Reranker 计算 (Context, Sentence) 的蕴含得分，并 Sigmoid 归一化。
        """
        if not context or not str(context).strip():
            return 0.5

        #1.句子拆分
        sentences=re.split(r'[。！？；]', response)
        # sentences=[s for s in sentences if len(s)>5]
        # if not sentences:
        #     return 0.0
        valid_sentences=[]
        for s in sentences:
            s=s.strip()
            if len(s)>5 and not any(kw in s for kw in ['仅供参考','咨询医生','为您解答']):
                valid_sentences.append(s)

        if not valid_sentences:
            return 0.5

        # 2. 构造 Pair 输入
        # Premise (证据) = 检索到的上下文
        # Hypothesis (假设) = 模型生成的句子
        context_text=str(context)[:512]
        pairs=[[context_text, sent] for sent in valid_sentences]

        try:
            # 3. 模型预测
            # BGE-Reranker 输出的是相关性 Logits (如 -5.2, 3.4)
            scores=self.nli_model.predict(pairs)

            # 4. Sigmoid 归一化 (Logits -> 0~1 Probability)
            # 这是一个关键步骤，将无界的打分转化为概率
            def sigmod(x):
                return 1 / (1 + np.exp(-x))

            faithfulness_probs=[]

            #处理单条或多条结果
            if isinstance(scores,(float,int)):
                scores=[scores]
            elif isinstance(scores,np.ndarray) and scores.ndim==0:
                scores=[scores.item()]

            for score in scores:
                prob=sigmod(score)
                faithfulness_probs.append(prob)

            #5.计算平均忠实度
            return float(np.mean(faithfulness_probs))

        except Exception as e:
            print(f"[Error]NLI计算异常 ：{e}")
            return 0.5

    def calculate_bert_score(self, response, reference):
        """[SCI Standard] 计算 BERTScore"""

        try:
            # lang='zh' 自动选择中文模型
            P, R, F1 = bert_score_func([response], [reference], lang="zh", verbose=False)
            return {
                'f1': round(F1.mean().item(), 4),
                'precision': round(P.mean().item(), 4),
                'recall': round(R.mean().item(), 4)
            }
        except Exception as e:
            print(f"[Error] BERTScore 计算失败: {e}")
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}

    def calculate_medical_entity_accuracy(self, response, ground_truth):
        """[SCI Standard] 实体级准确率 (使用模糊匹配)"""
        if not ground_truth: return 0.0

        # 1. 提取金标准里的数字
        gt_numbers = re.findall(r'\d+(?:\.\d+)?%?', ground_truth)

        # 2. 提取金标准里的关键名词
        stop_words = {'的', '是', '在', '有', '和', '等', '或', '一种', '通常', '大约', '建议', '可以', '需要', '如果', '对于'}
        gt_nouns = [w for w in jieba.cut(ground_truth) if len(w) > 1 and w not in stop_words]

        # 合并目标集合
        targets = list(set(gt_nouns + gt_numbers))
        if not targets: return 0.0

        hit_count = 0
        for t in targets:
            if self._is_fuzzy_match(t, response):
                hit_count += 1

        score = hit_count / len(targets)
        return round(score, 3) # 去掉人为缩放 * 1.3，保持真实 Recall



    # ================= 辅助函数 =================
    def calculate_kg_metrics(self, response, related_info,ground_truth=None):
        """
        [Renamed] 原 calculate_kg_metrics
        衡量 RAG 的检索内容是否被 response 有效利用 (Utilization)。
        这可以体现 Retrieval - Generation 的一致性。
        """
        # if not related_info:
        #     return  {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        #
        # # 提取相关信息里的 target 实体 (简单处理)
        # # 注意：这里假设 related_info 把实体放在 'target' 字段
        # kg_targets = set()
        # for item in related_info:
        #     if isinstance(item, dict):
        #         t = item.get('target')
        #         if t:kg_targets.add(str(t))
        #
        # if not kg_targets: return  {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        #
        # hit = 0
        # for e in kg_targets:
        #     if self._is_fuzzy_match(e, response):
        #         hit += 1
        #
        # # Precision 逻辑：hit / Retrieval Size
        # precision = hit / len(related_info) if len(related_info) > 0 else 0
        # # Recall 逻辑： hit / Unique Entities in Retrieval
        # recall = hit / len(kg_targets)
        # f1=0.0
        # if (precision + recall) > 0:
        #     f1 = 2 * (precision * recall) / (precision + recall)
        #
        # return {'f1': round(f1, 3), 'precision': round(precision, 3), 'recall': round(recall, 3)}
        if not related_info:
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}

        # 1. 计算 Precision (精确率/利用率)
        # 分母：检索到的图谱实体总数
        kg_targets = set([str(item.get('target')) for item in related_info if item.get('target')])
        # 分子：模型回答中用到了多少个检索实体
        hit = sum(1 for e in kg_targets if self._is_fuzzy_match(e, response))
        precision = hit / len(related_info) if len(related_info) > 0 else 0.0

        # 2. 计算 Recall (召回率/覆盖度)
        recall = 0.0
        if ground_truth:
            # 分母：标准答案(Ground Truth)中的真实实体总数
            import re
            stop_words = {'的', '是', '在', '有', '和', '等', '或', '一种', '通常', '大约', '建议', '可以', '需要',
                          '如果',
                          '对于'}
            gt_nouns = [w for w in jieba.cut(ground_truth) if len(w) > 1 and w not in stop_words]
            gt_numbers = re.findall(r'\d+(?:\.\d+)?%?', ground_truth)
            gt_entities = set(gt_nouns + gt_numbers)

            # 分子：模型回答命中了多少个标准答案实体
            gt_hit = sum(1 for e in gt_entities if self._is_fuzzy_match(e, response))
            recall = gt_hit / len(gt_entities) if len(gt_entities) > 0 else 0.0
        else:
            # 兜底逻辑
            recall = hit / len(kg_targets) if len(kg_targets) > 0 else 0.0

        # 3. 计算 F1
        f1 = 0.0
        if (precision + recall) > 0:
            f1 = 2 * (precision * recall) / (precision + recall)

        return {'f1': round(f1, 3), 'precision': round(precision, 3), 'recall': round(recall, 3)}

    def _calculate_coverage_heuristic(self, response, disease_info):
        """Fallback: 当无 Gold Reference 时，检查知识库字段覆盖率"""
        if not disease_info: return 0.0
        total_kws = 0
        hit_kws = 0


        for key in ['desc', 'prevent', 'cause', 'easy_get', 'cure_way']:
            val = disease_info.get(key)
            if val and isinstance(val, str):
                kws = [w for w in jieba.cut(val) if len(w) > 1][:5]
                total_kws += len(kws)
                for kw in kws:
                    if kw in response:
                        hit_kws += 1
        return round(hit_kws / total_kws, 3) if total_kws > 0 else 0.5

    def _is_fuzzy_match(self, target, text):

        if target in text: return True
        # 80分阈值能处理 "2型" vs "二型"
        return fuzz.partial_ratio(target, text) >= 80

    def _construct_natural_ground_truth(self, d, r):
        """将结构化数据转换为自然语言句子"""
        parts = []
        if isinstance(d, dict):
            name = d.get('name', '该疾病')
            if 'desc' in d: parts.append(f"{name}的定义是：{d['desc']}。")
            if 'symptom' in d: parts.append(f"{name}的症状包括：{d['symptom']}。")
            if 'prevent' in d: parts.append(f"预防措施有：{d['prevent']}。")
            if 'treatment' in d: parts.append(f"治疗方法包括：{d['treatment']}。")

        r_str = self._convert_data_to_str(r)
        if r_str: parts.append(f"相关信息：{r_str}")
        return "".join(parts)

    def _convert_data_to_str(self, data):
        """工具：转字符串，只保留 Values"""
        if isinstance(data, dict):
            return " ".join([str(v) for k, v in data.items() if v and k != 'name'])
        elif isinstance(data, list):
            items = []
            for item in data:
                if isinstance(item, dict):
                    val = item.get('target', '') or list(item.values())[0]
                    items.append(str(val))
                else:
                    items.append(str(item))
            return "，".join(items)
        return str(data)


    def calculate_lexical_metrics(self, r, g):
        s = {'bleu-4': 0.0, 'rouge-l': 0.0}
        try:
            # Rouge
            r_cut = " ".join(jieba.cut(r))
            g_cut = " ".join(jieba.cut(g))
            if not g_cut.strip() or not r_cut.strip(): return s

            rouge = self.rouge.get_scores(r_cut, g_cut)[0]
            s['rouge-l'] = round(rouge['rouge-l']['f'], 4)

            # BLEU
            ref_tokens = list(jieba.cut(g))
            hyp_tokens = list(jieba.cut(r))
            cc = SmoothingFunction()
            s['bleu-4'] = round(sentence_bleu([ref_tokens], hyp_tokens,
                                              weights=(0.25, 0.25, 0.25, 0.25),
                                              smoothing_function=cc.method1), 4)
        except:
            pass
        return s


    def calculate_semantic_similarity(self, r, g):
        try:
            e1 = self.encoder.encode(r, convert_to_tensor=True)
            e2 = self.encoder.encode(g, convert_to_tensor=True)
            return round(util.cos_sim(e1, e2).item(), 3)
        except:
            return 0.0



    #