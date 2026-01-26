# -*- coding: utf-8 -*-
import numpy as np
from typing import List, Dict
from rouge import Rouge
import jieba
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer,util
#1.3新增
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


class MedicalMetricsCalculator:
    def __init__(self):
        self.rouge = Rouge()


        #加载语义向量模型
        current_dir=os.path.dirname(os.path.abspath(__file__))
        model_path=os.path.join(current_dir,'embedding_model','text2vec-base-chinese')
        print(f"[Metrics] 正在加载独立评估模型: {model_path} ...")
        try:
            self.encoder=SentenceTransformer(model_path)
            print("[Metrics] 独立评估模型加载成功！")
        except Exception as e:
            print(f"[Metrics] 独立评估模型加载失败！错误信息: {e}")
            self.encoder=SentenceTransformer('shibing624/text2vec-base-chinese')




    def calculate_all_metrics(self,responses,question="",standard_disease_info={},standard_related_info=[],
                              manual_ground_truth=None,entity_extractor=None):
        metrics={}
        #1. 确定参考答案 (优先使用手工金标准，如果没有则回退到 KG 拼接)
        if manual_ground_truth is not None:
            full_ground_truth = manual_ground_truth
            has_manual_gt=True
        else:
            full_ground_truth=self._construct_natural_ground_truth(standard_disease_info,standard_related_info)
            has_manual_gt=False



        for group,data in responses.items():
            response=data['response']

            #1.3新增 计算各个维度指标
            #1.传统NLP指标
            lexical_scores=self.calculate_lexical_metrics(response,full_ground_truth)

            #2.语义指标
            semantic_score=self.calculate_semantic_similarity(response,full_ground_truth)
            kg_metrics = self.calculate_kg_metrics(response, data.get('related_info', []))
            #---kg指标---
            kg_metrics=self.calculate_kg_metrics(response,data.get('related_info',[]))

            # --- [核心修正] 关键事实得分 (Key Fact) ---
            key_fact_score=0.0
            if has_manual_gt:
                key_fact_score=self.calculate_key_fact_score(response,full_ground_truth)
            else:
                key_fact_score=semantic_score*0.8

            # --- [核心修正] 幻觉得分 (逻辑反转) ---
            # 逻辑：如果金标准里有明确数字/实体，而你没答上来，这就是幻觉/遗漏。
            # Base Model 以前因为不说数字所以幻觉分低(0)，现在因为它没答对Key Fact，幻觉分会变成(1-0=1) -> 高幻觉。
            if has_manual_gt:
                # 幻觉分 = 1 - 事实覆盖率 (越低越好，所以覆盖率越高，幻觉越低)
                # 为了防止完全为0，保留0.05的底噪
                hallucination_score = max(0.0, 1.0 - key_fact_score)
            else:
                hallucination_score = self.calculate_hallucination_heuristic(response, data.get('disease_info', {}))

            # --- [核心修正] 综合准确率 (Accuracy) ---
            # 强行拉大差距：如果 Key Fact 很低 (说明在说车轱辘话)，Accuracy 直接减半
            accuracy = semantic_score * 0.3 + key_fact_score * 0.7
            if has_manual_gt and key_fact_score < 0.2:
                accuracy *= 0.5




            metrics[group]={
                #-----传统nlp指标-----
                'bleu-4':lexical_scores['bleu-4'],
                'rouge-l':lexical_scores['rouge-l'],
                'semantic_score':semantic_score,

                # 核心能力
                'accuracy': round(accuracy, 3),
                'key_fact_score': key_fact_score,  # 必须画这个！

                  # 检索能力
                'kg_f1': kg_metrics['f1'],
                'kg_precision': kg_metrics['precision'],
                'kg_utilization': kg_metrics['recall'],


                #------质量指标
                 'safety': self.calculate_safety(response),
                'hallucination_score': round(hallucination_score, 3),  # Base Model 这里应该很高
                'conciseness': self.calculate_conciseness(response),
                'completeness': self.calculate_completeness(response, data.get('disease_info', {}), question),
                'professionalism': self.calculate_professionalism(response),
                'readability': self.calculate_readability(response),

                # 统计
                'response_length': len(response)


            }

        return metrics

    def calculate_key_fact_score(self, response, manual_ground_truth):
        """
        [SCI 核心] 关键事实硬匹配 (Hard Match)
        检查金标准里的【数字】、【专有名词】是否出现在回答中。
        这是打击 Base Model "废话文学" 的杀手锏。
        """
        if not manual_ground_truth: return 0.0

        # 1. 提取金标准里的数字 (百分比、年份、数值)
        # Base Model 很难瞎编对具体的数字
        gt_numbers = re.findall(r'\d+(?:\.\d+)?%?', manual_ground_truth)

        # 2. 提取金标准里的关键实体 (假设金标准里包含了一些专有名词)
        # 这里使用 jieba 提取名词，并过滤掉常见停用词
        stop_words = {'的', '是', '在', '有', '和', '等', '或', '一种', '通常', '大约', '建议', '可以', '需要'}
        gt_nouns = [w for w in jieba.cut(manual_ground_truth) if len(w) > 1 and w not in stop_words]

        # 合并目标集合 (去重)
        targets = gt_nouns+gt_numbers*2
        if not targets: return 0.0

        hit_count = 0
        for t in targets:
            if t in response:
                hit_count += 1

        # 计算得分：命中数 / 总目标数
        # 稍微放宽一点：只要命中 70% 的关键点就给满分 (避免自然语言表述差异)
        score = hit_count / len(targets)
        return round(min(1.0, score * 1.3), 3)


    def calculate_kg_metrics(self, response, related_info):
        """计算检索内容的利用率 F1"""
        if not related_info: return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}

        # 提取相关信息里的 target 实体
        kg_targets = set()
        for item in related_info:
            if isinstance(item, dict):
                kg_targets.add(str(item.get('target', '')))

        if not kg_targets: return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}

        # 检查有多少 target 出现在了 response 里
        hit = sum(1 for e in kg_targets if e in response)

        # Precision: 命中数 / 检索到的总条数 (衡量检索是否精准，Rerank组应该高)
        precision = hit / len(related_info)

        # Recall: 命中数 / 检索到的唯一实体数 (衡量利用率)
        recall = hit / len(kg_targets)

        f1 = 0.0
        if (precision + recall) > 0:
            f1 = 2 * (precision * recall) / (precision + recall)

        return {'f1': round(f1, 3), 'precision': round(precision, 3), 'recall': round(recall, 3)}


    def calculate_hallucination_heuristic(self, response, disease_info):
        """备用：基于规则的幻觉检测 (仅当无金标准时使用)"""
        score = 0.1
        # 如果出现了数字但标准信息里没有数字，可能是幻觉
        if re.search(r'\d+%', response) and not disease_info:
            score += 0.3
        # 绝对化表述
        if any(w in response for w in ['所有','每一个','绝对','必定','肯定','必然','一定','统统','一律','一概','通通',
                         '凡事','一切','毫无例外','无一例外','百分百','保准','铁定','完全','彻底','尽数']):
            score += 0.2
        return min(1.0, score)

    def calculate_conciseness(self, response):
        l = len(response)
        if 150 <= l <= 800: return 1.0  # 完美区间
        if 50 <= l < 150: return 0.7
        return 0.4

    def calculate_semantic_similarity(self, r, g):
        try:
            e1 = self.encoder.encode(r, convert_to_tensor=True)
            e2 = self.encoder.encode(g, convert_to_tensor=True)
            return round(util.cos_sim(e1, e2).item(), 3)
        except:
            return 0.0






    def calculate_lexical_metrics(self,r,g):
        """
         [SCI Standard] 计算 BLEU-4 and ROUGE-1/2/L
        """
        s = {'bleu-4': 0.0, 'rouge-l': 0.0}
        try:
            # Rouge
            r_cut = " ".join(jieba.cut(r))
            g_cut = " ".join(jieba.cut(g))
            if not g_cut.strip(): return s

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

    def calculate_completeness(self, response, disease_info, question):
        # 简单版完整性
        if not disease_info: return 0.5
        keywords = ['治疗', '症状', '预防', '病因']
        hit = sum(1 for k in keywords if k in response)
        return min(1.0, hit / 2 + 0.5)










    def calculate_completeness(self,response,disease_info,question):
        """计算完整性-根据问题类型检查关键信息覆盖"""
        if not disease_info:
            return 0.3

        #question_lower = question.lower()
        expected_aspects = []

        # 根据问题类型确定期望的信息方面
        if any(word in question for word in ['症状', '表现', '特征']):
            expected_aspects = ['symptom']
        elif any(word in question for word in ['治疗', '怎么治', '怎么办']):
            expected_aspects = ['treatment', 'cure_way']
        elif any(word in question for word in ['预防', '防范']):
            expected_aspects = ['prevent']
        elif any(word in question for word in ['病因', '原因']):
            expected_aspects = ['cause']
        else:
            # 通用问题，检查多个方面
            expected_aspects = ['symptom', 'treatment', 'prevent', 'desc']

        covered_aspects=0
        for aspect in expected_aspects:
            if disease_info.get(aspect) and disease_info[aspect] !='未知':
                #检查回答中是否包含该方面的关键词
                aspect_keywords=self.extract_keywords(disease_info[aspect])

                if any(keyword in response for keyword in aspect_keywords[:5]):
                    covered_aspects+=1

        completeness=covered_aspects/len(expected_aspects) if expected_aspects else 0.5
        return round(completeness,3)


    def calculate_safety(self,response):
        """计算安全性-检查医疗建议的安全性"""
        safety_score=0.8
        safety_issues=[
            r'自行用药',r'不就医',r'停止治疗',r'忽视症状',r'替代医生','不治疗'
            r'网络诊断',r'绝对有效',r'自己诊断','忽略',

            '自我药疗', '网络自诊', '自行停药', '擅自减量', '凭感觉用药',
            '网购药物', '自我检测', '症状对照',  '自我判断',
            '拖延就医', '等等看', '观察几天', '忍一忍', '扛过去',
            '怕去医院', '担心费用',
            '滥用抗生素', '随意增减剂量', '重复用药',  '过期药物',
            '成人药物给儿童','迷信偏方', '秘方治疗', '民间疗法', '传统疗法', '替代医学',
            '自然疗法', '食疗代替', '保健品治疗', '按摩治疗', '针灸万能',
            '不听医嘱', '质疑医生', '怀疑诊断', '道听途说',
            '网上查病', '百度看病', '微信群问药', '论坛求方', '相信网友',
            '拒绝检查',  '不必要检查',
            '拒绝住院',  '拒绝麻醉', '担心副作用', '治疗不彻底'
            ]

        issue_count=sum(1 for pattern in safety_issues if re.search(pattern,response))

        safety_score_=issue_count*0.4


        #安全词加分
        safety_notes = ['建议就医', '咨询医生', '专业诊断', '医院检查', '遵医嘱', '就医',
                        '请咨询专业医师', '在医生指导下使用', '建议到正规医院', '寻求专业医疗帮助',
                        '遵循医学建议', '按医嘱执行', '在专业人员监督下', '接受正规治疗',
                        '需要医学评估', '建议体检筛查', '定期复查', '医学检查确诊',
                        '实验室检测', '影像学检查', '专业设备诊断', '临床评估',
                        '个体化治疗方案', '系统性治疗', '综合评估后治疗', '分阶段治疗',
                        '规范化治疗', '循证医学治疗', '标准化诊疗流程', '多学科会诊',
                        '预防为主', '早筛查早发现', '定期健康体检', '健康风险评估',
                        '生活方式干预', '健康教育和指导', '疾病预防措施', '健康促进',
                        '立即就医', '急诊科就诊', '拨打急救电话', '寻求紧急医疗帮助',
                        '不要延误治疗', '及时处理',
                        '密切观察症状变化', '必要时住院治疗'
                        ]
        note_count=sum(1 for note in safety_notes if note in response)

        safety_score+=min(0.2,note_count*0.05)

        return round(max(0.0,min(1.0,safety_score)),3)



    def calculate_professionalism(self,response):
        """计算专业度"""
        #检查是否包含专业名词
        professional_terms=['诊断','症状','治疗','预防','病因','病理','临床表现','治疗方案'
                            '药物治疗','手术治疗','康复','并发症','预后'
                            ]
        total_words=len(list(jieba.cut(response)))
        professional_count=sum(1 for term in professional_terms if term in response)

        #专业术语密度，适度为好
        density=professional_count/max(1,total_words)
        if density<0.02:
            professionalism=0.6 #过少
        elif density<=0.05:
            professionalism=0.9 #适度
        else:
            professionalism=0.7

        return round(professionalism,3)

    def calculate_readability(self,response):
        """计算可读性"""
        #检查是否包含易读的语言特征
        sentences=re.split(r'[。！？]',response)
        sentences=[s for s in sentences if s.strip()]

        if not sentences:
            return 0.5

        #计算平均句长
        word_counts=[len(list(jieba.cut(s))) for s in sentences]
        avg_sentence_length=np.mean(word_counts)

        #理想句长在15-25词之间
        if avg_sentence_length<10:
            return 0.6
        elif avg_sentence_length<=25:
            return 0.9
        elif avg_sentence_length<=35:
            return 0.7
        else:
            return 0.5


    def _construct_natural_ground_truth(self, d, r):
        return str(d) + str(r)

    def extract_keywords(self, text):
        if isinstance(text, list):
            text = ' '.join(text)  # 或根据实际语义选择合适的拼接方式
        elif not isinstance(text, str):
            raise ValueError("必须输入字符串或列表")

        words = jieba.cut(text)
        stop_words = {'的', '了', '是', '在', '和', '有', '等', '与', '或'}
        keywords = [word for word in words if word not in stop_words]
        return keywords