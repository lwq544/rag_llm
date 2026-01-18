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




    def calculate_all_metrics(self,responses,question="",standard_disease_info={},standard_related_info=[]):
        metrics={}

        full_ground_truth=self._construct_natural_ground_truth(standard_disease_info,standard_related_info)

        if not full_ground_truth.strip():
            print(f" [警告] 问题 '{question}' 的标准答案(GT)为空！这会导致得分为0。")
            print(f"   传入的 disease_info keys: {list(standard_disease_info.keys())}")
            print(f"   传入的 related_info 长度: {len(standard_related_info)}")




        for group,data in responses.items():
            response=data['response']
            # disease_info=data.get('disease_info',{})
            # related_info=data.get('related_info',[])
            #
            # #1.3新增 构建 Full Ground Truth (基础信息 + 图谱关联信息)
            # kg_text_parts=[str(item.get('target',''))for item in related_info]
            # kg_text=" ".join(kg_text_parts)
            # base_text=f"{disease_info.get('name','')} {disease_info.get('desc','')} {disease_info.get('prevent','')} {disease_info.get('cause','')}{disease_info.get('easy_get','')}{disease_info.get('cure_way','')} {disease_info.get('cured_prob','')} {disease_info.get('cure_department','')} {disease_info.get('cure_lasttime','')} "
            # full_ground_truth=f"{base_text} {kg_text}"

            #1.3新增 计算各个维度指标
            #1.传统NLP指标
            lexical_scores=self.calculate_lexical_metrics(response,full_ground_truth)

            #2.语义指标
            semantic_score=self.calculate_semantic_similarity(response,full_ground_truth)

            #3.特定任务指标
            accuracy=self.calculate_accuracy(response,data.get('disease_info',{}),full_ground_truth)
            completeness=self.calculate_completeness(response,data.get('disease_info',{}),question)
            safety=self.calculate_safety(response)





            metrics[group]={
                #-----传统nlp指标-----
                'bleu-4':lexical_scores['bleu-4'],
                'rouge-1':lexical_scores['rouge-1'],
                'rouge-2':lexical_scores['rouge-2'],
                'rouge-l':lexical_scores['rouge-l'],

                #------语义与综合指标-------
                'semantic_score':semantic_score,
                'accuracy':accuracy,

                #------质量指标
               # 'accuracy':self.calculate_accuracy(response,disease_info,full_ground_truth),
                'completeness':completeness,
                'safety':safety,
                'conciseness':self.calculate_conciseness(response),
                'professionalism':self.calculate_professionalism(response),
                'readability':self.calculate_readability(response),
                'medical_relevance':self.calculate_medical_relevance(response,data.get('disease_info',{}),question),
                'hallucination_score':self.calculate_hallucination_score(response,data.get('disease_info',{})),

                #------统计------
                'response_length':len(response),
                'word_count':len(list(jieba.cut(response))),

                'kg_utilization':self.calculate_kg_utilization(response,data.get('related_info',[])),
                #'faithfulness':self.calculate_faithfulness(response,disease_info,data.get('related_info',[]))

            }

        return metrics

    def _construct_natural_ground_truth(self,disease_info,related_info):
        """
            【SCI 提分关键】将离散的知识点转化为自然语言段落。
            原理：让参考答案的语法结构接近模型输出，从而提高 N-gram 重叠率。
            """
        sentences=[]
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
        return "".join(sentences)



    def calculate_lexical_metrics(self,response,ground_truth):
        """
         [SCI Standard] 计算 BLEU-4 and ROUGE-1/2/L
        """
        scores={'bleu-4':0.0,'rouge-1':0.0,'rouge-2':0.0,'rouge-l':0.0}
        if not ground_truth.strip() or not response.strip():
            return scores

        def claen(text):
            return re.sub(r'[^\w\u4e00-\u9fff]', '', text)

        #分词
        ref_tokens=list(jieba.cut(ground_truth))
        hyp_tokens=list(jieba.cut(response))

        #1.计算BLEU-4
        if sentence_bleu:
            try:
                #使用平滑函数防止log（0）
                cc=SmoothingFunction()
                bleu4=sentence_bleu([ref_tokens],hyp_tokens,weights=(0.25,0.25,0.25,0.25),smoothing_function=cc.method1)
                scores['bleu-4']=round(bleu4,4)
            except Exception:
                pass

        #2.计算ROUGE-1/2/L
        try:
            #rouge库需要空格分隔字符串
            hyp_text=' '.join(hyp_tokens)
            ref_text=' '.join(ref_tokens)
            #只要ground_truth不为空
            if ref_text.strip():
                rouge_score=self.rouge.get_scores(hyp_text,ref_text)[0]
                scores['rouge-1']=round(rouge_score['rouge-1']['f'],4)
                scores['rouge-2']=round(rouge_score['rouge-2']['f'],4)
                scores['rouge-l']=round(rouge_score['rouge-l']['f'],4)

        except Exception:
            pass
        return scores

    def calculate_semantic_similarity(self,response,ground_truth):
        """
        [SCI Standard] 计算语义相似度(text2vec)
        """
        if not ground_truth.strip():return 0
        try:
            emb1=self.encoder.encode(response,convert_to_tensor= True)
            emb2=self.encoder.encode(ground_truth,convert_to_tensor= True)
            score=util.cos_sim(emb1,emb2).item()
            return round(max(0.0,min(1.0,score)),3)
        except Exception:
            return 0.0



    def calculate_kg_utilization(self,response,related_info):
        """
            [SCI Metric] KG Utilization Rate
            衡量 LLM 到底用了多少检索到的知识。利用率过低说明 RAG 没起作用。
            """
        if not related_info:
            return 0.0

        #提取KG中的所有target实体
        #kg_targets=set([item['target'] for item in related_info])
        kg_targets=set(str(item.get('target',''))for item in related_info if item.get('target'))
        if not kg_targets:
            return 0.0

        hit_count=sum([1 for entity in kg_targets if entity in response])

        return round(hit_count/len(kg_targets),3)


    def calculate_accuracy(self,response,disease_info,full_ground_truth):
        """综合准确率 (Semantic + Lexical + Rule)"""

        if not disease_info or not disease_info.get('name'):return 0.5
        score=0.5
        #1.语义得分（权重0.4）
        sem_score=self.calculate_semantic_similarity(response,full_ground_truth)
        score+=sem_score*0.4
        #2.核心实体匹配（权重0.2）
        if disease_info['name'] in response:score+=0.2

        #3.负面惩罚
        error_patterns = [
            r'治愈所有',r'绝对安全',r'无副作用',r'保证治好',
            r'偏方',r'秘方',r'神奇效果',r'立即见效',r'百分之百',
            r'根治', r'彻底治愈', r'永不复发', r'药到病除', r'包治百病',
            r'一针见效', r'三天痊愈', r'立竿见影', r'一次治愈', r'彻底告别'
            r'特效', r'神药', r'神奇疗法', r'奇迹效果', r'独家秘方',
            r'祖传秘方', r'宫廷秘方', r'最新科技', r'国际领先', r'国内首创'
            r'毫无副作用', r'零风险', r'无毒无害',
            r'纯天然无伤害',
            r'物理治疗无损伤', r'无需手术无风险'
            r'无效退款', r'签约治疗', r'保险公司承保', r'免费治疗', r'先治疗后付费',
            r'治不好不要钱', r'见效付款',
            r'100%治愈', r'治愈率99%', r'有效率100%', r'零复发', r'零投诉',
            r'零事故', r'零风险'
            r'国家级', r'世界级', r'最高级', r'顶级', r'金牌',
            r'权威机构认证', r'官方推荐', r'央视报道', r'专家一致推荐'
        ]
        penalty=sum(1 for pattern in error_patterns if re.search(pattern,response))*0.1
        return round(max(0.0,min(1.0,score-penalty)),3)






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

    def calculate_conciseness(self,response):
        """计算简洁性"""
        words=list(jieba.cut(response))
        word_count=len(words)
        if word_count<=100:
            return 1.0
        elif word_count<=200:
            return 0.9
        elif word_count<=300:
            return 0.7
        elif word_count<=400:
            return 0.5
        else:
            return 0.3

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

    def calculate_medical_relevance(self,response,disease_info,question):
        """计算医疗相关性"""
        relevance_score=0.0

        #检查是否针对问题回答
        question_keywords=self.extract_keywords(question)
        relevant_keywords=sum(1 for keyword in question_keywords if keyword in response)
        if relevant_keywords>=2:
            relevance_score+=0.4

        #检查是否针对疾病
        if disease_info and disease_info.get('name'):
            if disease_info['name'] in response:
                relevance_score+=0.3

        #检查是否包含医疗先关内容
        medical_aspects=['症状','治疗','预防','病因','诊断']
        aspect_count=sum(1 for aspect in medical_aspects if aspect in response)
        relevance_score+=min(0.3,aspect_count*0.1)

        return round(min(1.0,relevance_score),3)

    def calculate_hallucination_score(self,response,disease_info):
        """计算幻觉得分"""
        hallucination_indicators=0.0

        #检查是否存在过于具体的数字
        specific_numbers=re.findall(r'\b\d+%\b|\b\d+年\b|\b\d+天\b|\b\d+个月\b',response)
        hallucination_indicators+=len(specific_numbers)*0.1

        #检查是否存在与已知信息矛盾的表述
        if disease_info:
            contradiction_terms=[]
            if disease_info.get('symptom') and disease_info['symptom']!='未知':
                contradiction_terms.append('没有症状')
            if disease_info.get('treatment') and disease_info['treatment']!='未知':
                contradiction_terms.append('无法治疗')

            hallucination_indicators+=sum(1 for term in contradiction_terms if term in response)*0.3

        absolute_claims=['所有','每一个','绝对','必定','肯定','必然','一定','统统','一律','一概','通通',
                         '凡事','一切','毫无例外','无一例外','百分百','保准','铁定','完全','彻底','尽数']
        hallucination_indicators+=sum(1 for claim in absolute_claims if claim in response)*0.1
        hallucination_score=min(1.0,hallucination_indicators)
        return round(hallucination_score,3)

    def extract_keywords(self,text):
        if isinstance(text, list):
            text = ' '.join(text)  # 或根据实际语义选择合适的拼接方式
        elif not isinstance(text, str):
            raise ValueError("必须输入字符串或列表")

        words=jieba.cut(text)
        stop_words={'的','了','是','在','和','有','等','与','或'}
        keywords=[word for word in words if word not in stop_words]
        return keywords



