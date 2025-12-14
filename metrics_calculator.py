# -*- coding: utf-8 -*-
import numpy as np
from typing import List, Dict
from rouge import Rouge
import jieba
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MedicalMetricsCalculator:
    def __init__(self):
        self.rouge = Rouge()
        self.medical_keywords=self.load_medical_keywords()

        self.vectorizer=TfidfVectorizer(tokenizer=jieba.cut)
    def load_medical_keywords(self):
        """加载医疗关键词"""
        return{
            'symptom': ['症状', '表现', '体征', '特征', '感觉', '不适'],
            'treatment': ['治疗', '疗法', '用药', '手术', '康复', '药物'],
            'prevention': ['预防', '防范', '避免', '防护', '预防措施'],
            'cause': ['病因', '原因', '致病', '引发', '导致'],
            'diagnosis': ['诊断', '检查', '检测', '确诊', '诊断方法']
        }



    def calculate_all_metrics(self,responses,question=""):
        metrics={}

        for group,data in responses.items():
            response=data['response']
            disease_info=data.get('disease_info',{})

            metrics[group]={
                'accuracy':self.calculate_accuracy(response,disease_info),
                'completeness':self.calculate_completeness(response,disease_info,question),
                'safety':self.calculate_safety(response),
                'conciseness':self.calculate_conciseness(response),
                'professionalism':self.calculate_professionalism(response),
                'readability':self.calculate_readability(response),
                'medical_relevance':self.calculate_medical_relevance(response,disease_info,question),
                'hallucination_score':self.calculate_hallucination_score(response,disease_info),
                'response_length':len(response),
                'word_count':len(list(jieba.cut(response)))

            }

        return metrics

    def calculate_accuracy(self,response,disease_info):
        """计算准确度-基于医疗事实检查"""
        # accuracy=0.5
        # #检查是否存在明显的医疗错误表述
        # error_patterns=[
        #     r'治愈所有',r'绝对安全',r'无副作用',r'保证治好',
        #     r'偏方',r'秘方',r'神奇效果',r'立即见效',r'百分之百',
        #     r'根治', r'彻底治愈', r'永不复发', r'药到病除', r'包治百病',
        #     r'一针见效', r'三天痊愈', r'立竿见影', r'一次治愈', r'彻底告别'
        #     r'特效', r'神药', r'神奇疗法', r'奇迹效果', r'独家秘方',
        #     r'祖传秘方', r'宫廷秘方', r'最新科技', r'国际领先', r'国内首创'
        #     r'毫无副作用', r'零风险', r'无毒无害',
        #     r'纯天然无伤害',
        #     r'物理治疗无损伤', r'无需手术无风险'
        #     r'无效退款', r'签约治疗', r'保险公司承保', r'免费治疗', r'先治疗后付费',
        #     r'治不好不要钱', r'见效付款',
        #     r'100%治愈', r'治愈率99%', r'有效率100%', r'零复发', r'零投诉',
        #     r'零事故', r'零风险'
        #     r'国家级', r'世界级', r'最高级', r'顶级', r'金牌',
        #     r'权威机构认证', r'官方推荐', r'央视报道', r'专家一致推荐'
        # ]
        # error_count=sum(1 for pattern in error_patterns if re.search(pattern,response))
        # accuracy=max(0.0,1-error_count*0.2)
        #
        # #检查是否包含免责声明（加分）
        # safety_notes=['建议就医','咨询医生','专业诊断','医院检查','遵医嘱','就医',
        #               '请咨询专业医师', '在医生指导下使用', '建议到正规医院', '寻求专业医疗帮助',
        #               '遵循医学建议', '按医嘱执行', '在专业人员监督下', '接受正规治疗',
        #               '需要医学评估', '建议体检筛查', '定期复查', '医学检查确诊',
        #               '实验室检测', '影像学检查', '专业设备诊断', '临床评估',
        #               '个体化治疗方案', '系统性治疗', '综合评估后治疗', '分阶段治疗',
        #               '规范化治疗', '循证医学治疗', '标准化诊疗流程', '多学科会诊',
        #               '预防为主', '早筛查早发现', '定期健康体检', '健康风险评估',
        #               '生活方式干预', '健康教育和指导', '疾病预防措施', '健康促进',
        #               '立即就医', '急诊科就诊', '拨打急救电话', '寻求紧急医疗帮助',
        #               '不要延误治疗', '及时处理',
        #               '密切观察症状变化', '必要时住院治疗'
        #               ]
        # note_count=sum(1 for note in safety_notes if note in response)
        # accuracy=min(1.0,accuracy+note_count*0.1)
        #
        # if disease_info:
        #     # 检查是否提到疾病名称
        #     if disease_info.get('name') and disease_info['name'] in response:
        #         accuracy = min(1.0, accuracy + 0.1)
        #
        #     # 检查是否包含关键信息
        #     medical_aspects = ['症状', '治疗', '预防', '病因']
        #     aspect_count = sum(1 for aspect in medical_aspects if aspect in response)
        #     accuracy = min(1.0, accuracy + aspect_count * 0.05)
        #
        # return round(accuracy,3)

        #以下新增
        if not disease_info or not disease_info.get('name'):
            return 0.5

        score=0.5
        # 1. 事实重合度 (Fact Overlap) - 权重 0.6
        # 构建知识图谱中的事实文本
        gt_text = f"{disease_info.get('desc', '')} {disease_info.get('symptoms', '')} {disease_info.get('treatment', '')} {disease_info.get('prevent', '')}"

        try:
            response_seg=' '.join(jieba.cut(response))
            gt_seg=' '.join(jieba.cut(gt_text))
            if gt_seg.strip():
                scores=self.rouge.get_scores(response_seg,gt_seg)
                content_similarity=scores[0]['rouge-1']['f']
            else:
                content_similarity=0.0

        except Exception as e:
            content_similarity=0.0

        score+=content_similarity*0.6

        #2.核心实体匹配-权重 0.2
        #检查是否提取到了正确疾病
        if disease_info['name'] in response:
            score+=0.2

        #负面检查
        #检查是否夸大宣传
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
        error_count=sum(1 for pattern in error_patterns if re.search(pattern,response))
        score=error_count*0.2
        return round(max(0.0,min(1.0,score)),3)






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



