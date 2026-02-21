# -*- coding: utf-8 -*-
import re
import os
import torch
#from sentence_transformers import SentenceTransformer, util
from sentence_transformers import SentenceTransformer, util
import jieba
import numpy as np
from sentence_transformers import SentenceTransformer, util, CrossEncoder


class SemanticReranker:
    """
       [SCI Module] Context Pruning via Semantic Relevance
       作用：计算 User Query 与 Retrieved Triples 的语义相似度，去除噪声。
       """

    def __init__(self):
        # 实际部署时建议下载模型到本地目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        local_model_path = os.path.join(current_dir, 'embedding_model', 'bge-reranker-base')

        print(f"[Reranker] 正在初始化 Cross-Encoder: {local_model_path} ...", flush=True)
        try:
            if os.path.exists(local_model_path):
                self.model = CrossEncoder(local_model_path, max_length=512)
            else:
                self.model = CrossEncoder('BAAI/bge-reranker-base', max_length=512)
            print(" SOTA 重排序模型加载成功！")
        except Exception as e:
            print(f" [Warning] Cross-Encoder 加载失败: {e}")

        # 2. 拼接本地模型的绝对路径
        # 假设结构是: rag_llm/embedding_model/paraphrase-multilingual-MiniLM-L12-v2
        # local_model_path = os.path.join(
        #     current_dir,
        #     'embedding_model',
        #     'paraphrase-multilingual-MiniLM-L12-v2'
        # )
        #
        # print(f"[Reranker] 正在加载本地重排序模型: {local_model_path} ...",flush=True)
        # try:
        #     # 尝试加载本地模型
        #     self.model = SentenceTransformer(local_model_path)
        #     print(" 本地向量模型加载成功！")
        # except Exception as e:
        #     print(f"本地加载失败: {e}")
        #     print(" 正在尝试从 HuggingFace 在线加载 (备用方案)...")
        #     try:
        #         # 如果本地没找到，自动回退到在线下载
        #         self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        #         print(" 在线模型加载成功！")
        #     except Exception as e_online:
        #         print(f" 模型加载彻底失败: {e_online}")
        #         self.model = None




    def rerank(self,query:str,related_info:list,top_k:int=10,threshold:float=-100.0):
        """
         增加 threshold 参数，过滤掉相关度过低的信息
         """
        if not self.model or not related_info:
            return related_info[:top_k]

        #构造候选句子
        #1.将三元组再转为自然语言
        candidates=[]
        for row in related_info:
            text=f"{row['source']}的{self._map_rel(row['rel'])}包含{row['target']}"
            candidates.append([query,text])

        #2.模型打分
        try:
            scores=self.model.predict(candidates)
        except Exception as e:
            print(f"[Rerank Error] 排序出错，降级返回原列表: {e}")
            return related_info[:top_k]

        #3.sigmod归一化
        def sigmoid(x):
            return 1/(1+np.exp(-x))

        scored_results = []
        # 兼容输出可能是标量的情况
        if isinstance(scores, (float, int)):
            scores = [scores]

        for idx, score in enumerate(scores):
            prob = sigmoid(float(score))
            if prob < threshold:
                continue  # 过滤低相关性
            item = related_info[idx].copy()
            item['score'] = float(score)
            item['prob'] = float(prob)
            scored_results.append(item)

        # 4. 排序与截断
        scored_results.sort(key=lambda x: x['score'], reverse=True)
        final_results = scored_results[:top_k]

        if not final_results and related_info:
            return related_info[:3]  # 兜底

        return final_results

        # #为了保持原来的list【dict】结构，手动排序
        # score_idx_pairs=sorted(enumerate(scores.tolist()),key=lambda x:x[1],reverse=True)
        #
        # reranked_results=[]
        # #print("\n重排序细节：")
        # for idx,score in score_idx_pairs:
        #     # 【关键改进】增加阈值过滤
        #     # 只有当相似度大于 0.35 (经验值) 时才保留，防止引入无关噪声
        #     if score<threshold:
        #         continue
        #
        #     item=related_info[idx]
        #     item['score']=score
        #     reranked_results.append(item)
        #
        #     if len(reranked_results)>=top_k:
        #         break
        #
        # if not reranked_results and related_info:
        #     return related_info[:3]
        #
        # return reranked_results

    def _map_rel(self,rel):
        m={

            'drug_of' : '药品生产厂商',
            'recommand_drug': '推荐药物',
            'has_symptom': '症状表现',
            'do_eat': '宜吃食物',
            'no_eat': '忌吃食物',
            'recommand_eat': '推荐食谱',
            'need_check': '所需检查',
            'belongs_to': '所属科室',
            'common_drug': '常用药物',
            'accompany_with': '并发症'

        }
        return m.get(rel,rel)

class SafetyGuard:
    """
   [SCI Module 2] Safety Verification (Adapted for specific relations)
    适应性调整：
    1. 冲突检测 (Conflict): 仅针对 'no_eat' (忌吃食物)。
    2. 外部知识检测 (External Knowledge): 针对药物。如果模型推荐的药不在 'recommand_drug' 或 'common_drug' 中，视为外部知识提示。
    """

    def __init__(self,dict_path='./dict'):
        self.negation_words={'不','无','非','没','禁','忌','慎','少','避免','别'}
        self.uncertainty_words={'可能','大概','大概率','大概率是','也许','猜测','应该','或许','不确定'}

        # 加载全局药物列表
        # 目的：仅用于 SafetyGuard 内部判断是否为药物，不干涉 jieba 分词
        self.global_drug_set=set()
        drug_file=os.path.join(dict_path,'drug.txt')
        try:
            with open(drug_file,'r',encoding='utf-8') as f:
                for line in f:
                    drug=line.strip()
                    if drug:
                        self.global_drug_set.add(drug)
            print(f"[SafetyGuard] 加载全局药物列表成功，共 {len(self.global_drug_set)} 个药物。")
        except Exception as e:
            print(f"[SafetyGuard] 读取全局药物列表失败: {e}")



    def verify(self,response:str,kg_context:dict):
        """
               主验证函数
               :param response: 模型生成的回答
               :param kg_context: 上下文信息，包含 'disease_info' 和 'related_info'
               :return: 警告列表 (List[str])
               """
        warnings=[]

        #1.提取kg中的禁忌信息
        forbidden_items=set()
        recommended_drugs=set()

        related_list=kg_context.get('related_info',[])

        if related_list:
            for item in related_list:
                target=item.get('target')
                rel=item.get('rel')

                if rel =='no_eat':
                    forbidden_items.add(target)
                elif rel in ['recommand_drug','common_drug']:
                    recommended_drugs.add(target)

        #2.提取药物实体
        response_words=set(jieba.cut(response))

        #3.取交集：找出回答中提到的、且在全局药典里的词
        mentioned_drugs=response_words.intersection(self.global_drug_set)

        #3.执行检测逻辑
        for food in forbidden_items:
            if food in response:
                if not self._has_negation(response,food):
                    warnings.append(f"【高危警示】知识库指出应忌食：{food}，但回答中似乎未明确禁止。")

        for drug in mentioned_drugs:
            if drug not in recommended_drugs:
                if not self._has_negation(response,drug):
                    warnings.append(f"【来源提示】药物'{drug}'未收录于当前疾病图谱的推荐列表，请遵医嘱。")

        warnings.extend(self._check_uncertainty( response))

        return warnings

    def _has_negation(self,text,target_word):
        if target_word not in text:
            return False
        for match in re.finditer(re.escape(target_word),text):
            start,end=match.span()
            window=text[max(0,start-10):start]
            if any(neg in window for neg in self.negation_words):
                return True
        return False

    def _check_uncertainty(self, response):
        """
        检测不确定性用语
        """
        warnings = []
        found_words = [w for w in self.uncertainty_words if w in response]
        if found_words:
            warnings.append(f"【模糊建议】回答包含不确定用语({found_words[0]})，建议咨询专业医生。")
        return warnings