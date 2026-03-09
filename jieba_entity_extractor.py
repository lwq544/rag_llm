# -*- coding: utf-8 -*-
import jieba
import jieba.posseg as pseg
import json
import re


###抽取实体


# class EntityExtractor:
#     def __init__(self,entity_files):
#         '''初始化实体抽取器'''
#         self.entity_files =entity_files
#         self.load_entities()
#
#     def load_entities(self):
#         self.entities = {entity_type: set() for entity_type in self.entity_files}
#         for entity_type, paths in self.entity_files.items():
#             # 遍历路径列表
#             for path in paths:
#                 try:
#                     with open(path, 'r', encoding='utf-8') as f:
#                         self.entities[entity_type].update(line.strip() for line in f)
#                 except FileNotFoundError:
#                     print(f"文件 {path} 未找到。")
#             # 添加自定义词性标签
#             for word in self.entities[entity_type]:
#                 jieba.add_word(word, tag=f'n_{entity_type}')
#
#
#
#     def extract_entities(self,text):
#         '''
#         从文本中提取实体
#         :param text:
#         :return: 字典
#         '''
#         words=pseg.cut(text)
#         tap_mapping={f'n_{k}': k for k in self.entity_files.keys()}
#         result={v:[] for v in tap_mapping.values()}
#         for word,flag in words:
#             if flag in tap_mapping:
#                 entity_type=tap_mapping[flag]
#                 result[entity_type].append(word)
#         return result

class EntityExtractor:
    def __init__(self,entity_files,llm_predictor=None):
        '''
        初始化实体抽取器
        :param entity_files: 实体词典路径字典
        :param llm_predictor: (可选) 传入一个能够生成文本的函数或模型对象，用于LLM辅助提取
        '''

        self.entity_files = entity_files
        self.llm_predictor = llm_predictor  # 这是一个新接口，允许传入大模型
        self.load_entities()

    def load_entities(self):
        self.entities={entity_type:set() for entity_type in self.entity_files}
        for entity_type,paths in self.entity_files.items():
            # 遍历路径列表
            for path in paths:
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        self.entities[entity_type].update(line.strip() for line in f)
                except FileNotFoundError:
                    print(f"文件 {path} 未找到。")
            # 添加自定义词性标签
            for word in self.entities[entity_type]:
                jieba.add_word(word, tag=f'n_{entity_type}')


    def extract_entities(self,text):
        #-----阶段1 字典规则提取
        words=pseg.cut(text)
        tap_mapping={f'n_{k}': k for k in self.entity_files.keys()}
        result={v:[] for v in tap_mapping.values()}

        found_flag= False
        for word,flag in words:
            if flag in tap_mapping:
                entity_type=tap_mapping[flag]
                result[entity_type].append(word)
                found_flag=True

        #-----阶段2 LLM辅助提取
        if self.llm_predictor and (not result.get('disease') and not result.get('symptom')):
            print("[EntityExtractor] 规则提取未命中，正在调用 LLM 进行语义NER...")
            llm_entities = self._extract_with_llm(text)

            for k,v in llm_entities.items():
                if k in result:
                    result[k]=list(set(result[k]+v))

        return result

    def _extract_with_llm(self,text):
        '''
        使用LLM辅助提取实体
        :param text: 输入文本
        :return: 字典，包含疾病和症状实体
        '''
        # 构建LLM输入
        prompt = f"""
        你是一个专业的医疗实体识别助手。请从用户输入的文本中提取以下类型的实体：
疾病(disease), 症状(symptom), 药物(drug), 检查(check), 食物(food)。

输入示例: "我最近头痛，吃了阿莫西林没用"
输出JSON: {{"disease": [], "symptom": ["头痛"], "drug": ["阿莫西林"], "check": [], "food": []}}

输入: "{text}"
输出JSON:
"""


        # 解析LLM输出
        try:
            # response_text=self.llm_predictor(prompt)
            # match=re.search(r'\{.*\}', response_text.replace('\n', ''), re.DOTALL)
            # if match:
            #     json_str=match.group()
            #     return json.loads(json_str)
            #3.4以上屏蔽，以下新增
            response_text = self.llm_predictor(prompt)
            # 找到第一个 '{' 和最后一个 '}' 的位置，精准截取 JSON 字符串
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx + 1]
                # 清除可能导致解析失败的换行符
                json_str = json_str.replace('\n', '')
                return json.loads(json_str)

        except Exception as e:
            # print(f"LLM 提取失败：{e}")#以下两行3.4删除，并修改为pass
            # return {}
            pass


        return {}
