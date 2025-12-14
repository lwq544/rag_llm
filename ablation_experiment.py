# -*- coding: utf-8 -*-
import json
import time
import pandas as pd
from typing import List, Dict, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rouge import Rouge
import jieba

from jieba_entity_extractor import EntityExtractor
from jieba_knowledge_retriever import knowledgeRetriever
from config import ENTITY_FILES, NEO4J_CONFIG, MODEL_CONFIG

from unsloth import FastLanguageModel
import torch


class MedicalRagEvaluator:
    def __init__(self):
        self.entity_extractor = EntityExtractor(ENTITY_FILES)
        self.knowledge_retriever=knowledgeRetriever(
            NEO4J_CONFIG["uri"],
            NEO4J_CONFIG["user"],
            NEO4J_CONFIG["password"]
        )

        # self.model=None
        # self.tokenizer=None
        # self.load_models()

        self.base_model=None
        self.base_tokenizer=None
        self.lora_model=None
        self.lora_tokenizer= None

        #评估工具
        self.rouge = Rouge()
        self.load_models()

    def load_models(self):
        """加载模型"""
        print("正在加载模型和分词器，请稍候...")

        #加载基础模型
        if self.base_model is None :
            print("正在加载基础模型，请稍候...")
            try:
                self.base_model,self.base_tokenizer=FastLanguageModel.from_pretrained(
                    model_name="./base_model",
                    max_seq_length=4096,
                    dtype=None,
                    device_map="auto",
                    load_in_4bit=True,
                )
                self.base_model=FastLanguageModel.for_inference(self.base_model)
                print("基础模型加载完成")
            except Exception as e:
                print(f"加载基础模型失败,尝试从HF加载：{str(e)}")
                self.base_model, self.base_tokenizer = FastLanguageModel.from_pretrained(
                    model_name="unsloth/DeepSeek-R1-Distill-Qwen-14B",
                    max_seq_length=4096,
                    dtype=torch.float16,
                    load_in_4bit=True,
                )
                self.base_model = FastLanguageModel.for_inference(self.base_model)
                print("从HF加载基础模型完成")

        if self.lora_model is None :
            print("正在加载微调模型，请稍候...")
            try:
                self.lora_model,self.lora_tokenizer=FastLanguageModel.from_pretrained(
                    model_name="./fine-tuned-model",
                    max_seq_length=4096,
                    dtype=torch.float16,
                    device_map="auto",
                    load_in_4bit=True,
                )
                self.lora_model=FastLanguageModel.for_inference(self.lora_model)
                print("微调模型加载完成")
            except Exception as e:
                print(f"加载微调模型失败,尝试从HF加载：{str(e)}")
                self.lora_model, self.lora_tokenizer =self.base_model,self.base_tokenizer

        chatml_template = (
            "{% if not add_generation_prompt is defined %}"
            "{% set add_generation_prompt = false %}"
            "{% endif %}"
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\n' }}"
            "{% endif %}"
        )

        # 强制应用到 base_tokenizer
        if self.base_tokenizer:
            self.base_tokenizer.chat_template = chatml_template
            # 确保 pad_token 设置正确，防止生成无限长
            if self.base_tokenizer.pad_token_id is None:
                self.base_tokenizer.pad_token_id = self.base_tokenizer.eos_token_id

        # 强制应用到 lora_tokenizer
        if self.lora_tokenizer:
            self.lora_tokenizer.chat_template = chatml_template
            if self.lora_tokenizer.pad_token_id is None:
                self.lora_tokenizer.pad_token_id = self.lora_tokenizer.eos_token_id

        print(" 已强制将 Tokenizer 模板修复为 ChatML 格式")





    def build_rag_prompt_with_chatml(self,messages,user_input,related_info,disease_info):
        """
        使用ChatML格式构建RAG提示词
        """
        context_parts=[]
        if disease_info:
            desc=disease_info.get('desc','')
            prevent=disease_info.get('prevent','')
            treatment=disease_info.get('treatment','')
            cause=disease_info.get('cause','')
            #get_prob=disease_info.get('get_prob','')
            cure_way=disease_info.get('cure_way','')
            cured_prob=disease_info.get('cured_prob','')
            easy_get=disease_info.get('easy_get','')
            cure_lasttime=disease_info.get('cure_lasttime','')
            context_parts.append(
               f"关于'{disease_info.get('name','未知')}'的描述：{desc}它的病因可能是{cause},预防措施为{prevent},治疗方案为{treatment},"
                #f"症状的概率为{get_prob},治法为{cure_way},治愈概率为{cure_prob},易感人群为{easy_get},治疗周期为{cure_lasttime}."
               f"治法为{cure_way},治愈概率为{cured_prob},易感人群为{easy_get},治疗周期为{cure_lasttime}."
            )
        ##智能聚合
        # if related_info:
        #     related_info_context = " ".join(
        #         set([f"{row['source']}的{row['rel']}是{row['target']}" for row in related_info])
        #     )
        #     context_parts.append(f"相关补充信息：{related_info_context}")
        if related_info:
            rel_mapping={
                'recommand_drug': '推荐药物',
                'has_symptom': '症状表现',
                'do_eat': '宜吃食物',
                'no_eat': '忌吃食物',
                'recommand_eat': '推荐食谱',
                'need_check': '所需检查',
                'belongs_to': '所属科室',
                'check': '检查项目',
                'cure_way': '治疗方式',
                'common_drug': '常用药物'
            }

            #使用字典进行分类聚合
            grouped_data={}
            for row in related_info:
                rel_type=row.get('rel')
                target=row.get('target')

                #翻译关系名称
                human_rel=rel_mapping.get(rel_type,rel_type)

                if human_rel not in grouped_data:
                    grouped_data[human_rel]=set()  # 用集合去重
                grouped_data[human_rel].add(target)

            # 限制每个分类下的条目数量（防止食谱太多刷屏）
            MAX_ITEMS_PER_CATEGORY = 10

            formatted_lines = []
            for rel_name, items in grouped_data.items():
                # 转换回列表并截断
                item_list = list(items)[:MAX_ITEMS_PER_CATEGORY]
                item_str = "、".join(item_list)
                formatted_lines.append(f"- {rel_name}：{item_str}")

            #将处理好的人类语言加入上下文
            related_info_context="\n".join(formatted_lines)
            context_parts.append(f"更多关联信息：{related_info_context}")



        background_knowledge="\n".join(context_parts)
        #使用适用于Deepseek-R1的提示风格
        system_prompt=f"""你是一名严谨的医疗智能助手。你的任务是根据下方的【背景知识】回答用户问题。

    ### 严格约束(必须遵守)：
    1. **针对性回答**：用户问什么就答什么。问“饮食”就只答饮食，问“传染”就只答传染。**严禁**答非所问。
    2. **禁止套话**：**严禁**使用“病情分析”、“指导意见”、“以上是对xxx的建议”等网络问答模版。
    3. **风格要求**：回答要简洁、专业、客观，不要像机器人一样啰嗦。
    4. **拒绝误导**：如果背景知识中没有相关信息，请直接说明“资料库中暂无相关数据”，不要编造。
    
    ---
    背景知识：{background_knowledge}
    ---  
     """

        #final_prompt=f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        chat_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        tokenizer=self.lora_tokenizer if self.lora_tokenizer else self.base_tokenizer
        final_prompt=tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True

        )
        print(f"提示词检查:\n{final_prompt[-200:]}")
        return final_prompt

    def build_basic_prompt(self,user_input):
        """构建基础提示词"""
        system_prompt="你是一位专业的医疗助手。其请用通俗易懂的语言回答患者的医疗问题。"

        #final_prompt = f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        chat_messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        tokenizer=self.lora_tokenizer if self.lora_tokenizer else self.base_tokenizer
        final_prompt=tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return final_prompt


    def generate_response_with_base_model(self,prompt):
        """使用基础模型生成响应"""
        try:
            if self.base_model is None :
                self.load_models()

            #编码输入
            inputs=self.base_tokenizer(
                [prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096
            )
            #将输入移动到GPU
            if torch.cuda.is_available():
                inputs={k:v.cuda() for k,v in inputs.items()}

            #生成响应
            outputs=self.base_model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.86,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.1,
            )

            #解码输出
            generated_tokens=outputs[0][inputs["input_ids"].shape[1]:]
            response=self.base_tokenizer.decode(generated_tokens,skip_special_tokens=True)

            return response.strip()

        except Exception as e:
            print(f"基础模型生成失败：{str(e)}")
            return f"模型调用失败:{str(e)}"




    def generate_response_with_lora(self,prompt):
        """使用微调模型生成响应"""
        try :
            if self.lora_model is None :
                self.load_models()
            # --- DEBUG START ---
            print("\n" + "=" * 20 + " DEBUG: PROMPT " + "=" * 20)
            print(f"【输入Prompt末尾500字符】:\n...{prompt[-500:]}")  # 检查是否被截断，是否包含 <|im_start|>assistant
            print("=" * 55)
            # --- DEBUG END ---

            inputs=self.lora_tokenizer(
                [prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096
            )

            # 将输入移动到GPU
            if torch.cuda.is_available():
                inputs={k:v.cuda() for k,v in inputs.items()}

        #input_ids_len=inputs["input_ids"].shape[1]

            #生成响应
            outputs=self.lora_model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.86,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.1,
            )

            # --- DEBUG START ---
            # 打印生成的原始 Token ID，看是不是直接生成了 EOS (通常是 151643 或 151645)
            raw_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            print(f"【生成的原始 Token IDs】: {raw_tokens.tolist()}")
            if len(raw_tokens) == 0:
                print("⚠️ 警告：模型未生成任何 Token！")
            # --- DEBUG END ---

        #generated_tokens=outputs[0][input_ids_len:]
            generated_tokens=outputs[0][inputs["input_ids"].shape[1]:]
            response=self.lora_tokenizer.decode(generated_tokens,skip_special_tokens=True)

            # --- DEBUG START ---
            print(f"【最终解码响应】: {response}")
            print("=" * 55 + "\n")
            # --- DEBUG END ---

            return response.strip()

        except Exception as e:
            print(f"微调模型生成失败：{str(e)}")
            return f"微调模型调用失败:{str(e)}"



    def run_experiment_group(self,group_name,question):
        """运行组实验"""
        start_time=time.time()

        # try:
        #     if group_name=="full_rag":
        #         result=self.full_rag_response(question)
        #     elif group_name=="rag_only":
        #         result=self.rag_only_response(question)
        #     elif group_name=="lora_only":
        #         result = self.lora_only_response(question)
        #     elif group_name=="base_model":
        #         result= self.base_model_response(question)
        #     elif group_name=="kg_only":
        #         result= self.kg_only_response(question)
        #     else:
        #         raise ValueError(f"无效的组名称：{group_name}")
        #
        #     #以下新增
        #     result["response_time"]=time.time()-start_time
        #
        #     return result
        #
        # except Exception as e:
        #     print(f"实验组{group_name}运行失败：{str(e)}")
        #     return {
        #         "response":f"组实验失败：{str(e)}",
        #         "response_time":time.time()-start_time,
        #         "entities":{},
        #         "disease_info":{},
        #         "related_info":[],
        #         "prompt":"",
        #         "model_used":"error",
        #
        #     }

        # 【关键修改 1】: 无论哪个组，先提取标准答案 (Ground Truth)
        # 这样即使是 base_model 组，metrics_calculator 也能拿到 disease_info 来判断准确性
        entities=self.entity_extractor.extract_entities(question)
        disease_name=entities.get("disease",[None])[0]

        #预检索
        gt_disease_info={}
        gt_related_info=[]

        try:
            if disease_name:
                gt_disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
                gt_related_info=self.knowledge_retriever.retrieve_related_info(entities)
        except Exception as e:
            print(f"⚠️ [警告] 知识图谱预检索失败，将跳过GT数据注入。错误信息: {e}")
            gt_disease_info={}
            gt_related_info=[]

        try:
            #将提取的info传递给所有处理函数
           if group_name=="full_rag":
               result=self.full_rag_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="rag_only":
               result=self.rag_only_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="lora_only":
               result = self.lora_only_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="base_model":
               result= self.base_model_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="kg_only":
               result= self.kg_only_response(question, entities,gt_disease_info,gt_related_info)
           else:
               raise ValueError(f"无效的组名称：{group_name}")
           result["response_time"]=time.time()-start_time
           return result
        except Exception as e:
            print(f"实验组{group_name}运行失败：{str(e)}")
            return {
                "response":f"实验组失败：{str(e)}",
                "response_time":time.time()-start_time,
                "entities":entities,
                "disease_info":gt_disease_info,
                "related_info":[],
                "prompt":"",
                "model_used":"error",
            }



    def full_rag_response(self,question,entities,disease_info,related_info):
        """完整的RAG系统"""
        # entities=self.entity_extractor.extract_entities(question)
        # disease_name=entities.get("disease",[None])[0]
        #
        # if disease_name:
        #     disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
        #     related_info=self.knowledge_retriever.retrieve_related_info(entities)
        # else:
        #     disease_info={}
        #     related_info=[]

        #构建提示词 参数名需要更改
        prompt=self.build_rag_prompt_with_chatml([],question,related_info,disease_info)

        #使用微调模型
        response=self.generate_response_with_lora(prompt)

        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":related_info,
            "prompt":prompt,
            "model_used":"lora_rag"
        }

    def rag_only_response(self,question,entities,disease_info,related_info):
        """仅RAG（基础模型+知识图谱）"""
        # entities=self.entity_extractor.extract_entities(question)
        # disease_name=entities.get("disease",[None])[0]
        # if disease_name:
        #     disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
        #     related_info=self.knowledge_retriever.retrieve_related_info(entities)
        # else:
        #     disease_info={}
        #     related_info=[]
        prompt=self.build_rag_prompt_with_chatml([],question,related_info,disease_info)
        response=self.generate_response_with_base_model(prompt)
        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":related_info,
            "prompt":prompt,
            "model_used":"base_model"
        }

    def lora_only_response(self,question,entities,disease_info,related_info):
        """仅微调模型(无知识图谱)"""
        prompt=self.build_basic_prompt(question)
        response=self.generate_response_with_lora(prompt)
        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":related_info,
            "prompt":prompt,
            "model_used":"lora"
        }

    def base_model_response(self,question,entities,disease_info,related_info):
        """仅基础模型(无rag无微调)"""
        prompt=self.build_basic_prompt(question)
        response=self.generate_response_with_base_model(prompt)
        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":related_info,
            "prompt":prompt,
            "model_used":"base"
        }
    def kg_only_response(self,question,entities,disease_info,related_info):
        """仅知识图谱"""
        # entities=self.entity_extractor.extract_entities(question)
        # print(f"[debug]提取的实体：{entities}")
        # disease_name=entities.get("disease",[None])[0]
        # print(f"[debug]疾病名称：{disease_name}")
        # if disease_name:
        #     disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
        #     print(f"[debug]检索到的疾病信息：{disease_info}")
        #     related_info=self.knowledge_retriever.retrieve_related_info(entities)
        #     print(f"[debug]检索到的相关信息：{related_info}")
        #
        #     response=self.format_kg_info(disease_info,related_info)
        # else:
        #     response="未找到疾病信息"
        #     disease_info={}
        #     related_info=[]
        #     print(f"[debug]未提取到疾病名称")
        if disease_info or related_info:
            response=self.format_kg_info(disease_info,related_info)
        else:
            response="未找到知识图谱信息"

        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":related_info,
            "prompt":"仅知识图谱检索",
            "model_used":"none"
        }

    def format_kg_info(self,disease_info,related_info):
        """格式化知识图谱信息"""
        # parts=[]
        # if disease_info.get('name'):
        #     parts.append(f"疾病名称：{disease_info['name']}")
        #
        # if disease_info.get('desc'):
        #     parts.append(f"疾病描述：{disease_info['desc']}")
        #
        # if disease_info.get('symptoms'):
        #     parts.append(f"症状：{','.join(disease_info['symptoms'])}")
        #
        # if disease_info.get('treatment'):
        #     parts.append(f"治疗：{disease_info['treatment']}")
        #
        # if disease_info.get('prevent'):
        #     parts.append(f"预防：{disease_info['prevent']}")
        #
        # if related_info:
        #    parts.append(f"相关信息：")
        #    for rel in related_info[:3]:
        #        parts.append(f"-{rel['source']}的{rel['rel']}是{rel['target']}")
        #
        # return "\n".join(parts) if parts else "未找到知识图谱信息"
        parts = []

        # 1. 优先展示疾病核心字段
        if disease_info.get('name'):
            parts.append(f"【疾病名称】：{disease_info['name']}")

        # 限制描述长度，避免刷屏
        if disease_info.get('desc'):
            desc = str(disease_info['desc'])
            if len(desc) > 200: desc = desc[:200] + "..."
            parts.append(f"【描述】：{desc}")

        if disease_info.get('symptoms'):
            parts.append(f"【症状】：{disease_info['symptoms']}")

        if disease_info.get('treatment'):
            parts.append(f"【治疗】：{disease_info['treatment']}")

        # 2. 限制相关信息展示数量
        # kg_only 组是直接给人看的，可以稍微多一点，但也不要太多
        MAX_DISPLAY_RELS = 20

        if related_info:
            parts.append(f"【知识图谱关联信息 (Top {MAX_DISPLAY_RELS})】：")
            # 去重
            unique_rels = []
            seen = set()
            for rel in related_info:
                rel_str = f"{rel['source']}-{rel['rel']}->{rel['target']}"
                if rel_str not in seen:
                    unique_rels.append(rel_str)
                    seen.add(rel_str)

            # 截断并格式化
            for i, rel_str in enumerate(unique_rels[:MAX_DISPLAY_RELS]):
                parts.append(f"{i + 1}. {rel_str}")

            if len(unique_rels) > MAX_DISPLAY_RELS:
                parts.append(f"... (共 {len(unique_rels)} 条，已省略剩余部分)")

        return "\n".join(parts) if parts else "未找到知识图谱信息"





