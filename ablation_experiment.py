# -*- coding: utf-8 -*-
import json
import time
import re
import traceback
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
from rag_enhancer import SemanticReranker, SafetyGuard


class MedicalRagEvaluator:
    def __init__(self):
        self.entity_extractor = EntityExtractor(ENTITY_FILES)
        self.knowledge_retriever=knowledgeRetriever(
            NEO4J_CONFIG["uri"],
            NEO4J_CONFIG["user"],
            NEO4J_CONFIG["password"]
        )

        # 【SCI 创新点集成】初始化增强模块
        # =================================================
        print("正在初始化 RAG 增强模块 (Reranker & SafetyGuard)...",flush=True)
        self.reranker = SemanticReranker()
        self.safety_guard = SafetyGuard()


        # self.base_model=None
        # self.base_tokenizer=None
        # self.lora_model=None
        # self.lora_tokenizer= None
        self.model=None
        self.tokenizer=None

        #评估工具
        self.rouge = Rouge()
        self.load_models()

    def load_models(self):
        """
        【优化版加载逻辑】
        只加载一个 LoRA 模型。
        当需要 Base Model 时，通过 disable_adapter() 动态禁用 LoRA 权重。
        """

        if self.model is None :
            print("正在加载模型 (LoRA 模式，将用于动态切换)...",flush=True)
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
                print(f"加载微调模型失败,降级使用基础模型：{str(e)}")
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

    def _simple_llm_call(self,prompt):
        """ 包装 LLM 生成函数，供 EntityExtractor 使用 (Few-shot NER) """
        if self.base_model is None:
            self.load_models()
        return self.generate_response_with_base_model(prompt)





    def build_rag_prompt_with_chatml(self,messages,user_input,related_info,disease_info):
        """
        构建 RAG 提示词
        逻辑：基础档案 (Nodes) + 关联列表 (Relations)，两者互补不重叠
        """
        context_parts=[]
        target_disease = disease_info.get('name', '该疾病') if disease_info else '该疾病'
        #1.处理disease_info 基础档案---节点属性
        if disease_info:
            def safe_cut(text):
                return str(text)[:300]+"..." if len(str(text)) > 300 else str(text)

            name=disease_info.get('name','未知疾病')
            desc=disease_info.get('desc','暂无描述')
            prevent=disease_info.get('prevent','暂无预防措施')
            cause=disease_info.get('cause','暂无病因信息')
            #get_prob=disease_info.get('get_prob','')
            cure_way=disease_info.get('cure_way','暂无治疗方案')
            cured_prob=disease_info.get('cured_prob','暂无治愈概率信息')
            easy_get=disease_info.get('easy_get','暂无易感人群信息')
            cure_lasttime=disease_info.get('cure_lasttime','暂无治疗周期信息')

            basic_info_str=(
                f"【疾病基础档案】\n"
                f"名称：{name}\n"
                f"描述：{desc}\n"
                f"预防：{prevent}"
                f"成因：{cause}\n"
                f"治疗方案：{cure_way}\n"
                f"治愈概率：{cured_prob}\n"
                f"易感人群：{easy_get}\n"
                f"治疗周期：{cure_lasttime}\n"
            )

            context_parts.append(basic_info_str)
        ##智能聚合


        #2.处理related_info 关联信息---边属性
        if related_info:
            rel_mapping={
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
            MAX_ITEMS_PER_CATEGORY = 6

            formatted_lines = []
            for rel_name, items in grouped_data.items():
                # 限制没类数量，防止刷屏
                item_list = list(items)[:MAX_ITEMS_PER_CATEGORY]
                item_str = "、".join(item_list)
                formatted_lines.append(f"- {rel_name}：{item_str}")

            #将处理好的人类语言加入上下文
            if formatted_lines:
                related_str="\n".join(formatted_lines)
                context_parts.append(f"临床关联信息：{related_str}")



        background_knowledge="\n".join(context_parts)
        #使用适用于Deepseek-R1的提示风格

        system_prompt=f"""你是一名严谨的医疗智能助手。你的任务是根据下方的【背景知识】回答用户问题。

    ### 严格约束(必须遵守)：
    1. **针对性回答**：用户问什么就答什么。问“饮食”就只答饮食，问“传染”就只答传染。**严禁**答非所问。
    2. **禁止套话**：**严禁**使用“病情分析”、“指导意见”、“以上是对xxx的建议”等网络问答模版。
    3. **风格要求**：回答要简洁、专业、客观，不要像机器人一样啰嗦,分点作答，语言通俗。
    4. **拒绝误导**：如果背景知识中没有相关信息，请直接说明“资料库中暂无相关数据”，不要编造。
    5.**必须点题**：回答的第一句话必须包含疾病名称“{target_disease}”以及用户问题中的核心关键词。
    6. **极度简洁**：只回答最核心的3-4点信息，去除废话。
    7. **字数限制**：将回答严格控制在350字以内。
    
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
        if self.base_model is None:self.load_models()
        return self._generate(self.base_model,self.base_tokenizer,prompt,temp=0.7)

    def generate_response_with_lora(self,prompt):
        """使用微调模型生成响应"""
        if self.lora_model is None:self.load_models()
        return self._generate(self.lora_model,self.lora_tokenizer,prompt,temp=0.9,rep_penalty=1.2)

    def _generate(self,model,tokenizer,prompt,temp=0.7,rep_penalty=1.1):
        """生成响应"""
        try:
            inputs=tokenizer(
                [prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096
            )
            if torch.cuda.is_available():
                inputs={k:v.cuda() for k,v in inputs.items()}

            # 构建安全的停止符列表

            terminators=[]

            #1.加入默认的EOS Token
            if tokenizer.eos_token_id is not None:
                terminators.append(tokenizer.eos_token_id)

            # 2. 尝试加入特殊停止符 (DeepSeek/Qwen 常用 <|im_end|>)
             # 我们只加入分词器能识别的 ID
            potential_stop_tokens = ["<|im_end|>", "</s>", "<|endoftext|>"]

            for token_str in potential_stop_tokens:
                # 获取该字符串对应的 ID
                token_id = tokenizer.convert_tokens_to_ids(token_str)

                if isinstance(token_id,int) and token_id is not None:
                    terminators.append(token_id)

            terminators=list(set(terminators))

            if not terminators:
                print("[Warning] 未找到有效的停止符，使用默认配置")
                terminators=None

            if tokenizer.pad_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            outputs=model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=temp,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=rep_penalty,
                eos_token_id=terminators,# 【关键】告诉模型遇到这些ID就立刻停止 新增
                pad_token_id=tokenizer.pad_token_id
            )
            generated_tokens=outputs[0][inputs["input_ids"].shape[1]:]
            response=tokenizer.decode(generated_tokens,skip_special_tokens=True).strip()

            # 【二次清洗】防止 skip_special_tokens 没洗干净
            return self._clean_response(response)
        except Exception as e:
            traceback.print_exc()
            print(f"生成失败:{str(e)}")
            return f"生成失败:{str(e)}"

    def _clean_response(self,text):
        """清洗模型输出中的残留标签"""
        text=re.sub(r'<think>.*?</think>','',text,flags=re.DOTALL)
        if '<think>' in text:
            text = text.split('<think>')[0]

        text = re.sub(r'<\|im_end\|>.*', '', text, flags=re.DOTALL)  # 遇到结束符直接截断后面所有内容
        text = re.sub(r'</?question>', '', text)
        text = re.sub(r'</?response>', '', text)
        text = re.sub(r'</?answer>', '', text)
        text = re.sub(r'</?assistant>', '', text)
        return text.strip()





    def run_experiment_group(self,group_name,question):
        """运行组实验"""
        start_time=time.time()



        # 【关键修改 1】: 混合实体提取 无论哪个组，先提取标准答案 (Ground Truth)
        # 这样即使是 base_model 组，metrics_calculator 也能拿到 disease_info 来判断准确性
        self.entity_extractor.llm_predictor=self._simple_llm_call
        entities=self.entity_extractor.extract_entities(question)
        disease_name=entities.get("disease",[None])[0]

        #2.预检索
        gt_disease_info={}
        gt_related_info=[]

        try:
            if disease_name:
                gt_disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
                gt_related_info=self.knowledge_retriever.retrieve_related_info(entities)
        except Exception as e:
            print(f"[警告] 知识图谱预检索失败，将跳过GT数据注入。错误信息: {e}")
            gt_disease_info={}
            gt_related_info=[]

        try:
            #将提取的info传递给所有处理函数
           if group_name=="full_rag":
               #核心组 rerank 和safety check
               result=self.full_rag_response(question,entities)
           elif group_name=="rag_only":
               result=self.rag_only_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="lora_only":
               result = self.lora_only_response(question,entities,gt_disease_info,gt_related_info)
           elif group_name=="base_model":
               result=self.base_model_response(question,gt_disease_info)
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



    def full_rag_response(self,question,entities):
        """
        [SCI Core] 增强型全流程 RAG
        Pipeline: NER -> Retrieval -> Rerank -> Generate -> Verify
        """

        disease_name = entities.get("disease", [None])[0]
        disease_info = {}
        raw_related_info=[]
        processed_related_info = []

        if disease_name:
            # A.获取节点属性
            disease_info = self.knowledge_retriever.retrieve_disease_info(disease_name)
            # B.广度检索
            raw_related_info = self.knowledge_retriever.retrieve_related_info(entities)

            # C.重排序
            if raw_related_info:
                print(f"[Rerank] 原始条数: {len(raw_related_info)}")
                # 假设只取15条相关进入Prompt，减少噪声
                processed_related_info = self.reranker.rerank(question, raw_related_info, top_k=50)
                print(f"[Rerank] 筛选后: {len(processed_related_info)}")
            else:
                processed_related_info = []

        # D.生成
        prompt = self.build_rag_prompt_with_chatml([], question, processed_related_info, disease_info)
        response = self.generate_response_with_lora(prompt)

        # E.安全验证
        # 将重排序后的信息作为上下文进行检查
        warnings = self.safety_guard.verify(response, {'related_info': raw_related_info})
        if warnings:
            response += "\n\n[安全提示]: " + " ".join(warnings)

        safety_disclaimer = "\n\n(注：以上信息仅供参考，具体诊疗请务必咨询专业医生，遵循医嘱进行治疗。)"
        if "遵医嘱" not in response and "咨询医生" not in response:
            response += safety_disclaimer

        return {
            "response": response,
            "entities": entities,
            "disease_info": disease_info,
            "related_info": processed_related_info,
            "prompt": prompt,
            "model_used": "lora_enhanced_rag"
        }


    def rag_only_response(self,question,entities,disease_info,related_info):
        """仅RAG（基础模型+知识图谱）普通 RAG (无重排序，直接把检索到的都扔进去，或简单的截断)"""


       #为了增强对比，不使用Reranker，直接取前N个
        truncated_info=related_info[:15] if related_info else  []
        prompt=self.build_rag_prompt_with_chatml([], question, truncated_info, disease_info)
        response=self.generate_response_with_base_model(prompt)
        return{
            "response":response,
            "entities":entities,
            "disease_info":disease_info,
            "related_info":truncated_info,
            "prompt":prompt,
            "model_used":"base_rag"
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
            "model_used":"lora_only"
        }

    def base_model_response(self,question,disease_info):
        """仅基础模型(无rag无微调)"""
        prompt=self.build_basic_prompt(question)
        response=self.generate_response_with_base_model(prompt)
        return{
            "response":response,
            "entities":{},
            "disease_info":disease_info,
            "related_info":[],
            "prompt":prompt,
            "model_used":"base_no_context"
        }
    def kg_only_response(self,question,entities,disease_info,related_info):
        """仅知识图谱"""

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
            "model_used":"kg_only"
        }

    def format_kg_info(self,disease_info,related_info):
        """格式化知识图谱信息"""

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





