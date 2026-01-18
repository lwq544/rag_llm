# -*- coding: utf-8 -*-
import json
import time
import pandas as pd
from typing import List, Dict, Tuple
import numpy as np
import re
import jieba

# 引入 Unsloth 和 PyTorch
from unsloth import FastLanguageModel
import torch
from peft import PeftModel  # 用于显式类型检查（可选）

# 引入你的自定义模块
from jieba_entity_extractor import EntityExtractor
from jieba_knowledge_retriever import knowledgeRetriever
from config import ENTITY_FILES, NEO4J_CONFIG
from rag_enhancer import SemanticReranker, SafetyGuard


class MedicalRagEvaluator:
    def __init__(self):
        # 初始化实体抽取和知识检索
        self.entity_extractor = EntityExtractor(ENTITY_FILES)
        self.knowledge_retriever = knowledgeRetriever(
            NEO4J_CONFIG["uri"],
            NEO4J_CONFIG["user"],
            NEO4J_CONFIG["password"]
        )

        # 初始化增强模块
        print("正在初始化 RAG 增强模块 (Reranker & SafetyGuard)...", flush=True)
        self.reranker = SemanticReranker()
        self.safety_guard = SafetyGuard()

        # 模型占位符
        self.model = None
        self.tokenizer = None

        # 加载模型
        self.load_models()

    def load_models(self):
        """
        【优化版加载逻辑】
        只加载一个 LoRA 模型。
        当需要 Base Model 时，通过 disable_adapter() 动态禁用 LoRA 权重。
        """
        if self.model is None:
            print("正在加载模型 (LoRA 模式，将用于动态切换)...", flush=True)
            try:
                # 1. 尝试加载微调后的 LoRA 适配器
                # Unsloth 会自动加载底座模型并挂载 Adapter
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name="./fine_tuned_lora",  # 你的 LoRA 保存路径
                    max_seq_length=4096,
                    dtype=torch.float16,
                    load_in_4bit=True,
                    device_map="auto",
                )
                print("LoRA 模型加载成功！")

            except Exception as e:
                print(f"警告：加载 LoRA 模型失败: {e}")
                print("尝试降级加载原始基础模型 (unsloth/DeepSeek-R1-Distill-Qwen-14B)...")
                try:
                    self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                        model_name="unsloth/DeepSeek-R1-Distill-Qwen-14B",
                        max_seq_length=4096,
                        dtype=torch.float16,
                        load_in_4bit=True,
                    )
                    print("基础模型加载成功（无 LoRA）")
                except Exception as e2:
                    raise RuntimeError(f"致命错误：模型完全加载失败。{e2}")

            # 2. 开启推理模式 (加速)
            FastLanguageModel.for_inference(self.model)

            # 3. 强制修复 Chat Template (保留你原代码的细节)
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
            self.tokenizer.chat_template = chatml_template

            # 4. 修复 Pad Token (防止无限生成)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            print("模型与分词器初始化完成。")

    def _simple_llm_call(self, prompt):
        """ 包装 LLM 生成函数，供 EntityExtractor 使用 (Few-shot NER) """
        # 这里直接用 Base Model 模式比较合适，或者 LoRA 也可以
        # 为了简单，直接调用 base_model 生成逻辑
        return self.generate_response_with_base_model(prompt)

    def build_rag_prompt_with_chatml(self, messages, user_input, related_info, disease_info):
        """构建 RAG 提示词 (ChatML 格式)"""
        context_parts = []
        target_disease = disease_info.get('name', '该疾病') if disease_info else '该疾病'

        # 1. 处理基础档案
        if disease_info:
            name = disease_info.get('name', '未知疾病')
            desc = disease_info.get('desc', '暂无描述')
            prevent = disease_info.get('prevent', '暂无预防措施')
            cause = disease_info.get('cause', '暂无病因信息')
            cure_way = disease_info.get('cure_way', '暂无治疗方案')
            cured_prob = disease_info.get('cured_prob', '暂无治愈概率信息')
            easy_get = disease_info.get('easy_get', '暂无易感人群信息')
            cure_lasttime = disease_info.get('cure_lasttime', '暂无治疗周期信息')

            basic_info_str = (
                f"【疾病基础档案】\n"
                f"名称：{name}\n"
                f"描述：{desc}\n"
                f"预防：{prevent}\n"
                f"成因：{cause}\n"
                f"治疗方案：{cure_way}\n"
                f"治愈概率：{cured_prob}\n"
                f"易感人群：{easy_get}\n"
                f"治疗周期：{cure_lasttime}\n"
            )
            context_parts.append(basic_info_str)

        # 2. 处理关联信息
        if related_info:
            rel_mapping = {
                'recommand_drug': '推荐药物', 'has_symptom': '症状表现',
                'do_eat': '宜吃食物', 'no_eat': '忌吃食物',
                'recommand_eat': '推荐食谱', 'need_check': '所需检查',
                'belongs_to': '所属科室', 'common_drug': '常用药物',
                'accompany_with': '并发症'
            }
            grouped_data = {}
            for row in related_info:
                rel_type = row.get('rel')
                target = row.get('target')
                human_rel = rel_mapping.get(rel_type, rel_type)
                if human_rel not in grouped_data:
                    grouped_data[human_rel] = set()
                grouped_data[human_rel].add(target)

            MAX_ITEMS_PER_CATEGORY = 10  # 适当放宽限制
            formatted_lines = []
            for rel_name, items in grouped_data.items():
                item_list = list(items)[:MAX_ITEMS_PER_CATEGORY]
                item_str = "、".join(item_list)
                formatted_lines.append(f"- {rel_name}：{item_str}")

            if formatted_lines:
                related_str = "\n".join(formatted_lines)
                context_parts.append(f"临床关联信息：{related_str}")

        background_knowledge = "\n".join(context_parts)

        # System Prompt (已根据建议优化：去除字数限制，强调详细)
        system_prompt = f"""你是一名严谨的医疗智能助手。你的任务是根据下方的【背景知识】回答用户问题。

    ### 严格约束(必须遵守)：
    1. **针对性回答**：用户问什么就答什么。问“饮食”就只答饮食，问“传染”就只答传染。
    2. **专业详细**：请充分利用背景知识，尽可能详细地解释病因、症状和治疗方案，不要遗漏关键细节。
    3. **禁止套话**：严禁使用“病情分析”、“指导意见”等网络问答模版。
    4. **拒绝误导**：如果背景知识中没有相关信息，请直接说明“资料库中暂无相关数据”。
    5. **必须点题**：回答的第一句话必须包含疾病名称“{target_disease}”。

    ---
    背景知识：{background_knowledge}
    ---  
     """

        chat_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        final_prompt = self.tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return final_prompt

    def build_basic_prompt(self, user_input):
        """构建基础提示词"""
        system_prompt = "你是一位专业的医疗助手。请用通俗易懂的语言回答患者的医疗问题。"
        chat_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        final_prompt = self.tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return final_prompt

    def generate_response_with_base_model(self, prompt):
        """
        【动态切换核心】使用 Base Model 生成。
        通过 disable_adapter() 临时禁用 LoRA，模拟基础模型。
        """
        if self.model is None: self.load_models()

        # 使用上下文管理器临时禁用 LoRA
        # 在这个 with 块内，模型表现为原始的 Base Model
        with self.model.disable_adapter():
            return self._generate(self.model, self.tokenizer, prompt, temp=0.7)

    def generate_response_with_lora(self, prompt):
        """使用微调模型生成响应 (默认状态，LoRA 开启)"""
        if self.model is None: self.load_models()
        # 不需要做任何操作，Unsloth 加载的模型默认是开启 Adapter 的
        return self._generate(self.model, self.tokenizer, prompt, temp=0.9, rep_penalty=1.2)

    def _generate(self, model, tokenizer, prompt, temp=0.7, rep_penalty=1.1):
        """生成响应 (安全增强版：修复 NoneType 报错)"""
        try:
            inputs = tokenizer(
                [prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096
            )
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # === 构建安全的停止符列表 ===
            terminators = []
            if tokenizer.eos_token_id is not None:
                terminators.append(tokenizer.eos_token_id)

            potential_stop_tokens = ["<|im_end|>", "</s>", "<|endoftext|>"]
            for token_str in potential_stop_tokens:
                token_id = tokenizer.convert_tokens_to_ids(token_str)
                if isinstance(token_id, int) and token_id is not None:
                    terminators.append(token_id)

            terminators = list(set(terminators))
            if not terminators: terminators = None

            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,  # 适当减小，防止生成过长
                temperature=temp,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=rep_penalty,
                eos_token_id=terminators,
                pad_token_id=tokenizer.pad_token_id
            )

            generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            return self._clean_response(response)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"生成失败:{str(e)}")
            return f"生成失败:{str(e)}"

    def _clean_response(self, text):
        """清洗模型输出 (去 <think> 和标签)"""
        # 1. 移除 DeepSeek 的思维链
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        if '<think>' in text: text = text.split('<think>')[0]

        # 2. 去除其他标签
        text = re.sub(r'<\|im_end\|>.*', '', text, flags=re.DOTALL)
        text = re.sub(r'</?question>', '', text)
        text = re.sub(r'</?response>', '', text)
        text = re.sub(r'</?answer>', '', text)
        text = re.sub(r'</?assistant>', '', text)
        return text.strip()

    def run_experiment_group(self, group_name, question):
        """运行组实验"""
        start_time = time.time()

        # 1. 实体提取 (Few-shot)
        self.entity_extractor.llm_predictor = self._simple_llm_call
        entities = self.entity_extractor.extract_entities(question)
        disease_name = entities.get("disease", [None])[0]

        # 2. 预检索 (Ground Truth 用)
        gt_disease_info = {}
        gt_related_info = []
        try:
            if disease_name:
                gt_disease_info = self.knowledge_retriever.retrieve_disease_info(disease_name)
                gt_related_info = self.knowledge_retriever.retrieve_related_info(entities)
        except Exception as e:
            print(f"[警告] 知识图谱预检索失败: {e}")

        try:
            if group_name == "full_rag":
                result = self.full_rag_response(question, entities)
            elif group_name == "rag_only":
                result = self.rag_only_response(question, entities, gt_disease_info, gt_related_info)
            elif group_name == "lora_only":
                result = self.lora_only_response(question, entities, gt_disease_info, gt_related_info)
            elif group_name == "base_model":
                result = self.base_model_response(question, gt_disease_info)
            elif group_name == "kg_only":
                result = self.kg_only_response(question, entities, gt_disease_info, gt_related_info)
            else:
                raise ValueError(f"无效的组名称：{group_name}")

            result["response_time"] = time.time() - start_time
            return result

        except Exception as e:
            print(f"实验组{group_name}运行失败：{str(e)}")
            return {
                "response": f"实验组失败：{str(e)}",
                "response_time": time.time() - start_time,
                "entities": entities,
                "disease_info": gt_disease_info,
                "related_info": [],
                "prompt": "",
                "model_used": "error",
            }

    def full_rag_response(self, question, entities):
        """增强型全流程 RAG"""
        disease_name = entities.get("disease", [None])[0]
        disease_info = {}
        raw_related_info = []
        processed_related_info = []

        if disease_name:
            disease_info = self.knowledge_retriever.retrieve_disease_info(disease_name)
            raw_related_info = self.knowledge_retriever.retrieve_related_info(entities)

            if raw_related_info:
                # 【优化】Top-K 增加到 12，防止丢失信息
                processed_related_info = self.reranker.rerank(question, raw_related_info, top_k=12)
            else:
                processed_related_info = []

        prompt = self.build_rag_prompt_with_chatml([], question, processed_related_info, disease_info)
        response = self.generate_response_with_lora(prompt)  # 使用 LoRA

        warnings = self.safety_guard.verify(response, {'related_info': raw_related_info})
        if warnings:
            response += "\n\n[安全提示]: " + " ".join(warnings)

        if "遵医嘱" not in response and "咨询医生" not in response:
            response += "\n\n(注：以上信息仅供参考，具体诊疗请务必咨询专业医生。)"

        return {
            "response": response,
            "entities": entities,
            "disease_info": disease_info,
            "related_info": processed_related_info,  # 注意保持键名一致
            "prompt": prompt,
            "model_used": "lora_enhanced_rag"
        }

    def rag_only_response(self, question, entities, disease_info, related_info):
        """仅 RAG (使用 Base Model + 检索信息)"""
        # 注意：这里我们用 Base Model 模拟未微调的 RAG 效果
        # 如果你想用微调模型做简单 RAG，也可以改用 generate_response_with_lora
        truncated_info = related_info[:15] if related_info else []
        prompt = self.build_rag_prompt_with_chatml([], question, truncated_info, disease_info)

        # 这是一个策略选择：rag_only 组是用 Base Model 还是 LoRA？
        # 通常对比的是 "Base+RAG" vs "LoRA+RAG(Ours)"
        # 所以这里用 Base Model 是合理的
        response = self.generate_response_with_base_model(prompt)

        return {
            "response": response,
            "entities": entities,
            "disease_info": disease_info,
            "related_info": truncated_info,
            "prompt": prompt,
            "model_used": "base_rag"
        }

    def lora_only_response(self, question, entities, disease_info, related_info):
        """仅微调模型"""
        prompt = self.build_basic_prompt(question)
        response = self.generate_response_with_lora(prompt)
        return {
            "response": response,
            "entities": entities,
            "disease_info": disease_info,
            "related_info": related_info,  # 这里的 related_info 不会进入 prompt
            "prompt": prompt,
            "model_used": "lora_only"
        }

    def base_model_response(self, question, disease_info):
        """仅基础模型"""
        prompt = self.build_basic_prompt(question)
        response = self.generate_response_with_base_model(prompt)
        return {
            "response": response,
            "entities": {},
            "disease_info": disease_info,
            "related_info": [],
            "prompt": prompt,
            "model_used": "base_no_context"
        }

    def kg_only_response(self, question, entities, disease_info, related_info):
        """仅知识图谱 (直接展示)"""
        if disease_info or related_info:
            response = self.format_kg_info(disease_info, related_info)
        else:
            response = "未找到知识图谱信息"

        return {
            "response": response,
            "entities": entities,
            "disease_info": disease_info,
            "related_info": related_info,
            "prompt": "仅知识图谱检索",
            "model_used": "kg_only"
        }

    def format_kg_info(self, disease_info, related_info):
        """格式化知识图谱信息"""
        parts = []
        if disease_info.get('name'):
            parts.append(f"【疾病名称】：{disease_info['name']}")
        if disease_info.get('desc'):
            desc = str(disease_info['desc'])
            if len(desc) > 200: desc = desc[:200] + "..."
            parts.append(f"【描述】：{desc}")
        if disease_info.get('symptoms'):
            parts.append(f"【症状】：{disease_info['symptoms']}")

        MAX_DISPLAY_RELS = 20
        if related_info:
            parts.append(f"【知识图谱关联信息 (Top {MAX_DISPLAY_RELS})】：")
            unique_rels = []
            seen = set()
            for rel in related_info:
                rel_str = f"{rel['source']}-{rel['rel']}->{rel['target']}"
                if rel_str not in seen:
                    unique_rels.append(rel_str)
                    seen.add(rel_str)
            for i, rel_str in enumerate(unique_rels[:MAX_DISPLAY_RELS]):
                parts.append(f"{i + 1}. {rel_str}")
            if len(unique_rels) > MAX_DISPLAY_RELS:
                parts.append(f"... (共 {len(unique_rels)} 条，已省略剩余部分)")

        return "\n".join(parts) if parts else "未找到知识图谱信息"