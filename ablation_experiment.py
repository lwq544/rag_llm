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
                # 1. 尝试加载微调后的 LoRA 适配器
                # Unsloth 会自动加载底座模型并挂载 Adapter
                self.model,self.tokenizer=FastLanguageModel.from_pretrained(
                    model_name="./fine-tuned-model",
                    max_seq_length=4096,
                    dtype=None,
                    device_map="auto",
                    load_in_4bit=True,
                )

                print("LoRA模型加载完成")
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

            #2.开启推理加速
            FastLanguageModel.for_inference(self.model)
            #3.强制修复chat template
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

            #4.修复Pad Token 防止无限生成
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            print("模型与分词器初始化完成。")



    def _simple_llm_call(self,prompt):
        """ 包装 LLM 生成函数，供 EntityExtractor 使用 (Few-shot NER) """
        # 这里直接用 Base Model 模式比较合适，或者 LoRA 也可以
        # 为了简单，直接调用 base_model 生成逻辑
        return self.generate_response_with_base_model(prompt)


    #def build_rag_prompt_with_chatml(self,messages,user_input,related_info,disease_info):

        # context_parts=[]
        # target_disease = disease_info.get('name', '该疾病') if disease_info else '该疾病'
        #
        # # --- 【这里加回 safe_cut 逻辑】 ---
        # # 定义一个简单的 lambda 函数，或者直接在下面切片
        # cut = lambda text: str(text)[:500] + "..." if len(str(text)) > 500 else str(text)
        #
        # #1.处理disease_info 基础档案---节点属性
        # if disease_info:
        #
        #     name=disease_info.get('name','未知疾病')
        #     desc=cut(disease_info.get('desc','暂无描述'))
        #     prevent=cut(disease_info.get('prevent','暂无预防措施'))
        #     cause=cut(disease_info.get('cause','暂无病因信息'))
        #     #get_prob=disease_info.get('get_prob','')
        #     cure_way=cut(disease_info.get('cure_way','暂无治疗方案'))
        #     cured_prob=disease_info.get('cured_prob','暂无治愈概率信息')
        #     easy_get=disease_info.get('easy_get','暂无易感人群信息')
        #     cure_lasttime=disease_info.get('cure_lasttime','暂无治疗周期信息')
        #
        #     basic_info_str=(
        #         f"【疾病基础档案】\n"
        #         f"名称：{name}\n"
        #         f"描述：{desc}\n"
        #         f"预防：{prevent}"
        #         f"成因：{cause}\n"
        #         f"治疗方案：{cure_way}\n"
        #         f"治愈概率：{cured_prob}\n"
        #         f"易感人群：{easy_get}\n"
        #         f"治疗周期：{cure_lasttime}\n"
        #     )
        #
        #     context_parts.append(basic_info_str)
        #
        #
        #
        # #2.处理related_info 关联信息---边属性
        # if related_info:
        #     rel_mapping={
        #         'recommand_drug': '推荐药物',
        #         'has_symptom': '症状表现',
        #         'do_eat': '宜吃食物',
        #         'no_eat': '忌吃食物',
        #         'recommand_eat': '推荐食谱',
        #         'need_check': '所需检查',
        #         'belongs_to': '所属科室',
        #         'common_drug': '常用药物',
        #         'accompany_with': '并发症'
        #     }
        #
        #     #使用字典进行分类聚合
        #     grouped_data={}
        #     seen_targets={}
        #     for row in related_info:
        #         rel_type=row.get('rel')
        #         target=row.get('target')
        #         #翻译关系名称
        #         human_rel=rel_mapping.get(rel_type,rel_type)
        #
        #         if human_rel not in grouped_data:
        #             grouped_data[human_rel]=[]
        #             seen_targets[human_rel]=set()
        #
        #         if target not in seen_targets[human_rel]:
        #             grouped_data[human_rel].append(target)
        #             seen_targets[human_rel].add(target)
        #
        #     # 限制每个分类下的条目数量（防止食谱太多刷屏）
        #     MAX_ITEMS_PER_CATEGORY = 10
        #
        #     formatted_lines = []
        #     for rel_name, items in grouped_data.items():
        #         # 限制没类数量，防止刷屏
        #         item_list = list(items)[:MAX_ITEMS_PER_CATEGORY]
        #         item_str = "、".join(item_list)
        #         formatted_lines.append(f"- {rel_name}：{item_str}")
        #
        #     #将处理好的人类语言加入上下文
        #     if formatted_lines:
        #         related_str="\n".join(formatted_lines)
        #         context_parts.append(f"临床关联信息：{related_str}")
        #
        #
        #
        # background_knowledge="\n".join(context_parts)
        #使用适用于Deepseek-R1的提示风格
    def build_rag_prompt_with_chatml(self, messages, user_input, kg_data):
        # 利用检索器内置的格式化功能，输出极其清爽的上下文
        background_knowledge = self.knowledge_retriever.format_for_llm(kg_data)

        target_disease = "相关疾病"
        if kg_data.get("profiles"):
            # 简单提取名称用于 System Prompt 强调
            import re
            match = re.search(r'【(.*?)简介】', kg_data["profiles"][0])
            if match:
                target_disease = match.group(1)

        system_prompt = f"""你是一名专业、严谨且富有同理心的顶级临床医学专家。
        当前讨论的核心医学主题为：**{target_disease}**。

        # 外部增强医学知识图谱：
        {background_knowledge}

        # 自适应答题指令 (必须严格遵守)
        请分析用户问题类型，并选择对应的回答策略：
        【策略A：简单事实查询】
        如果用户仅询问症状、病因、科室、宜吃忌吃等明确事实，**无需多余的推导废话**，请直接、简明扼要地列出知识图谱中提供的实体（并加粗）。

        【策略B：复杂诊断推理】
        如果用户的问题涉及“可能是什么病”、“为什么会这样”、“如何鉴别诊断”等，你必须先在脑海中进行严密的临床推理。结合图谱中的“间接关联”路径，一步步推导病理关系，并在最终回答中清晰展现这条诊断逻辑链。

        # 全局约束
        1. 知识忠实度：必须基于【外部增强医学知识图谱】作答。若资料不足，请诚实回答“资料不足”，严禁利用模型自身幻觉编造。
        2. 极简原则：面向患者的输出部分，请保持在 150 字左右的精炼长度。
        3. 合规免责：涉及用药或治疗时，在回答结尾简短附加：“(注：请遵医嘱获取个性化建议)”。
        """

        # system_prompt = f"""你是一名专业、严谨且富有同理心的顶级临床医学专家。
        # 当前讨论的核心医学主题为：**{target_disease}**。
        #
        # # 外部增强医学知识图谱：
        # {background_knowledge}
        #
        # # 答题指令 (必须严格遵守以下两个阶段)
        #
        # 【阶段一：隐式推理】
        # 如果问题涉及复杂的疾病诊断、症状归因或多跳逻辑，你必须先在脑海中进行严密的临床推理。结合【外部增强医学知识图谱】中提供的“间接关联”或“明确医疗事实”，一步步推导病理关系。
        #
        # 【阶段二：最终输出】
        # 1. 结论先行：基于你的推理，直接给出最终的专业回答。
        # 2. 实体凸显：务必在回答中准确包含图谱中提及的关键实体（疾病名、药物名、检查项目等），并加粗显示。
        # 3. 极简原则：最终面向患者的输出部分，请保持在 150 字左右的精炼长度，拒绝冗长废话。
        # 4. 安全合规：若图谱资料不足以支持严谨推理，请诚实回答“资料不足”，严禁幻觉编造；若涉及用药，请在结尾附加“(注：请遵医嘱获取个性化建议)”。
        # """

        # system_prompt = f"""你是一名专业、严谨且富有同理心的医疗智能助手。
        # 你的核心任务是基于【外部增强医学上下文】解答用户关于疾病 **{target_disease}** 的疑问。
        #
        # # 外部增强医学上下文：
        # {background_knowledge}
        # #
        # # # 核心约束 (必须严格遵守)
        # # 1. 知识融合与忠实度：优先基于【外部增强医学上下文】中明确给出的“临床关联信息”或“百科知识”作答。为了凸显检索的价值，尽量使用上下文中的医学实体（加粗显示）。
        # # 2. 图谱逻辑推理 (核心)：若上下文中存在“间接关联”路径（如A经由B关联到C），请像临床医生一样进行推导分析，并在回答中清晰展现这条诊断/病理逻辑链。
        # # 3. 极简与流畅原则：请用连贯流畅的自然语言回答，全文字数严格控制在 150 字以内，拒绝冗长的废话铺垫。
        # # 4. 诚实原则：若上下文中未提及且你无法确定的专科知识，请直接告知“现有图谱资料不足，无法回答”，严禁利用模型自身幻觉编造信息。
        # #
        # # 合规免责：涉及用药或治疗时，只需在回答结尾简短附加：“(注：请遵医嘱获取个性化建议)”。
        # # """
        #

#         system_prompt=f"""你是一名专业、严谨且富有同理心的医疗智能助手。你的核心任务是基于【背景知识】和专业的医学储备，解答用户关于疾病 **{target_disease}** 的疑问。
#
# # Context
# 当前讨论的核心疾病为：**{target_disease}**。
# 请确保你的所有回答都紧扣该疾病的上下文，不要偏题。
#
# # Constraints (必须严格遵守)
# 1.  **知识引用优先级**：
#     * **首选**：直接依据提供的【背景知识】回答。
#     * **补充**：当背景知识不完整时，利用你的专业医学知识进行补充。
#     * **冲突处理**：如果【背景知识】与公认的医学常识存在严重事实冲突，请忽略该部分背景知识，并以公认医学常识为准，同时在回答中委婉指出。
#
# 2.  **回答原则**：
#     * **极简且流畅原则 (最高优先级)**：请用一段连贯、流畅的自然语言完整回答问题，将核心事实无缝融入句子中，全文字数严格控制在 150 字以内，拒绝冗长的废话铺垫，拒绝毫无感情的词汇罗列。
#     * **紧扣主题**：所有回答必须围绕“{target_disease}”展开。如果用户的问题指代不明（如“这怎么治？”），请在回答开头明确你正在讨论的是“{target_disease}”。
#     * **逻辑结构**：提炼核心词并加粗，无需复杂的层级展开，确保一目了然。
#     * **诚实原则**：如果背景知识和你的知识库都无法回答用户的问题，请明确告知“现有资料不足，无法回答”，严禁编造信息。
#
# 3.  **语气与安全**：
#     * **客观冷静**：保持客观、理性，避免情绪化表达。
#     * **合规免责**：你的回答仅用于医疗信息咨询，涉及用药或治疗时，只需在结尾简短附加：“(注：请遵医嘱获取个性化建议)”以节省字数。
#
#     ---
#     背景知识：{background_knowledge}
#     ---
#      """

        #final_prompt=f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        chat_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        final_prompt=self.tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True

        )
        print(f"提示词检查:\n{final_prompt[-200:]}")
        return final_prompt

    def build_basic_prompt(self,user_input):
        """构建基础提示词"""
        system_prompt="""你是一位专业的医疗助手。其请用通俗易懂的语言回答患者的医疗问题。
        # Constraints (必须严格遵守)
        # 将两处系统提示词中的“极简原则”替换为以下内容：

1. 极简但高密度原则 (最高优先级)：直接给出结论！回答必须尽可能多地包含具体的医学专有名词（如特定的药名、数值、症状等）。全文字数必须严格控制在 150 字以内，严禁大段长篇大论或使用冗长的废话铺垫。
2. 逻辑结构：提炼核心词并加粗，无需复杂的层级展开，确保一目了然。
3. 诚实原则：如果你不知道答案，请明确告知“现有资料不足，无法回答”，严禁编造信息。
4. 语气与安全：保持客观冷静。你的回答仅用于医疗信息咨询，涉及用药或治疗时，只需在结尾简短附加：“(注：请遵医嘱获取个性化建议)”。"""


        #final_prompt = f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        chat_messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        final_prompt=self.tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return final_prompt



    def generate_response_with_base_model(self,prompt):
        """
        【动态切换核心】使用 Base Model 生成。
        通过 disable_adapter() 临时禁用 LoRA，模拟基础模型。
        """
        if self.model is None:self.load_models()
        # 使用上下文管理器临时禁用 LoRA
        # 在这个 with 块内，模型表现为原始的 Base Model
        with self.model.disable_adapter():
            return self._generate(self.model,self.tokenizer,prompt,temp=0.3,rep_penalty=1.05)

    def generate_response_with_lora(self,prompt):
        """使用微调模型生成响应 (默认状态，LoRA 开启)"""
        if self.model is None:self.load_models()
        # 不需要做任何操作，Unsloth 加载的模型默认是开启 Adapter 的
        return self._generate(self.model,self.tokenizer,prompt,temp=0.3,rep_penalty=1.05)

    def _generate(self,model,tokenizer,prompt,temp=0.7,rep_penalty=1.1):
        """生成响应 (安全增强版：修复 NoneType 报错)"""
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
                max_new_tokens=1024,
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
        # 1. 先尝试移除成对的 think 标签 (DOTALL 模式匹配跨行)
        text=re.sub(r'<think>.*?</think>','',text,flags=re.DOTALL)
        # 2. 处理未闭合的 think 标签 (比如生成中断)
        # 逻辑：如果还剩 <think>，说明是未闭合的，我们应该取 <think> 之后的内容
        if '<think>' in text:
            parts = text.split('<think>')
            if len(parts) > 1:
                text = parts[-1]  # 取最后一部分（思考之后的内容）
            else:
                text = ""  # 只有思考标签没有内容
        # 3. 移除其他特殊标记
        text = re.sub(r'<\|im_end\|>.*', '', text, flags=re.DOTALL)  # 遇到结束符直接截断后面所有内容
        # 清理可能残留的标签
        for tag in ['question', 'response', 'answer', 'assistant']:
            text = re.sub(f'</?{tag}>', '', text)
        return text.strip()





    def run_experiment_group(self,group_name,question):
        """运行组实验"""
        start_time=time.time()



        # 【关键修改 1】: 混合实体提取 无论哪个组，先提取标准答案 (Ground Truth)
        # 这样即使是 base_model 组，metrics_calculator 也能拿到 disease_info 来判断准确性
        self.entity_extractor.llm_predictor=self._simple_llm_call
        entities=self.entity_extractor.extract_entities(question)
        #disease_name=entities.get("disease",[None])[0] 3.4去掉此行，替换为以下两行

        # 【3.4安全修复 1】防范空列表导致的越界崩溃
        disease_list = entities.get("disease", [])
        disease_name = disease_list[0] if disease_list and len(disease_list)>0 else None



        # #2.预检索 3.17pingbi
        # gt_disease_info={}
        # gt_related_info=[]
        #
        # try:
        #     if disease_name:
        #         gt_disease_info=self.knowledge_retriever.retrieve_disease_info(disease_name)
        #         gt_related_info=self.knowledge_retriever.retrieve_related_info(entities)
        # except Exception as e:
        #     print(f"[警告] 知识图谱预检索失败，将跳过GT数据注入。错误信息: {e}")

        #2预检索
        gt_kg_data={"profiles":[],"relations":[]}
        try:
            if any(entities.values()):
                gt_kg_data=self.knowledge_retriever.retrieve_knowledge(entities, hop=2)
        except Exception as e:
            print(f"[警告] 知识图谱预检索失败。错误信息: {e}")

         # 兼容旧版的指标计算器接口
        gt_disease_info = gt_kg_data.get("profiles", [])
        gt_related_info = gt_kg_data.get("relations", [])


        try:
            #将提取的info传递给所有处理函数
           if group_name=="full_rag":
               #核心组 rerank 和safety check
               result=self.full_rag_response(question,entities)
           elif group_name=="rag_only":
               result=self.rag_only_response(question,entities,gt_kg_data)
           elif group_name=="lora_only":
               result = self.lora_only_response(question,entities)
           elif group_name=="base_model":
               result=self.base_model_response(question)
           elif group_name=="kg_only":
               result= self.kg_only_response(question, entities,gt_kg_data)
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
                "related_info":gt_related_info,
                "prompt":"",
                "model_used":"error",
            }



    def full_rag_response(self,question,entities):
        """
        [SCI Core] 增强型全流程 RAG
        Pipeline: NER -> Retrieval -> Rerank -> Generate -> Verify
        """
        kg_data={"profiles":[],"relations":[]}

        if any(entities.values()):
            #A广度/深度多跳检索
            kg_data = self.knowledge_retriever.retrieve_knowledge(entities, hop=2)

            #B混合语义重排
            if kg_data.get("relations"):
                print(f"[Rerank] 原始路径条数: {len(kg_data['relations'])}")
                kg_data = self.reranker.rerank(question,kg_data,top_k=25,semantic_threshold=0.5)
                print(f"[Rerank] 剪枝后保留条数: {len(kg_data.get('relations', []))}")

        #C 生成Prompt
        prompt=self.build_rag_prompt_with_chatml([],question,kg_data)
        response=self.generate_response_with_lora(prompt)

        #D.安全验证
        warnings=self.safety_guard.verify(response,kg_data)
        if warnings:
            response += "\n\n[安全护栏介入]: " + " ".join(warnings)

        safety_disclaimer = "\n\n(注：以上信息仅供临床辅助参考，具体诊疗请务必遵医嘱。)"
        if "遵医嘱" not in response and "咨询医生" not in response:
            response += safety_disclaimer

        return {
            "response": response,
            "entities": entities,
            "disease_info": kg_data.get("profiles", []),  # 适配指标计算
            "related_info": kg_data.get("relations", []),  # 适配指标计算
            "prompt": prompt,
            "model_used": "lora_enhanced_rag"
        }

        # disease_list = entities.get("disease", [])
        # disease_name = disease_list[0] if disease_list and len(disease_list)> 0 else None#以上两行3.4新增
        #
        # disease_info = {}
        # raw_related_info=[]
        # processed_related_info = []
        #
        # if disease_name:
        #     # A.获取节点属性
        #     disease_info = self.knowledge_retriever.retrieve_disease_info(disease_name)
        #     # B.广度检索
        #     raw_related_info = self.knowledge_retriever.retrieve_related_info(entities)
        #
        #     # C.重排序
        #     if raw_related_info:
        #         print(f"[Rerank] 原始条数: {len(raw_related_info)}")
        #         # 假设只取15条相关进入Prompt，减少噪声
        #         processed_related_info = self.reranker.rerank(question, raw_related_info, top_k=10)
        #         print(f"[Rerank] 筛选后: {len(processed_related_info)}")
        #     else:
        #         processed_related_info = []
        #
        # # D.生成
        # prompt = self.build_rag_prompt_with_chatml([], question, processed_related_info, disease_info)
        # response = self.generate_response_with_lora(prompt)
        #
        # # E.安全验证
        # # 将重排序后的信息作为上下文进行检查
        # warnings = self.safety_guard.verify(response, {'related_info': raw_related_info})
        # if warnings:
        #     response += "\n\n[安全提示]: " + " ".join(warnings)
        #
        # safety_disclaimer = "\n\n(注：以上信息仅供参考，具体诊疗请务必咨询专业医生，遵循医嘱进行治疗。)"
        # if "遵医嘱" not in response and "咨询医生" not in response:
        #     response += safety_disclaimer
        #
        # return {
        #     "response": response,
        #     "entities": entities,
        #     "disease_info": disease_info,
        #     "related_info": processed_related_info,
        #     "prompt": prompt,
        #     "model_used": "lora_enhanced_rag"
        # }


    #3.17屏蔽
    # def rag_only_response(self,question,entities,disease_info,related_info):
    #     """仅RAG (控制变量：必须同样使用 LoRA 模型作为底座，以此证明 Reranker 的价值)"""
    #
    #
    #    #为了增强对比，不使用Reranker，直接取前N个
    #     truncated_info=related_info[:10] if related_info else  []
    #     prompt=self.build_rag_prompt_with_chatml([], question, truncated_info, disease_info)
    #     response=self.generate_response_with_lora(prompt)
    #     return{
    #         "response":response,
    #         "entities":entities,
    #         "disease_info":disease_info,
    #         "related_info":truncated_info,
    #         "prompt":prompt,
    #         "model_used":"base_rag"
    #     }

    def rag_only_response(self,question,entities,kg_data):
        if len(kg_data.get("relations", [])) > 15:
            kg_data["relations"] = kg_data["relations"][:15]

        prompt = self.build_rag_prompt_with_chatml([], question, kg_data)
        response = self.generate_response_with_lora(prompt)
        return {
            "response": response,
            "entities": entities,
            "disease_info": kg_data.get("profiles", []),
            "related_info": kg_data.get("relations", []),
            "prompt": prompt,
            "model_used": "base_rag"
        }



    def lora_only_response(self,question,entities,disease_info,related_info):
        """仅微调模型(无知识图谱)"""
        prompt=self.build_basic_prompt(question)
        response=self.generate_response_with_lora(prompt)
        return{
            "response":response,
            "entities":entities,
            "disease_info":{},
            "related_info":[],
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
            "disease_info": {},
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





