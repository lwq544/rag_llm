# -*- coding: gbk -*-
from jieba_entity_extractor import EntityExtractor
from jieba_knowledge_retriever import knowledgeRetriever
import ollama
import time
from config import ENTITY_FILES, NEO4J_CONFIG, MODEL_CONFIG
from unsloth import FastLanguageModel
import torch

#全局变量
_model=None
_tokenizer=None



# -------------------------------------------------------------------
# [NEW] 将 build_rag_prompt 替换为使用 ChatML 模板的新函数
# -------------------------------------------------------------------
def build_rag_prompt_with_chatml(tokenizer, messages, user_input, related_info, disease_info):
    """
    使用 tokenizer.apply_chat_template 构建符合 Qwen/ChatML 格式的 RAG 提示词。

    :param tokenizer: 加载好的分词器
    :param messages: 历史消息 (格式: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."]])
    :param user_input: 当前用户的输入
    :param related_info: 知识图谱检索到的关联信息
    :param disease_info: 知识图谱检索到的疾病详情
    :return: 格式化后可以直接送入模型的字符串
    """
    # 1. 构建 RAG 上下文，将其放入 system prompt 中
    context_parts = []
    if disease_info:
        desc = disease_info.get('desc', '')
        prevent = disease_info.get('prevent', '')
        treatment = disease_info.get('treatment', '')
        cause = disease_info.get('cause', '')
        get_prob = disease_info.get('get_prob', '')
        cure_way = disease_info.get('cure_way', '')
        cure_prob = disease_info.get('cure_prob', '')
        easy_get = disease_info.get('easy_get', '')
        cure_lasttime = disease_info.get('cure_lasttime', '')
        context_parts.append(
            f"关于'{disease_info.get('name', '未知')}'的背景知识：{desc} 它的病因可能是{cause},预防措施为{prevent},治疗方案为{treatment},"
            f"得病率为{get_prob},治疗方式为{cure_way},治愈率为{cure_prob},易感人群为{easy_get},治疗周期为{cure_lasttime}."
        )

    if related_info:
        related_info_context = " ".join(
            set([f"{row['source']}的{row['rel']}是{row['target']}" for row in related_info])
        )
        context_parts.append(f"相关补充信息：{related_info_context}")

    background_knowledge = "\n".join(context_parts)

    system_prompt = f"""你是一位专业的医疗助手。请根据下面提供的“背景知识”，以通俗易懂的语言向患者详细介绍相关疾病的症状、预防措施、治疗方法等信息。
    要求：
1. 回答必须详细全面，至少包含200字以上内容
2. 包含疾病的主要症状表现
3. 提供具体的预防建议
4. 解释治疗方案和注意事项
5. 使用清晰的段落结构组织回答
---
背景知识:
{background_knowledge}
---
"""

    # 2. 构建符合 apply_chat_template 格式的对话列表
    chat_history = [{"role": "system", "content": system_prompt}]
    chat_history.extend(messages)
    chat_history.append({"role": "user", "content": user_input})

    # 3. 使用 tokenizer 生成最终的提示词字符串
    final_prompt = tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=True  # 自动添加 <|im_start|>assistant\n
    )

    return final_prompt


# -------------------------------------------------------------------
# [MODIFIED] 修改 generate_response_with_lora 函数
# -------------------------------------------------------------------
def generate_response_with_lora(prompt, model, tokenizer):
    """
    调用微调后模型生成回答。
    - 接收已加载的 model 和 tokenizer 作为参数，避免重复加载。
    - 只解码新生成的内容，避免返回提示词。

    :param prompt: 完整的提示词 (已包含 ChatML 模板)
    :param model: 预加载的 Unsloth 模型
    :param tokenizer: 预加载的 Tokenizer
    :return: 模型生成的回答字符串
    """
    inputs = tokenizer(
        [prompt],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to("cuda")

    # [CRITICAL] 记录输入内容的 token 长度，用于后续剥离
    input_ids_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.8,  # 降低温度使回答更稳定、简洁
        do_sample=True,
        top_p=0.95,
        repetition_penalty=1.1,
    )

    # [CRITICAL] 只解码新生成的部分，刨除输入的 token
    generated_tokens = outputs[0][input_ids_len:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


if __name__ == "__main__":
    # -------------------------------------------------------------------
    # [BEST PRACTICE] 在程序开始时加载一次模型和分词器
    # -------------------------------------------------------------------
    print("正在加载模型和分词器，请稍候...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="./fine-tuned-model",
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.for_inference(model)
    print("模型加载完成。")
    # -------------------------------------------------------------------

    # 初始化 RAG 组件
    entity_extractor = EntityExtractor(ENTITY_FILES)
    knowledge_retriever = knowledgeRetriever(
        NEO4J_CONFIG["uri"],
        NEO4J_CONFIG["user"],
        NEO4J_CONFIG["password"]
    )

    start_time = time.time()
    messages = []  # 多轮对话历史
    user_input = "百日咳有哪些症状？"

    # 1. 提取实体
    entities = entity_extractor.extract_entities(user_input)
    print("抽取的实体：", entities)

    # 2. 检索知识
    disease_name = entities.get("disease", [None])[0]
    disease_info = knowledge_retriever.retrieve_disease_info(disease_name) if disease_name else {}
    print("疾病详细信息：", disease_info)

    related_info = knowledge_retriever.retrieve_related_info(entities)
    print("相关关联关系:", related_info)

    # 3. [MODIFIED] 构建符合 ChatML 格式的提示词
    final_prompt = build_rag_prompt_with_chatml(tokenizer, messages, user_input, related_info, disease_info)
    print("\n最终提示词 (ChatML 格式)：\n", final_prompt)

    # 4. [MODIFIED] 调用优化后的生成函数
    star_gene_time = time.time()
    response = generate_response_with_lora(final_prompt, model, tokenizer)

    print("\n==================== 生成结果 ====================")
    print(response)
    print("==================================================")

    print(f"\n生成耗时：{time.time() - star_gene_time:.2f} 秒")
    print(f"总耗时：{time.time() - start_time:.2f} 秒")