# -*- coding: gbk -*-
from jieba_entity_extractor import EntityExtractor
from jieba_knowledge_retriever import knowledgeRetriever
import ollama
import time
from config import ENTITY_FILES, NEO4J_CONFIG, MODEL_CONFIG
from unsloth import FastLanguageModel
import torch

entity_extractor = EntityExtractor(ENTITY_FILES)
knowledge_retriever = knowledgeRetriever(
    NEO4J_CONFIG["uri"],
    NEO4J_CONFIG["user"],
    NEO4J_CONFIG["password"]
)


def build_rag_prompt(messages, user_input, related_info, disease_info):  # 3.17添加message
    '''
    构建 RAG 提示词
    :param messages: 历史消息
    :param user_input: 用户输入文本
    :param kg_info: 知识图谱数据
    :param disease_info: 疾病详细信息
    :return: 格式化后的提示词
    '''
    # 疾病属性信息 3.12
    disease_info_context = f"""
    疾病名称：{disease_info.get('name', '未知')}
    疾病描述：{disease_info.get('desc', '未知')}
    预防措施：{disease_info.get('prevent', '未知')}
    治疗方案：{disease_info.get('treatment', '未知')}
    病因：{disease_info.get('cause', '未知')}
    得病率：{disease_info.get('get_prob', '未知')}
    治疗方式：{disease_info.get('cure_way', '未知')}
    治愈率：{disease_info.get('cure_prob', '未知')}
    易感人群：{disease_info.get('easy_get', '未知')}
    治疗周期：{disease_info.get('cure_lasttime', '未知')}

    """

    related_info_context = "\n".join(
        set([f"{row['source']}的{row['rel']}是{row['target']}"
             for row in related_info])
    )

    # 3.17构建对话历史
    conversation_history = "\n".join(
        [f"{msg['role']}:{msg['content']}" for msg in messages]
    )

    # template = """
    # 对话历史：
    # {conversation_history}
    #
    # 知识库检索结果：
    # {disease_info_context}
    #
    # 相关关联信息：
    # {related_info_context}
    #
    # 问题：{question}
    # 请用根据以上医学知识，用专业且易懂的中文回答,不要包含任何模板字段,并标注关键医学名词
    # """
    template = """
     疾病信息： 
    {disease_info_context}
    
    相关关联信息：
    {related_info_context}
    
    对话历史：
    {conversation_history}
    

    请用根据以上医学知识，用通俗易懂的语言回答患者问题:{question}
    直接回答问题，不需要其他说明,保持回答专业简洁。
    """
    return template.format(conversation_history=conversation_history,
                           disease_info_context=disease_info_context,
                           related_info_context=related_info_context,
                           question=user_input)


def generate_response_with_lora(prompt):
    """
    调用 微调后模型生成回答
    :param prompt:完整的提示词
    :return:模型生成的回答
    """
    # 加载基础模型
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="./fine-tuned-model",
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )

    # 设置为推理模式
    model=FastLanguageModel.for_inference(model)

    inputs = tokenizer(
        [prompt],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to("cuda")
    input_ids_len=inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
        repetition_penalty=1.1,
    )

    generated_tokens=outputs[0][input_ids_len:]
    response=tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return response


if __name__ == "__main__":
    start_time = time.time()
    messages = []
    user_input = "百日咳有哪些症状？"

    # 提取实体
    entities = entity_extractor.extract_entities(user_input)
    print("抽取的实体：", entities)

    # 根据实体检索疾病属性信息
    disease_name = entities.get("disease", [None])[0]
    if disease_name:
        disease_info = knowledge_retriever.retrieve_disease_info(disease_name)
        print("疾病详细信息：", disease_info)
    else:
        disease_info = {}

    # 根据实体检索关联信息
    related_info = knowledge_retriever.retrieve_related_info(entities)
    print("相关关联关系:", related_info)

    # 构建提示词
    final_prompt = build_rag_prompt(messages, user_input, related_info, disease_info)
    print("最终提示词：", final_prompt)

    star_gene_time=time.time()
    response=generate_response_with_lora(final_prompt)
    print("生成结果：",response)
    print("生成耗时：", time.time()-star_gene_time)




