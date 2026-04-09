def build_rag_prompt_with_chatml(self, messages, user_input, kg_data):
    background_knowledge = self.knowledge_retriever.format_for_llm(kg_data)

    target_disease = "相关疾病"
    if kg_data.get("profiles"):
        import re
        match = re.search(r'【(.*?)简介】', kg_data["profiles"][0])
        if match:
            target_disease = match.group(1)

    # [核心修改] 引入自适应任务分配，防止模型在简单问题上过度发散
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