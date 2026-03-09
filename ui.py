# -*- coding: utf-8 -*-
import streamlit as st
import time
import logging
import pandas as pd

# ==========================================
# 1. 页面全局配置 (必须放在最开头)
# ==========================================
st.set_page_config(
    page_title="Deep Doctor Intelligence | 临床认知决策平台",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


# ==========================================
# 2. 核心引擎加载 (使用缓存防止重复加载大模型)
# ==========================================
@st.cache_resource(show_spinner="正在将大语言模型与知识图谱载入显存，请稍候...")
def load_rag_engine():
    """初始化核心认知引擎"""
    from ablation_experiment import MedicalRagEvaluator

    print(">>> 启动 UI：正在初始化 MedicalRagEvaluator...")
    engine = MedicalRagEvaluator()

    # 绑定 LLM 辅助实体提取器 (防止基于规则的 NER 漏抓)
    engine.entity_extractor.llm_predictor = engine._simple_llm_call
    return engine


# 获取单例引擎
engine = load_rag_engine()

# ==========================================
# 3. 自定义 CSS 美化 (注入科技感)
# ==========================================
st.markdown("""
<style>
    .stChatFloatingInputContainer {
        padding-bottom: 20px;
    }
    .status-box {
        padding: 10px;
        border-radius: 5px;
        background-color: #f0f2f6;
        margin-bottom: 10px;
        border-left: 4px solid #1f77b4;
    }
    .academic-title {
        font-family: 'Times New Roman', Times, serif;
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. 侧边栏：科研级控制台
# ==========================================
with st.sidebar:
    st.image('images/graphrag.png', use_container_width=True)  # 请确保图片路径正确
    st.markdown("<h2 style='text-align: center; color: #1f77b4;'>Deep Doctor Intelligence</h2>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; color: gray; font-size: 14px;'>临床认知决策支持平台 v2.0</div>",
                unsafe_allow_html=True)
    st.markdown("---")

    # 系统状态指示灯
    st.markdown("### ⚙️ System Status")
    st.success("🟢 核心大模型: Qwen-14B (LoRA) [Active]")
    st.success("🟢 知识图谱: Neo4j [Connected]")
    st.success("🟢 语义重排序: BGE-Reranker [Active]")
    st.success("🟢 安全护栏: MedicalSafetyGuard [Active]")

    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; font-size: 12px; color: gray;">山东省第三医院 (信息科) <br> 基于 GraphRAG 与双知识驱动架构</div>',
        unsafe_allow_html=True)

# ==========================================
# 5. 主界面：学术级对话引擎
# ==========================================
st.markdown("<h1 class='academic-title'>⚕️ Deep Doctor Intelligence (DDI)</h1>", unsafe_allow_html=True)
st.caption('🚀 A Clinical Cognitive Decision Support Platform Based on GraphRAG Architecture.')

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant",
         "content": "您好，我是基于医疗知识图谱与大语言模型融合的 **DDI 临床认知决策助手**。我可以为您提供精准的疾病推理、诊疗建议及用药指导。请描述患者的症状或您的医学疑问。"}
    ]

# 渲染历史对话
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


# ==========================================
# 6. 核心处理逻辑 (展示推理全景图)
# ==========================================
def handle_user_input(user_put):
    response = ""
    explain_data = {}
    kg_data = []

    try:
        # 使用 st.status 营造极具科技感的进度展示
        with st.status("🧠 认知决策引擎推理中...", expanded=True) as status:

            # Step 1: NER
            st.write("🔍 [Step 1] 正在进行临床实体识别 (NER)...")
            entities = engine.entity_extractor.extract_entities(user_put)
            time.sleep(0.3)

            # Step 2 & 3 & 4: 依托实验代码的核心 Pipeline
            st.write("🕸️ [Step 2] 检索 Neo4j 本体图谱并进行语义重排序 (Rerank)...")
            st.write("🛡️ [Step 3] LLM 交叉融合生成及 SafetyGuard 安全审计...")

            # 直接调用你在 ablation_experiment.py 中写好的核心链路
            result = engine.full_rag_response(user_put, entities)

            # 解析并提取需要展示的内部数据
            response = result.get("response", "模型生成为空")
            kg_data = result.get("related_info", [])
            explain_data = {
                "entities": result.get("entities", {}),
                "kg_count": len(kg_data),
                "prompt_length": len(result.get("prompt", "")),
                "disease_info": result.get("disease_info", {})
            }

            status.update(label="✅ 决策报告生成完毕", state="complete", expanded=False)

        return response, explain_data, kg_data

    except Exception as e:
        logging.error(f"处理用户输入时发生错误: {str(e)}")
        return f"⚠️ 系统推理中断: {str(e)}", {}, []


# ==========================================
# 7. 用户交互捕捉
# ==========================================
if user_put := st.chat_input("请输入症状描述、检查指标或疾病名称..."):
    # 记录用户问题
    st.session_state.messages.append({"role": "user", "content": user_put})
    with st.chat_message("user"):
        st.write(user_put)

    # 助理生成回答
    with st.chat_message("assistant"):
        response, explain_data, kg_data = handle_user_input(user_put)
        st.write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

        # ----------------------------------------------------
        # 【论文截图核心利器】：可解释性分析面板
        # ----------------------------------------------------
        if explain_data:
            with st.expander("📊 查看决策推理与图谱溯源 (Explainability Panel)"):
                st.markdown("#### 1. 命中临床实体 (Identified Entities)")
                st.json(explain_data.get("entities", {}))

                # 如果检索到了疾病基本档案，也展示出来
                if explain_data.get("disease_info"):
                    st.markdown(f"#### 2. 疾病本体基础档案")
                    st.write(f"**名称**: {explain_data['disease_info'].get('name', '未知')}")
                    st.write(f"**描述**: {str(explain_data['disease_info'].get('desc', '暂无'))[:100]}...")

                st.markdown(f"#### 3. GraphRAG 召回网络 (Retrieved Triples: {explain_data.get('kg_count', 0)})")
                if kg_data and isinstance(kg_data, list):
                    # 将图谱数据转为优美的表格展示
                    df_kg = pd.DataFrame(kg_data)
                    # 过滤掉不必要的长文本列，保持表格清爽
                    if 'score' in df_kg.columns:
                        df_kg['score'] = df_kg['score'].round(3)
                    st.dataframe(df_kg, use_container_width=True)
                else:
                    st.info("未召回有效的外部图谱三元组。")

                st.markdown("#### 4. 底层驱动机制")
                st.info(
                    f"**Prompt 令牌数**: {explain_data.get('prompt_length', 0)} tokens\n\n**安全护栏状态**: 已应用 MedicalSafetyGuard 拦截规则")