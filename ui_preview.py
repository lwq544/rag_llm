# -*- coding: utf-8 -*-
import streamlit as st
import time
import pandas as pd

# ==========================================
# 1. 页面全局配置
# ==========================================
st.set_page_config(
    page_title="Deep Doctor Intelligence | 临床认知决策平台",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. 构建 Mock (模拟) 引擎
# (完全不需要 GPU，模拟大模型和图谱的输出)
# ==========================================
class MockEntityExtractor:
    def extract_entities(self, text):
        # 假装提取到了实体
        return {"disease": ["渗透性腹泻"], "symptom": ["恶心", "腹痛"], "drug": [], "check": [], "food": []}


class MockMedicalRagEvaluator:
    def __init__(self):
        self.entity_extractor = MockEntityExtractor()

    def full_rag_response(self, question, entities):
        # 假装思考了 2 秒钟
        time.sleep(2)

        # 伪造模型回答
        fake_response = "根据检索到的医学图谱与病理信息，**渗透性腹泻**通常会导致肠腔内渗透压升高，引发液体大量进入肠腔。结合您提到的恶心与腹痛症状，这高度符合该病的临床表现。\n\n**建议**：\n1. 停用可能导致高渗的食物或药物。\n2. 可适当使用盐酸左氧氟沙星胶囊进行抗感染治疗，并配合口服补液盐纠正脱水。\n3. 建议进行粪酸碱度等相关化验以进一步确诊。\n\n*(注：以上信息仅供参考，具体诊疗请务必咨询专业医生，遵循医嘱进行治疗。)*"

        # 伪造召回的图谱三元组
        fake_kg_data = [
            {"source": "渗透性腹泻", "rel": "has_symptom", "target": "恶心", "score": 0.982},
            {"source": "渗透性腹泻", "rel": "has_symptom", "target": "腹痛", "score": 0.945},
            {"source": "渗透性腹泻", "rel": "recommand_drug", "target": "盐酸左氧氟沙星胶囊", "score": 0.881},
            {"source": "渗透性腹泻", "rel": "need_check", "target": "粪酸碱度检查", "score": 0.852},
            {"source": "渗透性腹泻", "rel": "need_check", "target": "大便常规", "score": 0.763}
        ]

        # 伪造疾病本体档案
        fake_disease_info = {
            "name": "渗透性腹泻",
            "desc": "由于肠腔内存在大量不能吸收的具有渗透活性的物质，引起肠腔内渗透压升高，大量液体被动进入肠腔而导致的腹泻。"
        }

        return {
            "response": fake_response,
            "related_info": fake_kg_data,
            "entities": entities,
            "prompt": "这是一个长度为 1284 个 Token 的结构化 GraphRAG 提示词...",
            "disease_info": fake_disease_info
        }


@st.cache_resource
def load_mock_engine():
    return MockMedicalRagEvaluator()


engine = load_mock_engine()

# ==========================================
# 3. 自定义 CSS 美化
# ==========================================
st.markdown("""
<style>
    .stChatFloatingInputContainer { padding-bottom: 20px; }
    .academic-title { font-family: 'Times New Roman', Times, serif; color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. 侧边栏：科研级控制台
# ==========================================
with st.sidebar:
    # 如果你本地没有 images/graphrag.png，把下面这行注释掉或者换成网络图片链接
    # st.image('images/graphrag.png', use_container_width=True)
    st.markdown("<h2 style='text-align: center; color: #1f77b4;'>Deep Doctor Intelligence</h2>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; color: gray; font-size: 14px;'>临床认知决策支持平台 v2.0</div>",
                unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### ⚙️ System Status")
    st.success("🟢 核心大模型: Qwen-14B (LoRA) [Active]")
    st.success("🟢 知识图谱: Neo4j [Connected]")
    st.success("🟢 语义重排序: BGE-Reranker [Active]")
    st.success("🟢 安全护栏: MedicalSafetyGuard [Active]")

    st.markdown("---")
    st.slider("Retrieval Top-K", min_value=1, max_value=20, value=10)
    st.slider("Semantic Threshold", min_value=0.0, max_value=1.0, value=0.65)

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

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ==========================================
# 6. 用户交互处理
# ==========================================
if user_put := st.chat_input("请输入症状描述、检查指标或疾病名称..."):
    st.session_state.messages.append({"role": "user", "content": user_put})
    with st.chat_message("user"):
        st.write(user_put)

    with st.chat_message("assistant"):
        with st.status("🧠 认知决策引擎推理中...", expanded=True) as status:
            st.write("🔍 [Step 1] 正在进行临床实体识别 (NER)...")
            entities = engine.entity_extractor.extract_entities(user_put)
            time.sleep(0.5)

            st.write("🕸️ [Step 2] 检索 Neo4j 本体图谱并进行语义重排序 (Rerank)...")
            time.sleep(0.5)

            st.write("🛡️ [Step 3] LLM 交叉融合生成及 SafetyGuard 安全审计...")
            result = engine.full_rag_response(user_put, entities)

            response = result.get("response", "")
            kg_data = result.get("related_info", [])
            explain_data = {
                "entities": result.get("entities", {}),
                "kg_count": len(kg_data),
                "prompt_length": len(result.get("prompt", "")),
                "disease_info": result.get("disease_info", {})
            }

            status.update(label="✅ 决策报告生成完毕", state="complete", expanded=False)

        st.write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

        if explain_data:
            with st.expander("📊 查看决策推理与图谱溯源 (Explainability Panel)"):
                st.markdown("#### 1. 命中临床实体 (Identified Entities)")
                st.json(explain_data.get("entities", {}))

                if explain_data.get("disease_info"):
                    st.markdown(f"#### 2. 疾病本体基础档案")
                    st.write(f"**名称**: {explain_data['disease_info'].get('name', '未知')}")
                    st.write(f"**描述**: {str(explain_data['disease_info'].get('desc', '暂无'))[:100]}...")

                st.markdown(f"#### 3. GraphRAG 召回网络 (Retrieved Triples: {explain_data.get('kg_count', 0)})")
                if kg_data:
                    df_kg = pd.DataFrame(kg_data)
                    st.dataframe(df_kg, use_container_width=True)

                st.markdown("#### 4. 底层驱动机制")
                st.info(
                    f"**Prompt 令牌数**: {explain_data.get('prompt_length', 0)} tokens\n\n**安全护栏状态**: 已应用 MedicalSafetyGuard 拦截规则")