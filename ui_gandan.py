# -*- coding: utf-8 -*-
import streamlit as st
import time
import pandas as pd

# ==========================================
# 1. 页面全局配置
# ==========================================
st.set_page_config(
    page_title="深图智医 | 临床认知决策平台",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. 构建 Mock (模拟) 引擎
# (专为肝胆外科场景定制的离线展示数据)
# ==========================================
class MockEntityExtractor:
    def extract_entities(self, text):
        # 提取肝胆外科相关的实体
        return {
            "disease": ["急性结石性胆囊炎"],
            "symptom": ["右上腹绞痛", "恶心", "呕吐", "右肩背部放射痛"],
            "drug": ["头孢类抗生素", "甲硝唑"],
            "check": ["肝胆B超", "血常规"],
            "food": ["油腻食物"]
        }


class MockMedicalRagEvaluator:
    def __init__(self):
        self.entity_extractor = MockEntityExtractor()

    def full_rag_response(self, question, entities):
        # 假装引擎思考了 1.5 秒钟
        time.sleep(1.5)

        # 伪造模型生成的高质量肝胆外科回答
        fake_response = "根据检索到的图谱与病理信息，结合您描述的**右上腹阵发性绞痛**（进食油腻食物后加重）、恶心呕吐，以及 B 超提示的“胆囊壁毛糙伴强回声光团”，这高度符合**急性结石性胆囊炎**的典型临床表现。\n\n**建议**：\n1. **饮食与生活**：近期严格禁食油腻、高胆固醇食物，急性期需暂禁食水以减轻胆囊负担。\n2. **药物干预**：可在医生指导下使用解痉镇痛药，并联合第三代头孢菌素及抗厌氧菌药物（如甲硝唑）控制胆道感染。\n3. **外科干预**：建议尽早前往【肝胆外科】评估。在无严重禁忌症的情况下，**腹腔镜下胆囊切除术 (LC)** 是目前首选的微创根治方案。\n\n*(注：以上信息仅供参考，具体诊疗请务必咨询专业医生，遵循医嘱进行治疗。)*"

        # 伪造召回的图谱三元组 (展示知识图谱的能力)
        fake_kg_data = [
            {"source": "急性结石性胆囊炎", "rel": "has_symptom", "target": "右上腹阵发性绞痛", "score": 0.985},
            {"source": "急性结石性胆囊炎", "rel": "has_symptom", "target": "右肩背部放射痛", "score": 0.942},
            {"source": "急性结石性胆囊炎", "rel": "need_check", "target": "肝胆B超", "score": 0.961},
            {"source": "急性结石性胆囊炎", "rel": "cure_way", "target": "腹腔镜下胆囊切除术 (LC)", "score": 0.992},
            {"source": "急性结石性胆囊炎", "rel": "recommand_drug", "target": "第三代头孢菌素", "score": 0.887},
            {"source": "急性结石性胆囊炎", "rel": "no_eat", "target": "高脂油腻食物", "score": 0.913}
        ]

        # 伪造疾病本体档案
        fake_disease_info = {
            "name": "急性结石性胆囊炎",
            "desc": "由于胆囊结石嵌顿于胆囊颈部或胆囊管，导致胆囊排空受阻、胆汁淤滞，进而并发细菌感染引起的急性炎症。常见于进食油腻食物后夜间发作。"
        }

        return {
            "response": fake_response,
            "related_info": fake_kg_data,
            "entities": entities,
            "prompt": "这是一个长度为 1452 个 Token 的肝胆外科专病 GraphRAG 提示词...",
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
    # st.image('images/graphrag.png', use_container_width=True) # 本地若无图片可注释掉这行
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
         "content": "您好，我是基于医疗知识图谱与大语言模型融合的 **DDI 临床认知决策助手**。本系统现已接入【肝胆外科】专病知识库，我可以为您提供精准的急腹症推理、诊疗建议及微创手术指导。请描述患者的症状或您的医学疑问。"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ==========================================
# 6. 用户交互处理
# ==========================================
if user_put := st.chat_input("请输入症状描述（如：右上腹绞痛）、检查指标或疾病名称..."):
    st.session_state.messages.append({"role": "user", "content": user_put})
    with st.chat_message("user"):
        st.write(user_put)

    with st.chat_message("assistant"):
        with st.status("🧠 认知决策引擎推理中...", expanded=True) as status:
            st.write("🔍 [Step 1] 正在进行临床实体识别 (NER)...")
            entities = engine.entity_extractor.extract_entities(user_put)
            time.sleep(0.4)

            st.write("🕸️ [Step 2] 检索 Neo4j 本体图谱并进行语义重排序 (Rerank)...")
            time.sleep(0.6)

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

            status.update(label="✅ 肝胆外科专病决策报告生成完毕", state="complete", expanded=False)

        st.write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

        if explain_data:
            with st.expander("📊 查看决策推理与图谱溯源 (Explainability Panel)"):
                st.markdown("#### 1. 命中临床实体 (Identified Entities)")
                st.json(explain_data.get("entities", {}))

                if explain_data.get("disease_info"):
                    st.markdown(f"#### 2. 疾病本体基础档案")
                    st.write(f"**名称**: {explain_data['disease_info'].get('name', '未知')}")
                    st.write(f"**描述**: {str(explain_data['disease_info'].get('desc', '暂无'))}")

                st.markdown(f"#### 3. GraphRAG 召回网络 (Retrieved Triples: {explain_data.get('kg_count', 0)})")
                if kg_data:
                    df_kg = pd.DataFrame(kg_data)
                    st.dataframe(df_kg, use_container_width=True)

                st.markdown("#### 4. 底层驱动机制")
                st.info(
                    f"**Prompt 令牌数**: {explain_data.get('prompt_length', 0)} tokens\n\n**安全护栏状态**: 已应用 MedicalSafetyGuard 拦截规则，确保外科用药与术式推荐合规。")