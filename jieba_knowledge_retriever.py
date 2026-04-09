# -*- coding: utf-8 -*-
from neo4j import GraphDatabase
from config import NEO4J_CONFIG
import logging


class knowledgeRetriever:
    """
    [SCI Innovation] Multi-hop Knowledge Subgraph Retriever
    功能：实现基于医疗实体中心的多跳子图提取与知识聚合
    """

    def __init__(self, uri=None, user=None, password=None):
        # 兼容旧版的传参方式和新版的配置文件读取
        self.uri = uri or NEO4J_CONFIG["uri"]
        self.user = user or NEO4J_CONFIG["user"]
        self.password = password or NEO4J_CONFIG["password"]
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

        self.rel_map = {
            'common_drug': '常用药物', 'recommand_drug': '推荐药物',
            'has_symptom': '关联症状', 'need_check': '建议检查',
            'no_eat': '忌吃食物', 'recommand_eat': '推荐食谱',
            'do_eat': '宜吃食物', 'accompany_with': '并发症',
            'belongs_to': '归属科室', 'drug_of': '生产企业'
        }

    def close(self):
        if self.driver:
            self.driver.close()

    def retrieve_knowledge(self, entities, hop=2):
        """核心方法：多跳子图提取"""
        all_terms = []
        for v in entities.values():
            if isinstance(v, list): all_terms.extend(v)

        if not all_terms:
            return {"profiles": [], "relations": []}

        # 1. 检索核心实体的详细属性
        disease_profiles = self._get_disease_profiles(entities.get('disease', []))

        # 2. 检索关系路径
        triples = self._get_multi_hop_relations(all_terms, hop=hop)

        return {
            "profiles": disease_profiles,
            "relations": triples
        }

    def _get_disease_profiles(self, diseases):
        if not diseases: return []
        # 注意：这里 Cypher 使用的是 $names
        query = """
        MATCH (d:Disease) WHERE d.name IN $names
        RETURN d.name as name, d.desc as desc, d.cause as cause, 
               d.prevent as prevent, d.cure_way as cure_way
        """
        profiles = []
        try:
            # 【修复点】：必须使用 self.driver.session()
            with self.driver.session() as session:
                # 【修复点】：传参名必须是 names=diseases 以匹配 $names
                result = session.run(query, names=diseases)
                for record in result:
                    data = record.data()
                    text = f"【{data['name']}简介】{data['desc']}。病因：{data['cause']}。预防：{data['prevent']}。治疗：{data['cure_way']}。"
                    profiles.append(text)
        except Exception as e:
            logging.error(f"查询疾病画像失败: {e}")

        return profiles

    def _get_multi_hop_relations(self, terms, hop=2):
        if hop == 1:
            query = """
            MATCH (n)-[r]-(m)
            WHERE n.name IN $terms
            RETURN n.name as source, type(r) as rel, m.name as target
            LIMIT 50
            """
        else:
            query = """
            MATCH (n)-[r1]-(mid)-[r2]-(m)
            WHERE n.name IN $terms AND n <> m
            RETURN n.name as source, type(r1) as rel1, mid.name as mid, type(r2) as rel2, m.name as target
            LIMIT 30
            """

        triples = []
        try:
            with self.driver.session() as session:
                # 传参 terms 对应 $terms
                result = session.run(query, terms=terms)
                for record in result:
                    d = record.data()
                    if hop == 1:
                        rel_name = self.rel_map.get(d['rel'], d['rel'])
                        triples.append({
                            "source": d['source'],
                            "rel": rel_name,
                            "target": d['target']
                        })
                    else:
                        triples.append({
                            "source": d['source'],
                            "rel": "间接关联",
                            "target": f"{d['target']}(经由{d['mid']})"
                        })
        except Exception as e:
            logging.error(f"多跳查询失败: {e}")

        return triples

    def format_for_llm(self, kg_data):
        """格式化为自然语言上下文"""
        context = []
        if kg_data.get("profiles"):
            context.append("--- 专业百科知识 ---")
            context.extend(kg_data["profiles"])

        if kg_data.get("relations"):
            context.append("\n--- 知识关联图谱 ---")
            for r in kg_data["relations"]:
                context.append(f"· {r['source']} -> {r['rel']} -> {r['target']}")

        return "\n".join(context)