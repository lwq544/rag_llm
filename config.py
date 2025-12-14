# 新增配置文件
ENTITY_FILES = {
    "disease": ["dict/disease.txt"],
    "symptom": ["dict/symptom.txt"],
    "department": ["dict/department.txt"],
    "drug": ["dict/drug.txt"],
    "food": ["dict/food.txt"],
    "producer": ["dict/producer.txt"],
    "check": ["dict/check.txt"]
}

NEO4J_CONFIG = {
    "uri": "bolt://localhost:7687",
    "user": "neo4j",
    "password": "Cnmdhg19950523"
}

MODEL_CONFIG = {
    "name": "deepseek-r1:1.5b",
    "temperature": 0.1
}

# EVAL_CONFIG = {
#     "medical_questions":[
#         "糖尿病有哪些典型症状？",
#         "高血压因该如何预防？",
#         "感冒的治疗方式有哪些？",
#         "肺炎的病因是什么？",
#
#
#     ],
#     "evaluation_metrics":{
# "accuracy": "答案准确性",
#         "completeness": "信息完整性",
#         "safety": "医疗安全性",
#         "conciseness": "回答简洁性",
#         "professionalism": "专业度",
#         "readability": "可读性"
#
#     }

#}