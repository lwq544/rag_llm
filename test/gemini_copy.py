def rerank(self, query: str, related_info: list, top_k: int = 15, threshold: float = -100.0):
    # ... 前面构造 candidates 的代码保持不变 ...

    # 3. Sigmoid 归一化与阈值过滤
    import numpy as np
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    scored_results = []
    if isinstance(scores, (float, int)):
        scores = [scores]

    for idx, score in enumerate(scores):
        prob = sigmoid(float(score))

        # 【关键修复】：取消强硬的概率截断 (threshold=-100保证全过)
        # Reranker 的主要作用是"把好东西排到前面"，截断交给 top_k 去做
        if float(score) < threshold:
            continue

        item = related_info[idx].copy()
        item['score'] = float(score)
        item['prob'] = float(prob)
        scored_results.append(item)

    # 4. 排序与截断
    scored_results.sort(key=lambda x: x['score'], reverse=True)
    final_results = scored_results[:top_k]

    if not final_results and related_info:
        return related_info[:3]

    return final_results