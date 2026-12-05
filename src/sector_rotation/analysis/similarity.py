"""券商间持仓相似度：每个交易日各券商持有的申万一级行业集合两两比较。

指标：Jaccard = |A∩B| / |A∪B|；重合倍数 = |A∩B| / 随机重合的期望（|A|·|B| / 31），大于 1 说明比随机选更像。
只比较可归属到申万一级的标的；两家券商同一天都有仓位才记一条。
"""

from itertools import combinations

import pandas as pd

from ..consensus.topk import broker_weights

UNIVERSE = 31


def similarity(plans, industry_weights, days):
    """返回 日期 × 券商对 的相似度表。"""
    rows = []
    for day in days:
        sets = {b: {i for i, w in ws.items() if w > 0}
                for b, ws in broker_weights(plans, industry_weights, day).items()}
        for a, b in combinations(sorted(s for s, v in sets.items() if v), 2):
            inter = len(sets[a] & sets[b])
            expected = len(sets[a]) * len(sets[b]) / UNIVERSE
            rows.append({"date": day, "broker_a": a, "broker_b": b, "size_a": len(sets[a]),
                         "size_b": len(sets[b]), "overlap": inter,
                         "jaccard": inter / len(sets[a] | sets[b]), "lift": inter / expected})
    return pd.DataFrame(rows, columns=["date", "broker_a", "broker_b", "size_a", "size_b", "overlap",
                                       "jaccard", "lift"])
