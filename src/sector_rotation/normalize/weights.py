"""排名转权重：等权 top-k、线性衰减、Borda 分数；无排名时降级为等权集合。"""

import numpy as np
import pandas as pd


def rank_to_weight(ranks, rule, k):
    """ranks: 一份研报的排名 Series（可含 NaN）；返回同索引的权重，和为 1。"""
    if ranks.isna().all():
        return pd.Series(1 / len(ranks), index=ranks.index)
    order = ranks.rank(method="first", na_option="bottom")
    score = {
        "equal": (order <= k).astype(float),
        "linear": np.clip(k - order + 1, 0, None),
        "borda": len(order) - order + 1,
    }[rule]
    return score / score.sum()
