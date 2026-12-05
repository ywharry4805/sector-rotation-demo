"""组合与指标：等权合并按日收益、指标按 252 个交易日年化，无风险利率取 0。"""

import numpy as np
import pandas as pd

DAYS = 252


def daily_returns(nav):
    return nav.pct_change().fillna(nav.iloc[0] - 1) if len(nav) else nav


def combine(returns, turnover, active):
    """等权合并：每日对已开始（active）的成员取均值，每日再平衡；没有成员时收益、换手为 0。

    returns / turnover / active 为 日期 × 成员 的表；返回 日期 × (ret, turnover, active)。
    """
    return pd.DataFrame({"ret": returns.where(active).mean(axis=1).fillna(0.0),
                         "turnover": turnover.where(active).mean(axis=1).fillna(0.0),
                         "active": active.any(axis=1)})


def metrics(ret, active, turnover):
    """从第一个有效日起的指标；样本太短时年化指标仅作参考。"""
    r = ret[active]
    nav = (1 + r).cumprod()
    n = len(r)
    vol = r.std(ddof=1) * np.sqrt(DAYS) if n > 1 else np.nan
    ann = nav.iloc[-1] ** (DAYS / n) - 1 if n else np.nan
    mdd = (nav / nav.cummax() - 1).min() if n else np.nan
    traded = turnover[active]
    traded = traded[traded > 0]
    return pd.Series({
        "交易日数": n, "累计收益": nav.iloc[-1] - 1 if n else np.nan, "年化收益": ann, "年化波动": vol,
        "最大回撤": mdd, "夏普比率": r.mean() * DAYS / vol if vol else np.nan,
        "卡尔玛比率": ann / abs(mdd) if mdd else np.nan,
        "平均单次换手": traded.mean() if len(traded) else 0.0, "累计换手": turnover[active].sum()})
