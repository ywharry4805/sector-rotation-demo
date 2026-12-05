"""轻量版 Barra 风格因子：从个股日线与估值构造 7 个风格因子，再按成分股市值加权得到行业指数的因子暴露。

因子（截面：1%/99% 缩尾，再用市值加权均值、等权标准差做 z 分数，与 Barra 同口径；未做因子正交化）：
规模 = ln(总市值)；Beta = 近 60 日对沪深 300 的回归系数；动量 = 近 270 到近 20 个交易日的累计对数收益；
估值 = 1 / PB；盈利 = 1 / PE(TTM)，亏损为缺失；流动性 = ln(近 21 日平均换手率)；残差波动 = 近 60 日对沪深 300 回归的残差标准差。
行业暴露用当前成分股（没有处理历史成分变动），行业 L1-L3 与申万、中信两套指数都有。
"""

import numpy as np
import pandas as pd

FACTORS = ["规模", "Beta", "动量", "估值", "盈利", "流动性", "残差波动"]
BETA_DAYS, SKIP, LOOKBACK, LIQ_DAYS = 60, 20, 270, 21


def raw_factors(panel, market):
    """个股原始因子：{因子: 日期 × 股票}。panel 为长表，market 为沪深 300 的 trade_date / pct_chg。"""
    wide = lambda col: panel.pivot(index="trade_date", columns="ts_code", values=col).sort_index()  # noqa: E731
    ret = wide("pct_chg") / 100
    mkt = market.set_index("trade_date").pct_chg.reindex(ret.index) / 100
    cov = ret.rolling(BETA_DAYS, min_periods=40).cov(mkt)
    var = mkt.rolling(BETA_DAYS, min_periods=40).var()
    beta = cov.div(var, axis=0)
    resid_var = (ret.rolling(BETA_DAYS, min_periods=40).var() - beta**2 * var.values[:, None]).clip(lower=0)
    cum, seen = np.log1p(ret).fillna(0).cumsum(), ret.notna().cumsum()
    momentum = (cum.shift(SKIP) - cum.shift(LOOKBACK)).where(seen.shift(SKIP) - seen.shift(LOOKBACK) >= 200)
    pb, pe = wide("pb"), wide("pe_ttm")
    return {"规模": np.log(wide("total_mv")), "Beta": beta, "动量": momentum,
            "估值": (1 / pb).where(pb > 0), "盈利": (1 / pe).where(pe > 0),
            "流动性": np.log(wide("turnover_rate").rolling(LIQ_DAYS, min_periods=15).mean() + 1e-4),
            "残差波动": resid_var**0.5}


def standardize(frame, cap):
    """每个交易日截面：缩尾后做市值加权 z 分数。"""
    low, high = frame.quantile(0.01, axis=1), frame.quantile(0.99, axis=1)
    clipped = frame.clip(lower=low, upper=high, axis=0)
    weight = cap.where(clipped.notna())
    mean = (clipped * weight).sum(axis=1) / weight.sum(axis=1)
    return clipped.sub(mean, axis=0).div(clipped.std(axis=1), axis=0)


def industry_exposures(panel, market, members, days):
    """行业指数每天的因子暴露（成分股总市值加权），返回 日期 × 指数代码 为索引、因子为列的表。"""
    cap = panel.pivot(index="trade_date", columns="ts_code", values="total_mv").sort_index()
    raw = raw_factors(panel, market)
    stock = {f: standardize(v.loc[days], cap.loc[days]) for f, v in raw.items()}
    member = pd.crosstab(members.index_code, members.stock).reindex(columns=cap.columns, fill_value=0)
    matrix = member.values.astype(float)
    rows = []
    for day in days:
        z = np.column_stack([stock[f].loc[day].values for f in FACTORS])
        valid = ~np.isnan(z)
        weight = matrix * cap.loc[day].fillna(0).values
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (weight @ np.where(valid, z, 0.0)) / (weight @ valid.astype(float))
        rows.append(pd.DataFrame(value, index=pd.MultiIndex.from_product([[day], member.index]), columns=FACTORS))
    return pd.concat(rows).rename_axis(["date", "index_code"])


def portfolio_exposure(weights, exposure):
    """组合暴露：持仓权重 × 指数暴露，只对取得暴露的标的归一；返回 (日期 × 因子, 覆盖率)。

    weights: 日期 × 代码（占净值比例）；exposure: (date, index_code) 为索引、因子为列。覆盖率 = 取得暴露的持仓占全部持仓的比例。
    """
    out = {}
    total = weights.sum(axis=1)
    for factor in FACTORS:
        x = exposure[factor].unstack("index_code").reindex(index=weights.index, columns=weights.columns)
        covered = weights.where(x.notna(), 0.0)
        out[factor] = (covered * x.fillna(0.0)).sum(axis=1) / covered.sum(axis=1).replace(0, np.nan)
    first = exposure[FACTORS[0]].unstack("index_code").reindex(index=weights.index, columns=weights.columns)
    coverage = weights.where(first.notna(), 0.0).sum(axis=1) / total.replace(0, np.nan)
    return pd.DataFrame(out), coverage
