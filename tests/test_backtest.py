import numpy as np
import pandas as pd
import pytest

from sector_rotation.backtest.engine import run_strategy
from sector_rotation.backtest.excess import signal_excess, summarize
from sector_rotation.backtest.metrics import combine, metrics
from sector_rotation.backtest.signals import (
    by_frequency,
    candidates,
    sell_date,
    strategy_name,
    weights,
)
from sector_rotation.consensus.topk import topk_plan

DAYS = pd.bdate_range("2026-11-02", periods=8)  # 周一到下周三


def prices(open_, close, codes=("A", "B")):
    return (pd.DataFrame(open_, index=DAYS, columns=codes), pd.DataFrame(close, index=DAYS, columns=codes))


def flat(value, codes=("A", "B")):
    return {c: [value] * len(DAYS) for c in codes}


def test_buy_at_open_and_sell_at_expiry_close():
    open_, close = prices({"A": [10] + [11] * 7, "B": [10.0] * 8}, {"A": [11.0] * 8, "B": [10.0] * 8})
    plan = [{"buy": DAYS[0], "sell": DAYS[2], "weights": {"A": 1.0}}]
    out, weights = run_strategy(plan, open_, close)
    assert out.nav.iloc[0] == pytest.approx(1.1)  # 开盘买入，当日收盘涨 10%
    assert out.nav.iloc[2:].eq(out.nav.iloc[2]).all()  # 到期收盘卖出后空仓，净值不变
    assert out.turnover.iloc[0] == pytest.approx(0.5)
    assert out.turnover.iloc[2] == pytest.approx(0.5)


def test_new_plan_rebalances_at_open_before_expiry():
    open_, close = prices({"A": [10, 10, 10, 10, 10, 10, 10, 10], "B": [10, 10, 12, 12, 12, 12, 12, 12]},
                          {"A": [10, 10, 10, 10, 10, 10, 10, 10], "B": [10, 10, 12, 12, 12, 12, 12, 12]})
    plan = [{"buy": DAYS[0], "sell": DAYS[4], "weights": {"A": 1.0}},
            {"buy": DAYS[2], "sell": DAYS[4], "weights": {"B": 1.0}}]
    out, weights = run_strategy(plan, open_, close)
    assert out.turnover.iloc[2] == pytest.approx(1.0)  # 满仓 A 换成满仓 B：卖 1、买 1，单边换手 1
    assert out.nav.iloc[4] == pytest.approx(1.0)


def test_equal_weight_drifts_between_rebalances():
    open_, close = prices(flat(10.0), {"A": [10, 12, 12, 12, 12, 12, 12, 12], "B": [10.0] * 8})
    out, weights = run_strategy([{"buy": DAYS[0], "sell": None, "weights": {"A": 0.5, "B": 0.5}}], open_, close)
    assert out.nav.iloc[1] == pytest.approx(1.1)
    assert out.turnover.sum() == pytest.approx(0.5)  # 持有期内不再平衡
    assert weights.iloc[1].sum() == pytest.approx(1.0) and weights.iloc[1].A > 0.5  # 上涨的一侧权重漂移变大


def test_sell_date_weekly_monthly_and_holiday():
    days = pd.bdate_range("2026-10-26", "2026-12-31")
    assert sell_date(pd.Timestamp("2026-10-27"), "weekly", days) == pd.Timestamp("2026-11-03")
    assert sell_date(pd.Timestamp("2026-11-04"), "monthly", days) == pd.Timestamp("2026-12-04")
    assert sell_date(pd.Timestamp("2026-10-31"), "weekly", days) == pd.Timestamp("2026-11-09")  # 周六到期顺延
    assert sell_date(pd.Timestamp("2026-12-30"), "monthly", days) is None


def test_weights_percent_else_equal():
    group = pd.DataFrame({"weight": [60.0, 40.0], "weight_type": "percent"})
    assert weights(group).tolist() == [0.6, 0.4]
    group["weight_type"] = "score"
    assert weights(group).tolist() == [0.5, 0.5]


def test_strategy_name_normalized():
    assert strategy_name("AI 行业轮动模型") == strategy_name("AI行业轮动模型")
    assert strategy_name(None) == "（单一组合）"
    assert strategy_name("11月配置策略") == "配置策略"


def test_candidates_prefer_code_then_name_in_report_taxonomy():
    names = pd.DataFrame({"source": ["sw", "ci"], "ts_code": ["801780.SI", "CI005021.CI"],
                          "name": ["银行", "银行"], "level": [1, 1]})
    row = pd.Series({"code": "512800.SH", "raw": "银行", "taxonomy": "citic_l1", "industry": "银行"})
    assert candidates(row, names) == ["512800.SH", "CI005021.CI"]
    row["code"], row["taxonomy"] = None, "sw_l1"
    assert candidates(row, names) == ["801780.SI", "801780.SI"]


def test_combine_only_counts_started_members():
    idx = pd.bdate_range("2026-11-02", periods=3)
    ret = pd.DataFrame({"x": [0.1, 0.1, 0.1], "y": [0.0, 0.0, 0.3]}, index=idx)
    active = pd.DataFrame({"x": [True] * 3, "y": [False, False, True]}, index=idx)
    out = combine(ret, ret * 0, active)
    assert out.ret.tolist() == pytest.approx([0.1, 0.1, 0.2])


def test_metrics_basic():
    idx = pd.bdate_range("2026-11-02", periods=4)
    ret = pd.Series([0.1, -0.1, 0.1, 0.0], index=idx)
    out = metrics(ret, pd.Series(True, index=idx), pd.Series([0.5, 0, 0.5, 0], index=idx))
    assert out["累计收益"] == pytest.approx(1.1 * 0.9 * 1.1 - 1)
    assert out["最大回撤"] == pytest.approx(-0.1)
    assert out["平均单次换手"] == pytest.approx(0.5)
    assert out["年化收益"] == pytest.approx((1.1 * 0.9 * 1.1) ** (252 / 4) - 1)
    assert np.isfinite(out["夏普比率"])


def test_topk_ties_included_and_one_vote_per_broker():
    days = pd.bdate_range("2026-11-02", "2026-11-13")
    plans = {"a|x|s": [{"docid": "1", "broker": "a", "buy": days[0], "sell": days[4]}],
             "a|x|t": [{"docid": "2", "broker": "a", "buy": days[0], "sell": days[4]}],
             "b|x|s": [{"docid": "3", "broker": "b", "buy": days[0], "sell": days[4]}]}
    weights_ = {("a|x|s", "1"): {"银行": 1.0}, ("a|x|t", "2"): {"银行": 1.0},
                ("b|x|s", "3"): {"银行": 0.5, "煤炭": 0.5}}
    plan, detail = topk_plan(plans, weights_, {"银行": "B", "煤炭": "C"}, days, days, 1)
    assert plan[0]["weights"] == {"B": 1.0}  # 银行 2 票（a、b 各一票），煤炭 1 票
    assert [d["votes"] for d in detail[:1]] == [2]


def test_load_picks_includes_boundary_dates(tmp_path, monkeypatch):
    from sector_rotation.backtest import signals
    from sector_rotation.storage.db import write

    reports = pd.DataFrame({"docid": ["1", "2"], "broker": "x", "release_date": ["2026-10-25", "2026-11-30"],
                            "rebalance_frequency": "weekly", "weight_type": "none", "universe_taxonomy": "sw_l1",
                            "consistent": True})
    picks = pd.DataFrame({"docid": ["1", "2"], "direction": "overweight", "votes": 6, "strategy": None,
                          "industry": "银行", "industry_raw": "银行", "instrument_code": None, "weight": None})
    write(tmp_path / "t.duckdb", reports=reports, strategy_picks=picks)
    (tmp_path / "c.csv").write_text("source_report_id,系列名\n1,周报\n2,周报\n")
    monkeypatch.setitem(signals.PATHS, "database", tmp_path / "t.duckdb")
    monkeypatch.setitem(signals.PATHS, "candidates", tmp_path / "c.csv")
    out = signals.load_picks(pd.Timestamp("2026-10-25"), pd.Timestamp("2026-11-30"))
    assert sorted(out.docid) == ["1", "2"]


def test_split_composite_and_excluded_strategies():
    from sector_rotation.backtest.signals import split_composite

    picks = pd.DataFrame({"raw": ["贵金属/工业金属", "银行/银行"], "code": [None, "512800.SH"],
                          "weight": [20.0, 10.0]})
    out = split_composite(picks)
    assert out.raw.tolist() == ["贵金属", "工业金属", "银行/银行"]
    assert out.weight.tolist() == [10.0, 10.0, 10.0]  # 没有代码的拆开平分权重，有代码的不拆


def test_excluded_strategies_are_dropped_and_names_kept_raw(tmp_path, monkeypatch):
    from sector_rotation.backtest import signals
    from sector_rotation.storage.db import write

    reports = pd.DataFrame({"docid": ["1", "2"], "broker": ["券商甲", "券商乙"],
                            "release_date": ["2026-11-02", "2026-11-02"],
                            "rebalance_frequency": "weekly", "weight_type": "none",
                            "universe_taxonomy": "sw_l1", "consistent": True})
    picks = pd.DataFrame({"docid": ["1", "2"], "direction": "overweight", "votes": 6,
                          "strategy": ["反 转 组合", None], "industry": "银行", "industry_raw": "银行",
                          "instrument_code": None, "weight": None})
    write(tmp_path / "t.duckdb", reports=reports, strategy_picks=picks)
    (tmp_path / "c.csv").write_text("source_report_id,系列名\n1,变盘周报\n2,CTA周报\n")
    monkeypatch.setitem(signals.PATHS, "database", tmp_path / "t.duckdb")
    monkeypatch.setitem(signals.PATHS, "candidates", tmp_path / "c.csv")
    monkeypatch.setitem(signals.CONFIG["backtest"], "exclude", ["券商乙｜*"])
    out = signals.load_picks(pd.Timestamp("2026-10-25"), pd.Timestamp("2026-11-30"))
    assert out.broker.unique().tolist() == ["券商甲"]  # 券商乙被排除
    assert out.strategy_raw.tolist() == ["反转组合"]  # 只规范空白，归并交给登记表


def test_similarity_jaccard_and_random_baseline():
    from sector_rotation.analysis.similarity import UNIVERSE, similarity

    days = pd.bdate_range("2026-11-02", periods=3)
    plans = {"a|x|s": [{"docid": "1", "broker": "a", "buy": days[0], "sell": days[1]}],
             "b|x|s": [{"docid": "2", "broker": "b", "buy": days[0], "sell": None}]}
    weights_ = {("a|x|s", "1"): {"银行": 0.5, "煤炭": 0.5}, ("b|x|s", "2"): {"银行": 0.5, "电子": 0.5}}
    out = similarity(plans, weights_, days)
    assert len(out) == 2  # 第三天 a 已到期，没有可比较的
    first = out.iloc[0]
    assert first.jaccard == pytest.approx(1 / 3)
    assert first.lift == pytest.approx(1 / (2 * 2 / UNIVERSE))


def test_by_frequency_groups_whole_strategies():
    picks = pd.DataFrame({"strategy_id": ["a", "a", "a", "b", "c", "c"],
                          "docid": ["1", "2", "3", "4", "5", "6"],
                          "frequency": ["weekly", "weekly", "monthly", None, "monthly", "weekly"]})
    assert set(by_frequency(picks, "周频").docid) == {"1", "2", "3"}
    assert set(by_frequency(picks, "月频及其他").docid) == {"4", "5", "6"}  # 各占一半算“其他”
    assert len(by_frequency(picks, "全部")) == 6


def test_topk_takes_all_when_fewer_industries_than_k():
    days = pd.bdate_range("2026-11-02", periods=5)
    plans = {"s": [{"broker": "A", "docid": "1", "buy": days[0], "sell": days[-1]}]}
    plan, detail = topk_plan(plans, {("s", "1"): {"银行": 1.0}}, {"银行": "801780.SI"}, days, days, 5)
    assert plan[0]["weights"] == {"801780.SI": 1.0}
    assert [d["industry"] for d in detail] == ["银行"]


def test_signal_excess_uses_same_window_and_next_open_exit():
    open_, close = prices({"A": [10, 10, 12, 12, 12, 12, 12, 12], "B": [10.0] * 8},
                          {"A": [10, 11, 12, 12, 15, 15, 15, 15], "B": [10.0] * 8})
    plan = [{"broker": "x", "docid": "1", "buy": DAYS[0], "sell": DAYS[5], "frequency": "weekly",
             "weights": {"A": 1.0}},
            {"broker": "x", "docid": "2", "buy": DAYS[2], "sell": None, "frequency": "weekly",
             "weights": {"A": 1.0}}]
    out = signal_excess({"s": plan}, open_, close, ["A", "B"])
    assert out.end_date.tolist() == [DAYS[2], DAYS[-1]]  # 新信号在其买入日开盘接手；到期超范围算到最后一天
    assert out.ret.tolist() == pytest.approx([0.2, 0.25])
    assert out.excess.tolist() == pytest.approx([0.1, 0.125])  # 基准 = A、B 同期等权
    summary = summarize(out, "strategy_id").loc["s"]
    assert summary.期数 == 2 and summary.跑赢比例 == 1.0


def test_constituent_mapping_splits_by_industry():
    from sector_rotation.backtest.constituents import Mapping, split_industries
    from sector_rotation.consensus.topk import sw_weights

    names = pd.DataFrame({"source": ["sw", "sw"], "ts_code": ["801780.SI", "801080.SI"],
                          "name": ["银行", "电子"], "level": [1, 1]})
    members = pd.DataFrame({"index_code": ["801780.SI", "801080.SI", "801080.SI"], "stock": ["b", "e1", "e2"]})
    cache = pd.DataFrame({"code": ["512000.SH"] * 3 + ["801780.SI"], "stock": ["b", "e1", "e2", "b"],
                          "weight": [10, 45, 45, 1]})
    mapping = Mapping(cache, members, names)
    picks = pd.DataFrame({"strategy_id": ["a|x|s", "b|x|s", "b|x|s"], "docid": ["1", "2", "2"],
                          "code": ["512000.SH", None, None], "raw": ["某ETF", "银行", "红利"],
                          "taxonomy": "etf", "industry": ["unmapped:某ETF", "银行", "theme:红利"],
                          "weight": None, "weight_type": "none", "release_date": "2026-11-01"})
    alias = pd.DataFrame({"raw_name": ["大行"], "canonical_industry": ["银行"], "mapping_type": ["alias"],
                          "valid_from": [""], "valid_to": [""]})
    short = next(picks.assign(raw="大行", code=None).itertuples())  # 没有代码才轮到对照表
    assert Mapping(cache, members, names, alias).resolve(short) == "801780.SI"  # 简称按对照表落到行业指数
    # 银行只占 10%，低于门槛不计；主题词没有成分不计
    assert split_industries(picks, mapping).industry.tolist() == ["电子", "银行"]
    assert sw_weights(picks) == {("b|x|s", "2"): {"银行": 1.0}}
    industries = sw_weights(picks, mapping)
    assert industries[("a|x|s", "1")] == {"电子": 1.0}

    # 第一大行业不到 35%（这里是三个行业各约三分之一）视为宽基，即使每个都过了 20% 也不归任何行业
    broad_names = pd.concat([names, pd.DataFrame({"source": ["sw"], "ts_code": ["801950.SI"], "name": ["煤炭"],
                                                  "level": [1]})])
    broad_members = pd.concat([members.head(2), pd.DataFrame({"index_code": ["801950.SI"], "stock": ["c"]})])
    broad = pd.DataFrame({"code": "512000.SH", "stock": ["b", "e1", "c"], "weight": [34, 33, 33]})
    first = next(picks.itertuples())
    assert Mapping(broad, broad_members, broad_names).industries(first) == {}
