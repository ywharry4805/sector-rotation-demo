"""新研报处理流程里防止覆盖旧结果的规则。离线。"""

import pandas as pd

from sector_rotation.backtest.market import save_calendar
from sector_rotation.cli import evaluation_ids
from sector_rotation.evaluation.consistency import strategy_consensus


def test_evaluation_scope_never_shrinks():
    got = evaluation_ids(done={"1", "2"}, listed={"2", "3", "4"}, extracted={"3", "9"}, requested=["5"])
    assert got == {"1", "2", "3", "5"}  # 4 没抽取完、9 不在清单且未指定


def test_calendar_cache_is_merged_not_replaced(tmp_path):
    path = tmp_path / "calendar.csv"
    save_calendar(path, pd.DatetimeIndex(["2026-05-06", "2027-01-04"]))
    save_calendar(path, pd.DatetimeIndex(["2025-03-03", "2026-05-06"]))
    assert pd.read_csv(path).date.tolist() == ["2025-03-03", "2026-05-06", "2027-01-04"]


def test_strategy_consensus_keeps_every_strategy_and_instrument():
    table = pd.DataFrame({"raw_name": ["芯片", "半导体", "银行"], "canonical_industry": ["电子", "电子", "银行"],
                          "mapping_type": "alias", "valid_from": "", "valid_to": ""})

    def pick(strategy, raw, code=None):
        return {"strategy": strategy, "industry_raw": raw, "instrument_code": code, "weight": None,
                "direction": "overweight"}

    def run(i, picks):
        return {"model_name": "m", "run": i, "finish_reason": "stop", "parsed": {"picks": picks}}

    common = [pick("甲", "芯片", "1.SZ"), pick("甲", "半导体", "2.SZ"), pick("乙", "芯片", "1.SZ")]
    # 银行在每次请求里挂在不同的策略名下，任何单一策略都不够票
    runs = [run(i, [*common, pick(f"组合{i}", "银行")]) for i in range(1, 7)]
    consensus = pd.DataFrame({"industry": ["电子", "银行"], "direction": "overweight", "votes": 6,
                              "strategy": ["甲", "组合1"], "industry_raw": ["芯片", "银行"],
                              "instrument_code": ["1.SZ", None], "weight": None})
    got = strategy_consensus(runs, "2026-11-01", table, consensus)
    assert sorted(zip(got.strategy, got.industry_raw)) == [
        ("乙", "芯片"), ("甲", "半导体"), ("甲", "芯片"), ("组合1", "银行")]

    # 同名两只 ETF 同时列出 → 都保留；各请求只给其中一种代码 → 算同一个标的
    both = [run(i, [pick("甲", "银行", "3.SZ"), pick("甲", "银行", "4.SH")]) for i in range(1, 7)]
    assert sorted(strategy_consensus(both, "2026-11-01", table, consensus.iloc[:0]).instrument_code) == ["3.SZ", "4.SH"]
    either = [run(i, [pick("甲", "银行", "3.SZ" if i < 5 else "9.CSI")]) for i in range(1, 7)]
    assert strategy_consensus(either, "2026-11-01", table, consensus.iloc[:0]).instrument_code.tolist() == ["3.SZ"]
