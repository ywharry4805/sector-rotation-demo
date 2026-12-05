"""F2–F8 离线测试：临时 PDF、伪造 LLM 客户端，不调用付费 API。"""

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pymupdf
import pytest

from sector_rotation.analysis.describe import describe
from sector_rotation.evaluation.consistency import evaluate_report
from sector_rotation.extraction import llm
from sector_rotation.extraction.checks import evidence_matched, rule_issues
from sector_rotation.normalize.industry import candidates, load_map, lookup
from sector_rotation.normalize.weights import rank_to_weight
from sector_rotation.parser.pdf import locate_pages, parse_pdf, section_text
from sector_rotation.storage.db import read, write

TABLE = load_map("configs/industry_map.csv")
PAGES = [
    {"page": 1, "text": "宏观回顾", "tables": [], "ocr": False},
    {"page": 2, "text": "本期配置建议：超配 电子、 医药，低配煤炭", "tables": [], "ocr": False},
]


def pick(name, rank=None, weight=None, direction="overweight", evidence="超配电子", page=2,
         strategy=None):
    return dict(strategy=strategy, industry_raw=name, rank=rank, weight=weight, direction=direction,
                instrument_code=None, instrument_name=None, evidence=evidence, page=page,
                confidence=0.9)


def run(model, n, picks, broker="券商甲", day="2026-11-07", finish="stop", frequency="weekly"):
    parsed = dict(is_rotation_report=True, broker=broker, doc_date=day, signal_date="2026-11-06",
                  rebalance_frequency=frequency, holding_start=None, holding_end=None,
                  period="下周", weight_type="rank_only", picks=picks,
                  universe=dict(taxonomy="citic_l1", size=30, description="中信一级行业"))
    return dict(model_name=model, run=n, parsed=parsed, finish_reason=finish)


def test_sw_map_has_31_industries_and_rules():
    assert (TABLE.source_taxonomy == "sw2021").sum() == 31
    assert lookup("电子行业", date(2026, 1, 1), TABLE) == (["电子"], "1:1")
    assert lookup("消费电子", date(2026, 1, 1), TABLE) == (["电子"], "alias")
    assert lookup("采掘", date(2020, 1, 1), TABLE) == (["煤炭", "石油石化"], "1:n")
    assert lookup("采掘", date(2026, 1, 1), TABLE) == ([], "unmapped")
    assert lookup("红利", date(2026, 1, 1), TABLE) == ([], "theme")
    assert "电子" in candidates("电子设备", TABLE)


def test_rank_to_weight_rules():
    ranks = pd.Series([1, 2, 3, 4])
    assert rank_to_weight(ranks, "equal", 2).tolist() == [0.5, 0.5, 0, 0]
    assert rank_to_weight(ranks, "linear", 2).round(3).tolist() == [0.667, 0.333, 0, 0]
    assert rank_to_weight(ranks, "borda", 2).tolist() == [0.4, 0.3, 0.2, 0.1]
    assert rank_to_weight(pd.Series([None, None]), "linear", 2).tolist() == [0.5, 0.5]


def test_parse_pdf_locate_and_section(tmp_path):
    path = tmp_path / "1.pdf"
    with pymupdf.open() as doc:
        for text in ["Macro review", "Allocation: overweight", "Appendix", "Disclaimer"]:
            doc.new_page().insert_text((72, 72), text)
        doc.save(path)
    parsed = parse_pdf(path, ocr_min_chars=5)
    assert len(parsed["pages"]) == 4 and not parsed["pages"][0]["ocr"]
    assert locate_pages(parsed, ["Allocation", "Appendix"], 10_000) == [1, 2, 3]
    assert locate_pages(parsed, ["Allocation", "Appendix"], 40) == [1, 2]
    assert locate_pages(parsed, ["不存在"], 10_000) == [1]
    assert "=== 第2页 ===" in section_text(parsed, [2])


def test_checks():
    parsed = {"pages": PAGES}
    assert evidence_matched("超配 电子", parsed, 2)
    assert evidence_matched("超配电子", parsed, 1)  # 相邻页容忍
    assert not evidence_matched("超配银行", parsed, 2)
    bad = dict(weight_type="percent", picks=[pick("电子", 1, 60), pick("医药", 3, 30)])
    assert rule_issues(bad) == ["weight_sum=90", "rank_not_consecutive"]


def test_extract_caches_each_run(tmp_path, monkeypatch):
    content = json.dumps(run("x", 1, [pick("电子", 1)])["parsed"])
    calls = []

    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                model="deepseek-flash-2026", usage=SimpleNamespace(model_dump=lambda: {}),
                choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                         finish_reason="stop")])

    monkeypatch.setattr(llm, "OpenAI", Client)
    monkeypatch.setattr(llm, "api_key", lambda name: "test")
    for _ in range(2):
        llm.extract_report("9", "标题", "正文", "abc", ["deepseek", "qwen"], 2, tmp_path)
    assert len(calls) == 4 and calls[0]["temperature"] > 0
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[-1]["extra_body"] == {"enable_thinking": False}
    llm.extract_report("8", "标题", "正文", "abc", ["deepseek"], 1, tmp_path, "extract_v3", True)
    assert calls[-1]["extra_body"] is None
    assert llm.load_runs(tmp_path, "8", "extract_v3")[0]["extra_body"] is None
    records = llm.load_runs(tmp_path, "9", "extract_v4")
    assert len(records) == 4 and records[0]["parsed"]["picks"][0]["industry_raw"] == "电子"
    assert records[0]["model_version"] == "deepseek-flash-2026" and records[0]["input_sha256"]


def test_empty_choices_recorded_as_failure():
    response = SimpleNamespace(model="qwen", choices=[], usage=SimpleNamespace(model_dump=lambda: {}),
                               model_dump=lambda mode: {"choices": []})
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: response)))
    record = llm.extract(client, "qwen", "prompt", 1)
    assert record["finish_reason"] == "no_choices" and record["parsed"] is None
    assert record["error"] and record["response"] == {"choices": []}


def test_consistency_consensus_and_flags():
    parsed = {"pages": PAGES}
    same = [pick("电子", 1), pick("医药生物", 2), pick("银行", 3), pick("红利", None),
            pick("煤炭", None, direction="underweight")]
    runs = [run("deepseek", 1, same), run("deepseek", 2, same),
            run("qwen", 1, [pick("电子元器件", 1), pick("医药", 2), pick("电子", 3), pick("银行", 4),
                                pick("红利", None)]),
            run("qwen", 2, same)]
    report, consensus, picks = evaluate_report("1", runs, parsed, date(2026, 11, 7), TABLE, 4, 0.8, 0.5)
    assert report["consistent"] and report["jaccard"] == 1 and report["spearman"] is not None
    second_merged = picks[(picks.model_name == "qwen") & (picks.run == 1)]
    assert second_merged.set_index("industry")["rank"].dropna().to_dict() == {
        "电子": 1, "医药生物": 2, "银行": 4}
    assert set(consensus.industry) == {"电子", "医药生物", "银行", "theme:红利", "煤炭"}

    runs[3] = run("qwen", 2, [pick("钢铁", 1)], broker="中信证券", frequency="monthly")
    report, consensus, _ = evaluate_report("1", runs, parsed, date(2026, 11, 7), TABLE, 4, 0.8, 0.5)
    assert not report["consistent"] and report["broker_agree"] == 0.75
    assert report["rebalance_frequency"] == "weekly" and report["frequency_agree"] == 0.75
    assert report["universe_taxonomy"] == "citic_l1" and report["universe_size"] == 30
    assert report["signal_date_agree"] == 1
    assert report["jaccard"] == report["jaccard_within_model"] == 0.5
    assert "钢铁" not in set(consensus.industry)

    runs[3] = run("qwen", 2, same, finish="length")
    report, _, _ = evaluate_report("1", runs, parsed, date(2026, 11, 7), TABLE, 4, 0.8, 0.5)
    assert report["n_ok"] == 3 and not report["consistent"]
    report, _, _ = evaluate_report("1", runs[:2], parsed, date(2026, 11, 7), TABLE, 4, 0.8, 0.5)
    assert report["jaccard"] == 1 and not report["consistent"]  # 缺少 Qwen 的请求


def test_multi_strategy_union_and_votes():
    parsed = {"pages": PAGES}
    both = [pick("电子", 1, strategy="景气"), pick("银行", 2, strategy="景气"),
            pick("电子", 1, strategy="调研"), pick("煤炭", 2, strategy="调研")]
    runs = [run("deepseek", 1, both), run("deepseek", 2, both), run("qwen", 1, both),
            run("qwen", 2, both[:2])]
    report, consensus, picks = evaluate_report("1", runs, parsed, date(2026, 11, 7), TABLE, 4, 0.8, 0.5)
    assert len(picks[(picks.model_name == "deepseek") & (picks.run == 1)]) == 4
    assert report["n_strategies"] == 2 and report["strategy_count_agree"] == 0.75
    assert report["spearman"] is None or report["spearman"] == 1
    votes = consensus.set_index("industry").votes.to_dict()
    assert votes == {"电子": 4, "银行": 4, "煤炭": 3}
    assert report["jaccard"] == pytest.approx((3 * 1 + 3 * 2 / 3) / 6)


def test_storage_and_describe(tmp_path):
    reports = pd.DataFrame({
        "docid": ["1", "2", "3", "4"],
        "broker": ["A", "A", "A", "B"],
        "release_date": pd.to_datetime(["2026-09-05", "2026-09-20", "2026-10-03", "2026-10-03"]),
    })
    picks = pd.DataFrame({
        "docid": ["1", "1", "2", "2", "3", "3", "4", "4"],
        "industry": ["电子", "银行", "电子", "煤炭", "电子", "医药生物", "银行", "煤炭"],
        "direction": ["overweight"] * 7 + ["underweight"],
        "rank": [1, 2, 1, 2, 2, 1, 1, None],
    })
    write(tmp_path / "t.duckdb", reports=reports, picks=picks)
    assert len(read(tmp_path / "t.duckdb", "SELECT * FROM picks")) == 8
    assert read(tmp_path / "t.duckdb", "SELECT count(*) n FROM backtest_results").n[0] == 0
    summary, preference = describe(reports, picks, 2)
    a, b = summary.loc["A"], summary.loc["B"]
    assert a.n_reports == 3 and a.n_months == 2 and a.n_picks == 6
    # 9 月取最新研报 2：{电子, 煤炭}；10 月 {医药生物, 电子} -> 换手 0.5
    assert a.top2_turnover == pytest.approx(0.5) and pd.isna(b.top2_turnover)
    assert a.hhi == pytest.approx((3 / 6) ** 2 + 3 * (1 / 6) ** 2) and b.hhi == 1
    assert a.top_industries.startswith("电子") and preference.loc["B", "银行"] == 1


def test_cli_evaluate_load_describe(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from sector_rotation import cli

    for key in ["raw_pdf", "parsed_text", "llm_output", "evaluation", "analysis"]:
        monkeypatch.setitem(cli.PATHS, key, tmp_path / key)
    monkeypatch.setitem(cli.PATHS, "database", tmp_path / "t.duckdb")
    monkeypatch.setitem(cli.PATHS, "candidates", tmp_path / "candidates.csv")
    (tmp_path / "series_reports.csv").write_text("source_report_id\n1\n2\n")  # 不带 --docid 时按清单评估
    (tmp_path / "raw_pdf").mkdir()
    (tmp_path / "parsed_text").mkdir()
    reports = {}
    for docid, day, picks in [("1", "2026年10月08日 09:00", ["电子", "银行"]),
                              ("2", "2026年11月05日 09:00", ["电子", "AI算力", "化纤"])]:
        reports[docid] = dict(docid=docid, title="t" + docid, broker="A", status="downloaded",
                              source_url="u", list_datetime_raw=day, sha256="h")
        (tmp_path / "parsed_text" / f"{docid}.json").write_text(json.dumps({"pages": PAGES}))
        for model in ["deepseek", "qwen"]:
            for n in [1, 2, 3]:
                path = tmp_path / "llm_output" / docid / model / "extract_v4" / f"run{n}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                record = run(model, n, [pick(x, i + 1) for i, x in enumerate(picks)], "A")
                record |= dict(docid=docid, model_version="v", prompt_version="extract_v4",
                               prompt_sha256="p", input_sha256="i", temperature=0.3,
                               error=None, created_at="now")
                path.write_text(json.dumps(record))
    (tmp_path / "raw_pdf" / "catalog.json").write_text(json.dumps({"reports": reports}))
    runner = CliRunner()
    for args in [["evaluate"], ["load"], ["describe", "--k", "2"]]:
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0, result.output
    unmapped = pd.read_csv(tmp_path / "evaluation" / "unmapped_names.csv")
    assert unmapped.industry_raw.tolist() == ["化纤"]
    summary = pd.read_csv(tmp_path / "analysis" / "broker_summary.csv", index_col=0)
    assert summary.loc["A", "n_reports"] == 2 and summary.loc["A", "top2_turnover"] == 0.5
    assert read(tmp_path / "t.duckdb", "SELECT count(*) n FROM llm_runs").n[0] == 12
    stored = read(tmp_path / "t.duckdb", "SELECT * FROM reports ORDER BY docid")
    assert str(stored.release_time[0]) == "2026-10-08 09:00:00"
    assert stored.rebalance_frequency.tolist() == ["weekly", "weekly"]


def test_parse_xlsx_keeps_signal_text_and_drops_series(tmp_path):
    from datetime import datetime

    import openpyxl

    from sector_rotation.parser.xlsx import parse_xlsx

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "模型"
    sheet.append(["策略简介", "本月关注：银行、煤炭。"])
    sheet.append([datetime(2026, 1, 5), 1.0, 1.0, 0.0, "累计收益", "10%"])
    sheet.append([datetime(2026, 1, 6), 1.1, 1.0, 0.1])
    sheet.append([46327, "银行 50%", "煤炭 50%"])
    path = tmp_path / "d.xlsx"
    book.save(path)
    page = parse_xlsx(path)["pages"][0]["text"]
    assert "本月关注：银行、煤炭" in page and "累计收益 | 10%" in page
    assert "2026-01-06" not in page and "2026-11-" in page
