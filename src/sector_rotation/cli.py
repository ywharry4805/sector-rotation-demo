"""流水线命令：parse → extract → evaluate → load → describe，每步落盘中间产物；process 串起新研报的处理。"""

import importlib.util
import json
import subprocess
import sys

import pandas as pd
import typer

from .config import CONFIG, PATHS

app = typer.Typer(no_args_is_help=True, help="券商行业轮动研报平台")

DocIds = typer.Option(None, "--docid", help="指定研报 docid，可重复")
Latest = typer.Option(10, help="未指定 docid 时取最近 N 篇已下载 PDF")


def catalog():
    """data/raw_pdf/catalog.json 为券商与外发时间的唯一来源（格式见 README）。"""
    reports = json.loads((PATHS["raw_pdf"] / "catalog.json").read_text())["reports"]
    frame = pd.DataFrame(reports.values())
    frame = frame[(frame.status == "downloaded") | (frame.get("format") == "xlsx")].copy()
    frame["release_time"] = pd.to_datetime(frame.list_datetime_raw, format="%Y年%m月%d日 %H:%M")
    frame["release_date"] = frame.release_time.dt.date
    return frame.sort_values("list_datetime_raw", ascending=False).set_index("docid", drop=False)


def selected(docids, latest):
    frame = catalog()
    return frame.loc[docids] if docids else frame.head(latest)


def parsed_pdf(docid):
    from .parser.pdf import parse_to_disk

    pdf = PATHS["raw_pdf"] / "pdfs" / f"{docid}.pdf"
    if not pdf.exists():  # Excel 研报
        pdf = PATHS["raw_pdf"] / "non_pdf" / f"{docid}.xlsx"
    return parse_to_disk(pdf, PATHS["parsed_text"], CONFIG["parser"]["ocr_min_chars"])


def pages_for_llm(parsed):
    from .parser.pdf import locate_pages

    return locate_pages(parsed, CONFIG["parser"]["section_keywords"], CONFIG["parser"]["max_chars"])


@app.command()
def parse(docid: list[str] = DocIds, latest: int = Latest):
    """F2 解析 PDF 文本与表格到 data/parsed_text/。"""
    for row in selected(docid, latest).itertuples():
        parsed = parsed_pdf(row.docid)
        pages = pages_for_llm(parsed)
        ocr = sum(p["ocr"] for p in parsed["pages"])
        typer.echo(f"{row.docid} {row.broker} {row.title}: {len(parsed['pages'])}页, "
                   f"关键页{pages}, OCR {ocr}页")


@app.command()
def extract(
    docid: list[str] = DocIds,
    latest: int = Latest,
    models: list[str] = typer.Option(list(CONFIG["extraction"]["models"]), "--model"),
    runs: int = typer.Option(CONFIG["extraction"]["runs_per_model"]),
    prompt_version: str = typer.Option(CONFIG["extraction"]["prompt_version"], help="prompt 版本，也是缓存目录名"),
    thinking: bool = typer.Option(False, "--thinking", help="开启推理（不带配置里关闭推理的参数）"),
    workers: int = typer.Option(4, min=1, help="并发处理的研报数"),
    execute: bool = typer.Option(False, "--execute", help="实际调用付费 API；默认只估算"),
):
    """F3 DeepSeek 与 Qwen 各请求多次，原始输出缓存到 data/llm_output/。"""
    from concurrent.futures import ThreadPoolExecutor

    from .extraction.llm import extract_report, run_path
    from .parser.pdf import section_text

    def one(row):
        parsed = parsed_pdf(row.docid)
        text = section_text(parsed, pages_for_llm(parsed))
        todo = [(m, i) for m in models for i in range(1, runs + 1)
                if not run_path(PATHS["llm_output"], row.docid, m, prompt_version, i).exists()]
        typer.echo(f"{row.docid} {row.title}: 输入 {len(text)} 字, 待请求 {len(todo)} 次")
        if execute and todo:
            extract_report(row.docid, row.title, text, parsed["sha256"], models, runs,
                           PATHS["llm_output"], prompt_version, thinking)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, selected(docid, latest).itertuples()))


def listed_ids():
    """券商系列清单里的 docid；还没有清单时为空。"""
    path = PATHS["candidates"].with_name("series_reports.csv")
    return set(pd.read_csv(path, dtype=str).source_report_id) if path.exists() else set()


def n_expected_runs():
    return len(CONFIG["extraction"]["models"]) * CONFIG["extraction"]["runs_per_model"]


def cached_runs(docid):
    root = PATHS["llm_output"] / docid
    return len(list(root.glob(f"*/{CONFIG['extraction']['prompt_version']}/run*.json")))


def evaluation_ids(done, listed, extracted, requested=()):
    """评估范围只增不减：已评估过的 + 清单里已抽取完整的 + 指定的。"""
    return set(done) | (set(listed) & set(extracted)) | set(requested)


def evaluated_ids():
    path = PATHS["evaluation"] / "report_consistency.csv"
    return set(pd.read_csv(path, dtype={"docid": str}).docid) if path.exists() else set()


@app.command()
def evaluate(docid: list[str] = DocIds):
    """F4/F7 一致性评估与行业映射；输出 evaluation/ 下的指标、不一致样本与未映射名称。

    范围 = 已评估过的 + 系列清单里已抽取完整的 + --docid 指定的，不会丢掉以前的结果。
    """
    from .evaluation.consistency import evaluate_report, strategy_consensus
    from .extraction.llm import load_runs
    from .normalize.industry import candidates, load_map

    table = load_map(PATHS["industry_map"])
    version = CONFIG["extraction"]["prompt_version"]
    cfg = CONFIG["consistency"]
    n_expected = n_expected_runs()
    reports, consensus, picks, runs_meta, by_strategy = [], [], [], [], []
    listed = listed_ids()
    scope = evaluation_ids(evaluated_ids(), listed, [d for d in listed if cached_runs(d) >= n_expected],
                           docid or ())
    if not scope:
        raise typer.BadParameter("没有可评估的研报：系列清单里没有抽取完整的，也没有指定 --docid")
    frame = catalog()
    if missing := scope - set(frame.index):
        raise typer.BadParameter(f"研报库里没有这些 docid：{'、'.join(sorted(missing))}")
    for row in frame[frame.index.isin(scope)].itertuples():
        runs = load_runs(PATHS["llm_output"], row.docid, version)
        if not runs:
            continue
        parsed = json.loads((PATHS["parsed_text"] / f"{row.docid}.json").read_text())
        report, agreed, all_picks = evaluate_report(
            row.docid, runs, parsed, row.release_date, table, n_expected, cfg["min_jaccard"],
            cfg["vote_share"],
        )
        reports.append(report | {"broker": row.broker, "release_time": row.release_time,
                                 "release_date": row.release_date,
                                 "title": row.title, "source_url": row.source_url,
                                 "sha256": row.sha256, "prompt_version": version})
        consensus.append(agreed)
        picks.append(all_picks)
        by_strategy.append(strategy_consensus(runs, row.release_date, table, agreed).assign(docid=row.docid))
        runs_meta += [{k: r[k] for k in ["docid", "model_name", "model_version", "run",
                                         "prompt_version", "prompt_sha256", "input_sha256",
                                         "temperature", "finish_reason", "error", "created_at"]}
                      for r in runs]
    out = PATHS["evaluation"]
    out.mkdir(exist_ok=True)
    reports = pd.DataFrame(reports)
    picks = pd.concat(picks, ignore_index=True)
    unmapped = picks[picks.mapping_type == "unmapped"].drop_duplicates("industry_raw")
    unmapped = unmapped.assign(candidates=unmapped.industry_raw.map(
        lambda raw: "、".join(candidates(raw, table))))
    reports.to_csv(out / "report_consistency.csv", index=False)
    reports[~reports.consistent].to_csv(out / "inconsistent_reports.csv", index=False)
    pd.concat(consensus, ignore_index=True).to_csv(out / "consensus_picks.csv", index=False)
    picks.to_csv(out / "run_picks.csv", index=False)
    pd.concat(by_strategy, ignore_index=True).to_csv(out / "strategy_picks.csv", index=False)
    pd.DataFrame(runs_meta).to_csv(out / "llm_runs.csv", index=False)
    unmapped[["docid", "industry_raw", "candidates"]].to_csv(out / "unmapped_names.csv", index=False)
    typer.echo(reports[["docid", "broker", "n_ok", "jaccard", "jaccard_cross_model",
                        "consistent"]].to_string(index=False))
    typer.echo(f"未映射名称 {len(unmapped)} 个，见 {out / 'unmapped_names.csv'}")


@app.command()
def load():
    """F5/F6 把评估产物写入 DuckDB：reports、picks（行业级共识）、strategy_picks（策略级，回测用）、run_picks、llm_runs。"""
    from .storage.db import write

    out = PATHS["evaluation"]
    write(
        PATHS["database"],
        reports=pd.read_csv(out / "report_consistency.csv", dtype={"docid": str}),
        picks=pd.read_csv(out / "consensus_picks.csv", dtype={"docid": str}),
        run_picks=pd.read_csv(out / "run_picks.csv", dtype={"docid": str}),
        llm_runs=pd.read_csv(out / "llm_runs.csv", dtype={"docid": str}),
        strategy_picks=pd.read_csv(out / "strategy_picks.csv", dtype={"docid": str, "instrument_code": str}),
    )
    typer.echo(f"已写入 {PATHS['database']}")


@app.command()
def describe(
    k: int = typer.Option(CONFIG["analysis"]["top_k"]),
    consistent_only: bool = typer.Option(True, help="只用一致性通过的研报"),
):
    """F8 券商统计描述：频次、行业偏好、HHI、相邻月 top-k 换手率。"""
    from .analysis.describe import describe as run
    from .storage.db import read

    flag = "WHERE consistent AND is_rotation_share >= 0.5" if consistent_only else ""
    reports = read(PATHS["database"], f"SELECT * FROM reports {flag}")
    picks = read(PATHS["database"], "SELECT * FROM picks")
    summary, preference = run(reports, picks[picks.docid.isin(reports.docid)], k)
    out = PATHS["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "broker_summary.csv")
    preference.to_csv(out / "broker_industry_preference.csv")
    typer.echo(summary.to_string())


def date_range(start, end, market=None):
    """回测与因子的默认区间：库内最早外发日 → 最近一个有行情的交易日。"""
    from .backtest.market import Market
    from .storage.db import read

    first = start or read(PATHS["database"], "SELECT min(release_date) AS d FROM reports").d[0]
    last = end or (market or Market()).last_day()
    return pd.Timestamp(first).normalize(), pd.Timestamp(last)


@app.command()
def backtest(
    start: str = typer.Option(None, help="信号起始外发日期，也是净值起始日；默认库内最早一篇"),
    end: str = typer.Option(None, help="信号截止外发日期，也是净值最后交易日；默认最近一个有行情的交易日"),
):
    """F12–F14 按策略回测、券商等权组合与共识 top-k；行情取自 Tushare，需要 `--extra backtest`。"""
    from .backtest.run import run

    results = run(*date_range(start, end))
    table = results["backtest_metrics"]
    typer.echo(table[table.level.isin(["combo", "benchmark", "consensus"])].round(4).to_string())


@app.command()
def factors(
    start: str = typer.Option(None, help="暴露的起始交易日；默认库内最早一篇的外发日"),
    end: str = typer.Option(None, help="暴露的截止交易日；默认最近一个有行情的交易日"),
):
    """F10 轻量版 Barra 风格因子：拉取个股数据（首次约 20 分钟，可断点续拉），输出申万/中信行业指数的因子暴露。"""
    import pandas as pd

    from .analysis.factors import industry_exposures
    from .backtest.market import Market

    market = Market()
    first, last = date_range(start, end, market)
    calendar = market.calendar(first - pd.Timedelta(days=420), last)
    panel = market.stocks(calendar)
    index = market.market_index(calendar)
    panel = panel.assign(trade_date=pd.to_datetime(panel.trade_date))
    index = index.assign(trade_date=pd.to_datetime(index.trade_date))
    exposure = industry_exposures(panel, index, market.members(), calendar[(calendar >= first) & (calendar <= last)])
    PATHS["factors"].parent.mkdir(parents=True, exist_ok=True)
    exposure.to_parquet(PATHS["factors"])
    typer.echo(f"{len(exposure)} 行（{exposure.index.get_level_values('index_code').nunique()} 个行业指数 × "
               f"{exposure.index.get_level_values('date').nunique()} 天）")


@app.command()
def process(
    execute: bool = typer.Option(False, "--execute", help="实际调用付费 API 抽取新研报；默认只解析并估算"),
    workers: int = typer.Option(4, min=1, help="并发抽取的研报数"),
):
    """处理系列清单里已下载、还没进结果的研报：解析 → 抽取 → 评估 → 入库 → 因子 → 回测 → 看板导出。

    需要 `uv run --extra backtest --extra viz rotation process`；研报需自行放入 data/raw_pdf/（本仓库不含获取工具）。
    """
    if missing := [m for m in ("tushare", "matplotlib") if importlib.util.find_spec(m) is None]:
        raise typer.BadParameter(f"缺少 {'、'.join(missing)}，请加 --extra backtest --extra viz 运行")
    library = set(catalog().index)
    pending = sorted((listed_ids() & library) - evaluated_ids())
    requests = sum(max(n_expected_runs() - cached_runs(d), 0) for d in pending)
    typer.echo(f"新研报 {len(pending)} 篇，需付费请求 {requests} 次")
    if pending:
        parse(docid=pending, latest=0)
    if requests:
        options = dict(docid=pending, latest=0, models=list(CONFIG["extraction"]["models"]),
                       runs=CONFIG["extraction"]["runs_per_model"],
                       prompt_version=CONFIG["extraction"]["prompt_version"], thinking=False, workers=workers)
        extract(**options, execute=execute)
        if not execute:
            typer.echo("以上只是估算，未调用 API。确认后加 --execute。")
            return
        if short := [d for d in pending if cached_runs(d) < n_expected_runs()]:
            typer.echo(f"{len(short)} 篇抽取不完整，重跑本命令即可补齐：{'、'.join(short)}")
            raise typer.Exit(1)
    evaluate(docid=None)
    load()
    factors(start=None, end=None)
    backtest(start=None, end=None)
    subprocess.run([sys.executable, "scripts/export_dashboard.py"], check=True)
