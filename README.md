# Broker Sector-Rotation Report Tracker

English | [中文](README.zh.md)

Turns Chinese brokers' weekly and monthly sector-rotation reports into structured recommendations, then backtests and compares the brokers' views.

## Demo dashboard

```bash
uv run --extra dashboard streamlit run demo/app.py
```

It reads only the aggregated results in `demo/data/`, so no API keys are needed. Switch between English and Chinese at the top of the page (or append `?lang=zh` to the URL).

## Pipeline

![Pipeline: source reports, parsing, LLM extraction, evaluation, sector mapping, storage, analysis and dashboard](docs/pipeline.svg)

- **Extraction reliability:** each report is extracted 6 times; agreement is measured by the Jaccard index of the recommended sector sets, and a recommendation needs at least 3 votes.
- **Sector mapping:** ETFs and indices are assigned to Shenwan (SW) level-1 sectors by their constituents. If the largest sector is below 35%, the instrument counts as broad-market and carries no sector view.
- **Backtest:** buy at the open of the first trading day after publication; hold weekly signals 7 days and monthly signals one month. Benchmark: CSI 800 Total Return.
- **Per-period excess:** each signal is compared with the benchmark over the same holding period; the 95% interval comes from resampling by purchase week.

## Results (demo sample)

8 brokers, 213 reports, 313 signal periods: mean excess per period -0.07%, win rate 52.4%, 95% interval -0.61% to 0.47%.
**The interval contains 0, so the data does not show that these recommendations beat the benchmark.**

Broker selection: among brokers with a complete report series and at least one sector signal, the 8 with the most reports (ties broken by number of signal periods). Performance played no part.

## Limitations

- Only about 7 months of data; trading costs are not included.
- Index and ETF constituents are current ones, not as of each report date.
- LLM extraction results have not been spot-checked by hand; prices are unavailable for some recommended instruments.

## Repository layout

| Path | Contents |
|---|---|
| `src/sector_rotation/` | Parsing, extraction, evaluation, mapping, backtest, dashboard |
| `demo/` | Demo dashboard and aggregated data |
| `tests/` | Offline tests: `uv run --extra dashboard --extra backtest pytest -q` |

Code comments, prompts and the full (non-demo) dashboard are in Chinese.

This repository does **not** include source reports, per-report extraction results, market data or any report acquisition tool. To run the full pipeline, supply your own reports as `data/raw_pdf/pdfs/{docid}.pdf` together with `data/raw_pdf/catalog.json`:

```json
{"reports": {"1": {"docid": "1", "title": "title", "broker": "broker name", "status": "downloaded",
                   "source_url": "", "list_datetime_raw": "2026年11月01日 09:00", "sha256": ""}}}
```

Series information is read from `data/crawl_runs/candidates.csv` (columns `source_report_id`, `系列名`), and API keys from `.env` (see `.env.example`). Then run `rotation parse / extract / evaluate --docid ... / load / factors / backtest`.

For research and engineering demonstration only; not investment advice.

## License

The code is released under the [MIT License](LICENSE). The license does not cover the aggregated results in `demo/data/`, which are derived from third-party reports and market data.
