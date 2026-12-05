import re
from pathlib import Path

import pandas as pd
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).parents[1] / "demo"
CHINESE = re.compile(r"[一-鿿]")


def run(lang):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.query_params["lang"] = lang
    return app.run()


def shown(app):
    texts = [e.value for e in [*app.title, *app.caption]] + [m.label for m in app.metric]
    texts += [tab.label for tab in app.tabs]
    for table in app.dataframe:
        frame = table.value
        texts += [str(x) for x in [*frame.columns, frame.index.name, *frame.to_numpy().ravel()]]
    return texts


def test_english_has_no_chinese():
    app = run("en")
    assert not app.exception
    assert [text for text in shown(app) if CHINESE.search(text)] == []
    industries = pd.read_csv(ROOT / "data" / "industry_picks.csv").industry.unique()
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert [name for name in industries if f'"{name}": "' not in source] == []


def test_switch_to_chinese():
    app = run("en")
    app.radio(key="lang").set_value("zh").run()
    assert not app.exception
    assert app.title[0].value == "券商行业轮动研报追踪（展示版）"
