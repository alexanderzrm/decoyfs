import importlib.util

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

GUI_PATH = importlib.util.find_spec("decoyfs.app.gui").origin


def _csv_bytes(n=150, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"sig": y * 1.5 + rng.normal(size=n), "n1": rng.normal(size=n), "n2": rng.normal(size=n),
                       "n3": rng.normal(size=n), "outcome": np.where(y == 1, "case", "control")})
    return df.to_csv(index=False).encode()


def _app(raw):
    src = open(GUI_PATH, encoding="utf-8").read()
    prelude = ("import streamlit as st\nimport io as _io\nclass _Up(_io.BytesIO):\n    name = 'demo.csv'\n"
               "    def getvalue(self):\n        return RAW\nst.file_uploader = lambda *a, **k: _Up(RAW)\n")
    src = src.replace("import streamlit as st\n", prelude, 1)
    assert "_Up" in src
    return AppTest.from_string(src.replace("from __future__ import annotations\n", f"from __future__ import annotations\nRAW = {raw!r}\n", 1),
                               default_timeout=180)


def test_gui_runs_with_two_classifiers_and_shows_results():
    at = _app(_csv_bytes()).run()
    assert not at.exception, at.exception
    for k in ("ck_ranker_mi", "ck_ranker_relieff", "ck_ranker_rf", "ck_ranker_xgb_gain", "ck_ranker_l1lr", "ck_model_xgb"):
        at.checkbox(key=k).set_value(False)
    at.checkbox(key="ck_model_knn").set_value(True)
    at.checkbox(key="ck_comparator_fixed_k").set_value(False)
    at.checkbox(key="ck_comparator_cv_k").set_value(False)
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Run analysis").click()
    at.run()
    assert not at.exception, at.exception
    res = at.session_state["res"]
    assert set(res.summary.model) == {"logreg", "knn"}
    for section in ("Performance", "Curves and errors", "Features", "Tables", "Methods text"):
        at.session_state["section"] = section
        at.run()
        assert not at.exception, (section, at.exception)
