"""Offline checks for the LLM scorer's parsing and caching (no API calls). Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_llm as sl  # noqa: E402


def test_parse_reply_handles_extra_text_and_bad_items():
    text = 'Here you go:\n[{"id": 1, "tone": 5, "guidance": "Raised", "reason": "record quarter"},' \
           ' {"id": 2, "tone": 9}, {"id": 3, "tone": "2", "guidance": "softened"}]\nDone.'
    out = sl.parse_reply(text, 3)
    assert out[0] == {"tone": 5, "guidance": "raised", "reason": "record quarter"}
    assert out[1] is None                       # tone outside 1-5
    assert out[2]["tone"] == 2 and out[2]["guidance"] == "none"


def test_parse_reply_without_json():
    assert sl.parse_reply("sorry", 2) == [None, None]


def test_cache_means_no_second_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sl, "CACHE", tmp_path)
    monkeypatch.setattr(sl, "call_api", lambda texts: calls.append(1) or
                        {"text": '[{"id":1,"tone":4,"guidance":"none","reason":"ok"}]',
                         "usage": {"input_tokens": 1000, "output_tokens": 100}})
    first, fresh1 = sl.score_batch(["Sales grew."])
    second, fresh2 = sl.score_batch(["Sales grew."])
    assert fresh1 and not fresh2 and len(calls) == 1
    assert second["parsed"][0]["tone"] == 4
    assert abs(sl.cost(first["usage"]) - (1000 * 0.10 + 100 * 0.50) / 1e6) < 1e-12


def test_documents_scale_and_change():
    df = pd.DataFrame({"ticker": "X", "sector": "Tech", "accession": ["A1"] * 2 + ["A2"] * 2,
                       "filing_date": ["2021-01-01"] * 2 + ["2021-04-01"] * 2, "period_end": None,
                       "words": [60, 60, 60, 60], "llm_tone": [5, 5, 1, 2],
                       "guidance": ["raised", "none", "lowered", "none"]})
    docs = sl.documents(df).set_index("accession")
    assert docs.loc["A1", "llm_new"] == 1.0
    assert docs.loc["A2", "llm_new"] == -0.75
    assert docs.loc["A2", "llm_new_change"] == -1.75 and docs.loc["A2", "guidance_lowered"]


def test_dropped_connection_is_retried(monkeypatch):
    import requests
    calls = []

    class OK:
        status_code = 200
        def json(self):
            return {"content": [{"type": "text", "text": "[]"}], "usage": {}}

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise requests.ConnectionError("Remote end closed connection without response")
        return OK()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(sl.requests, "post", flaky)
    monkeypatch.setattr(sl.time, "sleep", lambda s: None)
    assert sl.call_api(["x"])["text"] == "[]" and len(calls) == 2
