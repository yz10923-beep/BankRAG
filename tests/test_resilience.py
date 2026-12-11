"""Offline tests: transient API errors are retried; a question that still fails is recorded
as an infra error and excluded from scores, and the run carries on."""

import dataclasses
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from bankrag import evaluate, llm


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    return cls("busy", response=httpx.Response(code, request=req), body=None)


class FakeClient:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        msg = SimpleNamespace(content="ok")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    return slept


def test_busy_503_is_retried_then_succeeds(monkeypatch, no_sleep):
    client = FakeClient([_status_error(openai.InternalServerError, 503),
                         _status_error(openai.RateLimitError, 429)])
    monkeypatch.setattr(llm, "_deepseek", lambda: client)
    before = llm.USAGE.retries
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert client.calls == 3 and llm.USAGE.retries - before == 2
    assert len(no_sleep) == 2 and no_sleep[0] < no_sleep[1]          # backoff grows


def test_bad_request_is_not_retried(monkeypatch, no_sleep):
    client = FakeClient([_status_error(openai.BadRequestError, 400)])
    monkeypatch.setattr(llm, "_deepseek", lambda: client)
    with pytest.raises(openai.BadRequestError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert client.calls == 1 and no_sleep == []


def test_gives_up_after_max_attempts(monkeypatch, no_sleep):
    client = FakeClient([_status_error(openai.InternalServerError, 503)] * llm.MAX_ATTEMPTS)
    monkeypatch.setattr(llm, "_deepseek", lambda: client)
    with pytest.raises(openai.InternalServerError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert client.calls == llm.MAX_ATTEMPTS


def test_eval_excludes_a_question_that_keeps_failing(monkeypatch, tmp_path):
    from bankrag import pipeline

    class FakeRetriever:
        def __init__(self, chunker):
            self.chunks = []

    def fake_linear(retriever, question, history=None, k=5):
        if "坏" in question:
            raise _status_error(openai.InternalServerError, 503)
        return {"answer": "净利润为100 [1]", "refused": False, "context": "[1] 净利润 100",
                "seen": [("b", 1, 1)], "lookups": 1, "rounds": 1, "trace": []}

    qs = [evaluate.Question("q-ok", "好问题", "100", [{"doc": "b", "page": 1}]),
          evaluate.Question("q-bad", "坏问题", "100", [{"doc": "b", "page": 1}])]
    monkeypatch.setattr(evaluate, "Retriever", FakeRetriever)
    monkeypatch.setattr(evaluate, "load_questions", lambda path, split: qs)
    monkeypatch.setattr(pipeline, "run_linear", fake_linear)
    monkeypatch.setattr(evaluate, "judge_correct", lambda q, text: True)
    monkeypatch.setattr(evaluate, "judge_faithful", lambda ctx, text: {"supported": True})
    monkeypatch.setattr(evaluate.llm, "embed", lambda texts, is_query=False: None)
    monkeypatch.setattr(evaluate, "SETTINGS", dataclasses.replace(evaluate.SETTINGS, runs_dir=tmp_path))

    report = evaluate.eval_answers("section", "dev", pipeline="linear")
    assert "1 question(s) failed on API errors and are EXCLUDED" in report and "q-bad" in report
    assert "| ALL | 1 |" in report                                     # only q-ok is scored
    rows = [json.loads(l) for l in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert {r["id"] for r in rows} == {"q-ok", "q-bad"}
    assert "InternalServerError" in next(r for r in rows if r["id"] == "q-bad")["error"]
    assert next(r for r in rows if r["id"] == "q-ok")["evidence_recall"] == 1.0
