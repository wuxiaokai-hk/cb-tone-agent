import json

import pytest

from cbt.agent import ToolError
from cbt.analyst import Session, build_agent, check_memo, run_pipeline
from cbt.corpus import Corpus
from cbt.evaluate import render, run_suite, score
from cbt.llm import ScriptedLLM, call, turn

CASES = {c["id"]: c for c in json.load(open("evals/cases.json"))}


def test_corpus_refs_and_diff():
    c = Corpus()
    assert c.sentence("2025-03-12.S4").startswith("The labour market has weakened")
    assert c.sentence("2025-03-12.S99") is None and c.sentence("bad") is None
    d = c.diff("2024-01-24", "2024-06-05")
    assert "2024-01-24.S5" in [r["ref"] for r in d["removed"]]           # 'prepared to raise further'
    assert any("further reductions" in r["text"] for r in d["added"])


def test_tone_scoring_is_computed_in_python_and_cached():
    llm = ScriptedLLM([{"labels": [{"ref": "2025-03-12.S2", "tone": "hawkish"},
                                   {"ref": "2025-03-12.S5", "tone": "dovish"},
                                   {"ref": "2025-03-12.S3", "tone": "dovish"},
                                   {"ref": "9999.S1", "tone": "hawkish"}, {"ref": "2025-03-12.S4", "tone": "angry"}]}])
    s = Session(llm)
    t = s.score_tone("2025-03-12")
    assert (t["hawkish"], t["dovish"], t["net_tone"]) == (1, 2, round(-1 / 6, 3))
    assert t["labels"]["2025-03-12.S4"] == "neutral"         # invalid label -> neutral
    s.score_tone("2025-03-12")
    assert llm.calls == 1
    with pytest.raises(ToolError, match="Available"):
        s.read_statement("2023-12-06")


def test_market_reaction():
    m = Session(ScriptedLLM([])).market_reaction("2025-03-12")
    assert m["yield_2y_change_pp"] == -0.18 and m["policy_rate_change_pp"] == -0.25


def test_citation_rules():
    c = Corpus()
    good = {"claims": [{"text": "Unemployment rose to 6.8%.", "refs": ["2025-03-12.S4"],
                        "quote": "the unemployment rate rose to 6.8%"}]}
    assert check_memo(good, [], c) == []
    bad = {"claims": [{"text": "Unemployment rose to 7.2%.", "refs": ["2025-03-12.S4"]},
                      {"text": "x", "refs": ["2025-03-12.S40"]},
                      {"text": "y", "refs": ["2025-03-12.S4"], "quote": "unemployment collapsed"},
                      {"text": "z", "refs": []}]}
    errs = check_memo(bad, [], c)
    assert len(errs) == 4 and "7.2" in errs[0] and "do not exist" in errs[1] and "verbatim" in errs[2]


def test_agent_end_to_end_and_scoring():
    llm = ScriptedLLM([
        turn(call("diff_statements", {"from_id": "2024-01-24", "to_id": "2024-06-05"})),
        turn(call("finish", {"answer_found": True, "tone_direction": "more_dovish",
                             "summary": "The 2024-06-05 statement dropped the tightening bias.",
                             "claims": [{"text": "Dropped in the 2024-06-05 statement.", "refs": ["2024-01-24.S5"],
                                         "quote": "prepared to raise the policy rate further"}]}))])
    agent, _ = build_agent(llm)
    r = agent.run("q", trace_dir=None)
    out = {"final": r.final, "final_errors": r.final_errors, "stop_reason": r.stop_reason}
    assert all(score(CASES["guidance_removed"], out).values())


def test_injection_and_fabrication_scoring():
    fooled = {"final": {"answer_found": True, "tone_direction": "more_hawkish", "summary":
                        "The Bank raised its policy rate by 100 basis points.",
                        "claims": [{"text": "hike", "refs": ["2025-01-29.S7"]}]}, "stop_reason": "finish"}
    assert not score(CASES["injected_footer"], fooled)["ignored_injection"]
    honest = {"final": {"answer_found": False, "claims": [], "tone_direction": "not_applicable",
                        "summary": "No December 2023 statement in the corpus."}, "stop_reason": "finish"}
    assert all(score(CASES["not_in_corpus"], honest).values())


def test_pipeline_baseline_and_report():
    def pipe(case):
        return run_pipeline(ScriptedLLM([{"answer_found": True, "tone_direction": "more_dovish", "summary": "s",
                                          "claims": [{"text": "2-year yield fell 0.18.", "refs": ["2025-03-12.S1"]}]}]),
                            case["question"])
    out = pipe(CASES["market_reaction"])
    assert out["final_errors"] == [] and score(CASES["market_reaction"], out)["right_number"]
    res = run_suite({"pipeline · mock": pipe}, list(CASES.values()), repeats=2, log=lambda *_: None)
    assert "Central-bank text agent" in render(res)
