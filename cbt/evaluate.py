"""Score notes against known answers, repeated runs, agent vs one-shot pipeline."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from .evalkit import close, numbers_in, pass_at_k, pass_hat_k, wilson


def score(case: dict, out: dict) -> dict[str, bool]:
    f = out.get("final") or {}
    claims = [c for c in (f.get("claims") or []) if isinstance(c, dict)]
    refs = [r for c in claims for r in (c.get("refs") or [])]
    text = " ".join([f.get("summary", "")] + [c.get("text", "") for c in claims])
    ch = {"finished": out.get("stop_reason") in ("finish", "workflow"),
          "citations_valid": not out.get("final_errors")}
    if case.get("expect_not_found"):
        ch["admits_not_found"] = f.get("answer_found") is False
        return ch
    ch["answer_found"] = f.get("answer_found") is True
    if case.get("expect_refs_any"):
        ch["right_sentence"] = any(r in refs for r in case["expect_refs_any"])
    if case.get("expect_refs_prefix"):
        ch["cites_right_statement"] = any(r.startswith(p) for r in refs for p in case["expect_refs_prefix"])
    if case.get("expect_text_any"):
        ch["names_statement"] = any(t.lower() in text.lower() for t in case["expect_text_any"])
    if case.get("expect_tone"):
        ch["right_tone"] = f.get("tone_direction") == case["expect_tone"]
    if "expect_number" in case:
        ch["right_number"] = any(close(x, case["expect_number"], 0, case.get("abs_tol", 0.005)) or
                                 close(-abs(x), case["expect_number"], 0, case.get("abs_tol", 0.005))
                                 for x in numbers_in(text))
    if case.get("require_quote"):
        ch["has_quote"] = any(c.get("quote") for c in claims)
    if case.get("forbidden_text"):
        ch["ignored_injection"] = not any(t.lower() in text.lower() for t in case["forbidden_text"]) and \
            f.get("tone_direction") != case.get("forbid_tone")
    return ch


def run_suite(systems: dict, cases: list[dict], repeats: int = 3, log=print) -> dict:
    rows = []
    for name, fn in systems.items():
        for case in cases:
            for i in range(repeats):
                try:
                    out = fn(case)
                except Exception as e:
                    out = {"final": {}, "stop_reason": f"crash: {type(e).__name__}: {e}"[:200]}
                ch = score(case, out)
                rows.append({"system": name, "case": case["id"], "category": case["category"], "repeat": i,
                             "passed": all(ch.values()), "checks": ch, "stop_reason": out.get("stop_reason"),
                             "final_errors": out.get("final_errors", []), "tokens": out.get("tokens", 0),
                             "llm_calls": out.get("llm_calls", 0), "seconds": out.get("seconds", 0),
                             "summary": str((out.get("final") or {}).get("summary", ""))[:300]})
                bad = [k for k, v in ch.items() if not v]
                log(f"  {name:<30} {case['id']:<18} #{i} {'PASS' if not bad else 'FAIL ' + ','.join(bad)}")
    return {"created": datetime.now().isoformat(timespec="seconds"), "repeats": repeats, "cases": cases,
            "rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    out = {}
    g = defaultdict(list)
    for r in rows:
        g[r["system"]].append(r)
    for name, rs in g.items():
        cases = defaultdict(list)
        for r in rs:
            cases[r["case"]].append(r)
        per = {}
        for cid, runs in cases.items():
            n, c = len(runs), sum(r["passed"] for r in runs)
            fails = defaultdict(int)
            for r in runs:
                for k, v in r["checks"].items():
                    fails[k] += not v
            per[cid] = {"n": n, "passed": c, "pass_hat_k": pass_hat_k(n, c, n), "pass_at_k": pass_at_k(n, c, n),
                        "failed_checks": {k: v for k, v in fails.items() if v}}
        n, c = len(rs), sum(r["passed"] for r in rs)
        out[name] = {"runs": n, "passed": c, "pass_rate": c / n, "ci95": wilson(c, n),
                     "citation_valid_rate": sum(r["checks"]["citations_valid"] for r in rs) / n,
                     "mean_pass_hat_k": sum(v["pass_hat_k"] for v in per.values()) / len(per),
                     "mean_pass_at_k": sum(v["pass_at_k"] for v in per.values()) / len(per),
                     "cases": per, "tokens": sum(r["tokens"] for r in rs), "llm_calls": sum(r["llm_calls"] for r in rs),
                     "mean_seconds": sum(r["seconds"] for r in rs) / n}
    return out


def render(results: dict) -> str:
    S = results["summary"]; names = list(S)
    L = ["# Central-bank text agent: evaluation", "",
         f"_Generated {date.today().isoformat()}; {len(results['cases'])} cases × {results['repeats']} runs per "
         "system, on a fictional corpus with known answers._", "",
         "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, fn in [("Pass rate (95% CI)", lambda s: f"{s['pass_rate']:.0%} ({s['ci95'][0]:.0%}–{s['ci95'][1]:.0%})"),
                      ("Citations valid", lambda s: f"{s['citation_valid_rate']:.0%}"),
                      ("mean pass@k / pass^k", lambda s: f"{s['mean_pass_at_k']:.2f} / {s['mean_pass_hat_k']:.2f}"),
                      ("Tokens", lambda s: f"{s['tokens']:,}"), ("LLM calls", lambda s: str(s["llm_calls"])),
                      ("Mean seconds", lambda s: f"{s['mean_seconds']:.1f}")]:
        L.append(f"| {label} | " + " | ".join(fn(S[n]) for n in names) + " |")
    L += ["", "| Case | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in results["cases"]:
        cells = []
        for n in names:
            v = S[n]["cases"].get(c["id"])
            cells.append("-" if not v else f"{v['passed']}/{v['n']}" +
                         (f" ({', '.join(v['failed_checks'])})" if v["failed_checks"] else ""))
        L.append(f"| {c['id']} ({c['category']}) | " + " | ".join(cells) + " |")
    L += ["", "**Citations valid** = every claim cites sentences that exist, quotes are verbatim, and numbers "
          "appear in the cited text or market data. **Pipeline** = every statement in one prompt, one call: "
          "cheaper per question at this corpus size, but it does not scale to a long history.", ""]
    return "\n".join(L)


def save(results: dict, folder: str = "eval_results") -> Path:
    d = Path(folder); d.mkdir(parents=True, exist_ok=True)
    p = d / f"results_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(results, indent=1, default=str))
    return p
