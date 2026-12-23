"""Command line.

    python -m cbt ask "Did the tone get more dovish between the last two statements?"
    python -m cbt eval --repeats 3                 # agent vs one-shot pipeline -> eval_report.md
    python -m cbt add URL --date 2025-04-16        # save a real statement page into data/statements/
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .analyst import build_agent, run_pipeline
from .corpus import fetch_statement
from .evaluate import render, run_suite, save
from .llm import DEFAULT_MODEL, GroqLLM, load_dotenv


def note_md(final: dict, corpus, errors) -> str:
    L = ["# Note", "", final.get("summary", ""), "", f"**Tone direction:** {final.get('tone_direction', '-')}", ""]
    for c in final.get("claims", []):
        L.append(f"- {c.get('text', '')}")
        if c.get("quote"):
            L.append(f"  > {c['quote']}")
        for r in c.get("refs", []):
            L.append(f"  - `{r}`: {corpus.sentence(r) or '(missing)'}")
    if errors:
        L += ["", "**Citation check failed:**"] + [f"- {e}" for e in errors]
    return "\n".join(L) + "\n"


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m cbt")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--model", default=DEFAULT_MODEL)
    e = sub.add_parser("eval"); e.add_argument("--repeats", type=int, default=3)
    e.add_argument("--models", nargs="+", default=[os.getenv("GROQ_MODEL", DEFAULT_MODEL)])
    e.add_argument("--systems", nargs="+", default=["agent", "pipeline"], choices=["agent", "pipeline"])
    e.add_argument("--only", nargs="*")
    d = sub.add_parser("add"); d.add_argument("url"); d.add_argument("--date", required=True)
    args = p.parse_args()

    if args.cmd == "add":
        print(f"saved {fetch_statement(args.url, args.date)}. Check the text, and move the fictional "
              "examples out of data/statements/ if you want to analyze real statements only.")
        return 0
    if args.cmd == "ask":
        agent, session = build_agent(GroqLLM(args.model))
        r = agent.run(args.question)
        for s in r.steps:
            print(f"  [{'ok ' if s.ok else 'ERR'}] {s.tool}({s.arguments[:80]})")
        Path("note.md").write_text(note_md(r.final, session.c, r.final_errors))
        print(f"\nstop={r.stop_reason} tokens={r.tokens}\nnote: note.md   trace: runs/{r.run_id}.json")
        return 0

    cases = json.loads(Path("evals/cases.json").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    systems = {}
    for m in args.models:
        llm = GroqLLM(m)
        if "agent" in args.systems:
            def run_agent(case, llm=llm):
                agent, _ = build_agent(llm)
                r = agent.run(case["question"])
                return {"final": r.final, "final_errors": r.final_errors, "stop_reason": r.stop_reason,
                        "tokens": r.tokens, "llm_calls": r.llm_calls, "seconds": r.seconds}
            systems[f"agent · {m}"] = run_agent
        if "pipeline" in args.systems:
            systems[f"pipeline · {m}"] = lambda case, llm=llm: run_pipeline(llm, case["question"])
    res = run_suite(systems, cases, repeats=args.repeats)
    path = save(res)
    Path("eval_report.md").write_text(render(res))
    print(f"\nresults: {path}\nreport:  eval_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
