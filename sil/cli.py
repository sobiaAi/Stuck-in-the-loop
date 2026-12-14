"""
python -m sil analyze CHAT [--goal TEXT] [--conversation N|TITLE] [--out chart.png]
python -m sil list CHAT
python -m sil sample-wildchat SHARD.parquet [--n 60] [--seed 7]
python -m sil evaluate [EVAL_DIR] [--split calibration|test]
python -m sil serve [--port 8765]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .formats import list_conversations, load_any
from .loader import TranscriptError
from .metrics import Config


def _load_config(path: str | None) -> Config:
    if path is None:
        return Config()
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    valid = {f.name for f in dataclasses.fields(Config)}
    unknown = set(raw) - valid
    if unknown:
        raise SystemExit(
            f"Unknown config keys: {sorted(unknown)}; valid keys: {sorted(valid)}"
        )
    return Config(**raw)


def _cmd_list(args) -> int:
    try:
        convs = list_conversations(args.chat)
    except TranscriptError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for c in convs:
        print(f"{c.index:>4}  {c.n_turns:>4} turns  {c.title}")
    return 0


def _goal_embedding(transcript, E, metrics, embed_text):
    if transcript.goal is not None:
        return embed_text(transcript.goal)
    infer_goal = getattr(metrics, "infer_goal", None)
    if infer_goal is not None:
        try:
            return infer_goal(transcript.turns, E)
        except NotImplementedError:
            pass
    return None


def _cmd_analyze(args) -> int:
    try:
        transcript = load_any(args.chat, conversation=args.conversation, goal=args.goal)
    except TranscriptError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    cfg = _load_config(args.config)

    # imported here so bad input fails before the model loads
    from . import metrics
    from .embed import embed_text, embed_turns
    from .viz import render, render_recurrence, summarize

    E = embed_turns(transcript.turns, session_id=transcript.session_id)
    if args.recurrence:
        render_recurrence(transcript, E, args.recurrence)
        print(f"recurrence plot saved to {args.recurrence}")

    from .pushback import find_circling, find_pushback
    from .report import pushback_report

    events = find_pushback(transcript.turns, E)
    circles = find_circling(events)
    print(pushback_report(transcript.turns, events, circles))

    goal_embedding = _goal_embedding(transcript, E, metrics, embed_text)
    if goal_embedding is None:
        # no goal given: drift is measured from the first user message
        first = next(t.text for t in transcript.turns if t.role == "user")
        goal_embedding = embed_text(first)

    novelty_s = metrics.novelty(E, window=cfg.novelty_window)
    drift_s = metrics.drift(E, goal_embedding, alpha=cfg.drift_alpha)
    agreement_s = metrics.agreement_density(transcript.turns, window=cfg.agreement_window)
    flags = metrics.flag_failures(novelty_s, drift_s, agreement_s, cfg)

    render(transcript, novelty_s, drift_s, agreement_s, flags, args.out, events=events, circles=circles)
    if flags:
        print()
        print("other signals (not yet validated on real chats):")
        print(summarize(flags))
    print()
    print(f"chart saved to {args.out}")
    return 0


def _cmd_sample(args) -> int:
    from .wildchat import export_sample, read_candidates

    candidates = read_candidates(
        args.shard, min_user_turns=args.min_user_turns, max_user_turns=args.max_user_turns
    )
    print(f"{len(candidates)} conversations qualify")
    try:
        export_sample(candidates, args.n, args.seed, args.out)
    except (FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"sampled {args.n} into {args.out}/ ({args.n // 2} calibration, "
          f"{args.n - args.n // 2} test, split saved in {args.out}/split.json)")
    return 0


def _cmd_evaluate(args) -> int:
    from .evaluate import evaluate, log_test_run, report

    cfg = _load_config(args.config)
    result = evaluate(args.eval_dir, split=args.split, cfg=cfg)
    if result.n_chats == 0:
        print(f"no labeled chats in the {args.split} half yet", file=sys.stderr)
        return 1
    print(report(result, verbose=args.verbose))
    if args.split == "test":
        n = log_test_run(args.eval_dir, result, cfg)
        print(f"\ntest set evaluated {n} time{'s' if n != 1 else ''} so far "
              f"(logged in {args.eval_dir}/test_log.csv)")
    return 0


def _cmd_serve(args) -> int:
    from .web import serve

    serve(args.port, open_browser=not args.no_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sil",
        description="Analyze a human-AI conversation for failure modes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyze one conversation")
    analyze.add_argument(
        "chat",
        help="sil JSON, ChatGPT/Claude export (conversations.json), or pasted .txt/.md",
    )
    analyze.add_argument("--goal", default=None, help="What the session was trying to achieve")
    analyze.add_argument(
        "--conversation",
        default=None,
        help="Which conversation in an export file: 0-based index or part of its title",
    )
    analyze.add_argument(
        "--out", default="chart.png", help="Output chart path (default: chart.png)"
    )
    analyze.add_argument(
        "--recurrence", default=None, help="Also save a recurrence plot to this path"
    )
    analyze.add_argument(
        "--config", default=None, help="Path to a JSON file overriding Config defaults"
    )

    lst = sub.add_parser("list", help="List the conversations in a file")
    lst.add_argument("chat")

    sample = sub.add_parser("sample-wildchat", help="Draw a labeling sample from a WildChat shard")
    sample.add_argument("shard", help="One WildChat-1M parquet file")
    sample.add_argument("--n", type=int, default=60)
    sample.add_argument("--seed", type=int, default=7)
    sample.add_argument("--out", default="eval")
    sample.add_argument("--min-user-turns", type=int, default=6)
    sample.add_argument("--max-user-turns", type=int, default=20)

    ev = sub.add_parser("evaluate", help="Score the detector against hand labels")
    ev.add_argument("eval_dir", nargs="?", default="eval")
    ev.add_argument("--split", choices=["calibration", "test"], default="calibration")
    ev.add_argument("--config", default=None)
    ev.add_argument("-v", "--verbose", action="store_true", help="Show every chat")

    srv = sub.add_parser("serve", help="Open the local web page")
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--no-browser", action="store_true", help="Don't open a browser tab")

    args = parser.parse_args(argv)
    handlers = {
        "list": _cmd_list,
        "analyze": _cmd_analyze,
        "sample-wildchat": _cmd_sample,
        "evaluate": _cmd_evaluate,
        "serve": _cmd_serve,
    }
    return handlers[args.command](args)
