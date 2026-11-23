#!/usr/bin/env python3
"""Turn a sweep's JSON files into a comparison table and a recommendation.

Reads results/*.json written by sweep.py and prints, relative to the
`baseline_dp4tp4` run:

  * TTFT at each probed prompt length, with the speedup over baseline
  * QPS at each probed concurrency, with the speedup over baseline
  * which configuration wins for latency and which for throughput, since on
    this node they pull in opposite directions

    python3 -I analyze.py
    python3 -I analyze.py --results-dir /path/to/results --markdown
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from verdict import Report  # noqa: E402

BASELINE = "baseline_dp4tp4"


def load(results_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(path) in ("sweep.json", "analyze.json"):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if "name" in rec:
            out[rec["name"]] = rec
    return out


def ratio(base, cand, higher_is_better):
    if base in (None, 0) or cand in (None, 0):
        return None
    r = (base / cand) if not higher_is_better else (cand / base)
    return round(r, 3)


def fmt(v, suffix="", width=9):
    if v is None:
        return "-".rjust(width)
    return f"{v}{suffix}".rjust(width)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--markdown", action="store_true", help="emit a markdown table")
    args = ap.parse_args()

    rep = Report("analyze", "sweep comparison against the DP4/TP4 baseline")
    runs = load(args.results_dir)
    if not runs:
        rep.check("results_found", None, detail=f"no run JSON under {args.results_dir}")
        return rep.emit(args.results_dir)

    ok = {k: v for k, v in runs.items() if v.get("status") == "ok"}
    for name, rec in runs.items():
        if rec.get("status") != "ok":
            rep.check(f"run.{name}", False, "ok", rec.get("status", "?"),
                      detail=(rec.get("reason", "") or "")[:300])
    rep.check("baseline_present", BASELINE in ok, BASELINE,
              "present" if BASELINE in ok else "missing",
              detail="without the baseline every number below is absolute, not a gain")
    base = ok.get(BASELINE)

    ttft_lengths = sorted({int(k) for r in ok.values() for k in (r.get("ttft") or {})})
    qps_levels = sorted({int(k) for r in ok.values() for k in (r.get("qps") or {})})

    # ---- TTFT ------------------------------------------------------------
    lines = []
    header = f"{'config':<24}" + "".join(f"{('TTFT@' + str(n // 1024) + 'k'):>12}" for n in ttft_lengths)
    if base:
        header += "".join(f"{('x@' + str(n // 1024) + 'k'):>9}" for n in ttft_lengths)
    lines.append(header)
    lines.append("-" * len(header))
    ttft_rows = {}
    for name, rec in sorted(ok.items()):
        row = f"{name:<24}"
        gains = []
        for n in ttft_lengths:
            cur = (rec.get("ttft") or {}).get(str(n), {})
            v = cur.get("ttft_median_s")
            row += fmt(v, "s", 12)
            if base:
                b = (base.get("ttft") or {}).get(str(n), {}).get("ttft_median_s")
                gains.append(ratio(b, v, higher_is_better=False))
        if base:
            row += "".join(fmt(g, "x", 9) for g in gains)
            ttft_rows[name] = [g for g in gains if g is not None]
        lines.append(row)
    print("\n## TTFT (median, lower is better)\n")
    print("\n".join(lines))

    # ---- QPS -------------------------------------------------------------
    lines = []
    header = f"{'config':<24}" + "".join(f"{('QPS@c' + str(c)):>12}" for c in qps_levels)
    if base:
        header += "".join(f"{('x@c' + str(c)):>9}" for c in qps_levels)
    lines.append(header)
    lines.append("-" * len(header))
    qps_rows = {}
    for name, rec in sorted(ok.items()):
        row = f"{name:<24}"
        gains = []
        for c in qps_levels:
            cur = (rec.get("qps") or {}).get(str(c), {})
            v = cur.get("qps")
            row += fmt(v, "", 12)
            if base:
                b = (base.get("qps") or {}).get(str(c), {}).get("qps")
                gains.append(ratio(b, v, higher_is_better=True))
        if base:
            row += "".join(fmt(g, "x", 9) for g in gains)
            qps_rows[name] = [g for g in gains if g is not None]
        lines.append(row)
    print("\n## QPS (completed requests/s, higher is better)\n")
    print("\n".join(lines))

    # ---- recommendation ---------------------------------------------------
    def best(rows, exclude_baseline=True):
        cands = {k: (sum(v) / len(v)) for k, v in rows.items() if v and (k != BASELINE or not exclude_baseline)}
        if not cands:
            return None, None
        k = max(cands, key=cands.get)
        return k, round(cands[k], 3)

    ttft_best, ttft_gain = best(ttft_rows)
    qps_best, qps_gain = best(qps_rows)
    rep.fact("best_for_ttft", f"{ttft_best} ({ttft_gain}x mean)" if ttft_best else "-")
    rep.fact("best_for_qps", f"{qps_best} ({qps_gain}x mean)" if qps_best else "-")

    print("\n## Recommendation\n")
    if ttft_best:
        print(f"  latency   : {ttft_best}   mean {ttft_gain}x faster TTFT than {BASELINE}")
    if qps_best:
        print(f"  throughput: {qps_best}   mean {qps_gain}x higher QPS than {BASELINE}")
    if ttft_best and qps_best and ttft_best != qps_best:
        print("\n  These differ, which is expected: fewer DP ranks put more dies behind a\n"
              "  single request (better TTFT) and fewer independent engines behind the\n"
              "  queue (worse QPS). Pick per workload, or run two deployments.")

    rep.note("TTFT is measured by streaming and timing the first content chunk, so it includes "
             "queueing and scheduling, not just prefill compute.")
    rep.note("Every prompt carries a nonce, so prefix caching cannot inflate these numbers.")
    rep.note("A run missing from the table failed to start; its reason and the last 40 log "
             "lines are in its JSON.")
    return rep.emit(args.results_dir)


if __name__ == "__main__":
    raise SystemExit(main())
