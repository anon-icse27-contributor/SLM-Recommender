#!/usr/bin/env python3
"""Median and mean wall-clock time per item, per configuration, parsed from the run logs.

The per-item latency is not stored in results/metrics_thesis.json; it is recovered here from the
timestamps that run_all_thesis.sh writes into logs/<config>_thesis_<timestamp>.log. Use the
numbers to fill the Time/item column of the paper results table.

Usage:
    python3 scripts/timing_from_logs.py [TIMESTAMP]

With no argument the latest log per configuration is used. With a run timestamp such as
20260605T142339 the logs of that specific run are used. The first item is skipped because its
elapsed time includes the one-off model load.
"""

from __future__ import annotations

import glob
import re
import statistics as st
import sys

CONFIGS = ["single", "single_hq", "finetuned", "round_robin", "game_debate", "game_market"]
_TS = re.compile(r"^(\d\d):(\d\d):(\d\d)")
_ITEM = re.compile(r"\[\s*\d+\s*/\s*\d+\]")


def item_times(path: str) -> list[int]:
    secs: list[int] = []
    for line in open(path, errors="replace"):
        m = _TS.match(line)
        if m and _ITEM.search(line):
            h, mi, s = map(int, m.groups())
            secs.append(h * 3600 + mi * 60 + s)
    # gaps between consecutive item completions, midnight-wrapped and outliers dropped
    gaps = []
    for a, b in zip(secs, secs[1:]):
        g = b - a
        if g < 0:
            g += 24 * 3600
        if 0 <= g < 600:
            gaps.append(g)
    return gaps


def latest_log(cfg: str, ts: str | None) -> str | None:
    pat = f"logs/{cfg}_thesis_{ts}.log" if ts else f"logs/{cfg}_thesis_*.log"
    cands = sorted(glob.glob(pat))
    return cands[-1] if cands else None


def main() -> int:
    ts = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"{'config':14s} {'items':>6s} {'median s/item':>14s} {'mean s/item':>12s}  log")
    for cfg in CONFIGS:
        lg = latest_log(cfg, ts)
        if not lg:
            print(f"{cfg:14s} {'-':>6s} {'-':>14s} {'-':>12s}  (no log)")
            continue
        gaps = item_times(lg)
        if not gaps:
            print(f"{cfg:14s} {'-':>6s} {'-':>14s} {'-':>12s}  {lg} (no timestamped items)")
            continue
        print(f"{cfg:14s} {len(gaps)+1:>6d} {st.median(gaps):>14.1f} {st.mean(gaps):>12.1f}  {lg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
