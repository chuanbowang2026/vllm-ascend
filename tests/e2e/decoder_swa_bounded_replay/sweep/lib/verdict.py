"""Shared verdict / exit-code / JSON-output helpers for the stage-0 probes.

Convention (team rule):
  - first line of stdout is the verdict: PASS / FAIL / INCONCLUSIVE
  - exit code 0 = PASS, 1 = FAIL, 2 = INCONCLUSIVE  (2 does NOT count as a pass)

Run scripts with `python3 -I` so this package resolves from the script's own
lib/ directory and nothing is picked up from the CWD.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"

_EXIT = {PASS: 0, FAIL: 1, INCONCLUSIVE: 2}


class Report:
    """Collects named checks, prints a verdict line first, writes JSON."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self.checks: list[dict[str, Any]] = []
        self.facts: dict[str, Any] = {}
        self.notes: list[str] = []
        self._started = time.time()

    # ---- recording -------------------------------------------------------

    def check(
        self,
        key: str,
        ok: bool | None,
        expected: Any = None,
        actual: Any = None,
        detail: str = "",
        critical: bool = False,
    ) -> bool | None:
        """Record one check. ok=None means could not determine (INCONCLUSIVE).

        critical=True marks a check whose failure invalidates downstream design.
        """
        self.checks.append(
            {
                "key": key,
                "ok": ok,
                "expected": expected,
                "actual": actual,
                "detail": detail,
                "critical": critical,
            }
        )
        return ok

    def fact(self, key: str, value: Any) -> None:
        """Record a measured value that is reported, not judged."""
        self.facts[key] = value

    def note(self, text: str) -> None:
        self.notes.append(text)

    # ---- verdict ---------------------------------------------------------

    def verdict(self) -> str:
        if any(c["ok"] is False for c in self.checks):
            return FAIL
        if any(c["ok"] is None for c in self.checks):
            return INCONCLUSIVE
        if not self.checks:
            return INCONCLUSIVE
        return PASS

    def emit(self, results_dir: str | None = None) -> int:
        v = self.verdict()
        print(v)  # MUST be the first line
        print(f"# {self.name}" + (f" — {self.description}" if self.description else ""))

        if self.checks:
            print("\n## checks")
            width = max(len(c["key"]) for c in self.checks)
            for c in self.checks:
                mark = {True: "ok  ", False: "FAIL", None: "????"}[c["ok"]]
                crit = " [CRITICAL]" if c["critical"] and c["ok"] is not True else ""
                print(f"  [{mark}] {c['key']:<{width}}{crit}")
                if c["ok"] is not True or c["detail"]:
                    if c["expected"] is not None:
                        print(f"           expected: {c['expected']}")
                    if c["actual"] is not None:
                        print(f"           actual  : {c['actual']}")
                    if c["detail"]:
                        for line in str(c["detail"]).splitlines():
                            print(f"           {line}")

        if self.facts:
            print("\n## facts")
            width = max(len(k) for k in self.facts)
            for k, val in self.facts.items():
                print(f"  {k:<{width}} = {val}")

        if self.notes:
            print("\n## notes")
            for n in self.notes:
                for line in str(n).splitlines():
                    print(f"  {line}")

        payload = {
            "name": self.name,
            "description": self.description,
            "verdict": v,
            "elapsed_s": round(time.time() - self._started, 3),
            "checks": self.checks,
            "facts": self.facts,
            "notes": self.notes,
        }
        out_dir = results_dir or os.environ.get("PROBE_RESULTS_DIR") or "results"
        try:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"{self.name}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2, default=repr)
            print(f"\n[written] {path}")
        except OSError as exc:  # non-fatal: the verdict still stands
            print(f"\n[warn] could not write JSON: {exc}", file=sys.stderr)

        return _EXIT[v]


def die_inconclusive(name: str, reason: str, results_dir: str | None = None) -> int:
    """Shortcut for 'precondition not met, cannot judge'."""
    rep = Report(name)
    rep.check("precondition", None, detail=reason)
    return rep.emit(results_dir)
