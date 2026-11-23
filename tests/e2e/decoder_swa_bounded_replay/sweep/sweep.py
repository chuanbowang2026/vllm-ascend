#!/usr/bin/env python3
"""Automated TTFT / QPS sweep for DeepSeek-V4.1-Flash on one A3 node.

Launches one service per configuration, measures time-to-first-token and
sustained throughput, tears it down, moves to the next, and writes one JSON per
run plus a combined table. Nothing has to be interpreted while it runs.

Why a sweep rather than a single optimisation: profiling on this node measured
prefill wall-clock as roughly 66% wait, 21% communication, 12% compute, at an
MFU of 11-16%. With compute that small a share, the parallel topology and the
scheduler decide the result far more than any kernel change -- a single request
under DP4/TP4 occupies 4 of 16 dies while the other 12 dummy-step through the
expert-parallel collectives. That is a configuration question, and it is
answered by measuring, not by reasoning.

    python3 -I sweep.py --model /path/to/weights                  # the default matrix
    python3 -I sweep.py --model ... --only topology               # topology only
    python3 -I sweep.py --model ... --list                        # show the matrix, run nothing
    python3 -I sweep.py --model ... --resume                      # skip runs already on disk

Each run writes results/<name>.json. Re-running with --resume picks up where a
killed sweep stopped; nothing is recomputed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from verdict import Report  # noqa: E402

# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------
# Each entry is (name, group, dp, tp, extra_additional_config, extra_cli).
# `group` lets --only run a slice. Order matters: the baseline runs first so a
# truncated sweep still has something to compare against.

BASE_ADDITIONAL = {
    "enable_cpu_binding": True,
    "enable_fused_mc2": 1,
    "enable_dsa_cp": True,
    "enable_flashcomm1": True,
    "enable_shared_expert_dp": True,
}

MATRIX = [
    # name                 group        dp  tp  devices            additional overrides           extra CLI
    ("baseline_dp4tp4",    "baseline",   4,  4, None, {},                                          []),

    # --- replica count: the diagnosed root cause --------------------------
    # 16-rank alignment showed TP ranks inside one replica stall together, so
    # they are not waiting on each other: a busy replica waits for the other
    # DP replicas to reach the Engram-hash expert-parallel convergence point,
    # and an idle replica dummy-steps to get there. Fewer replicas means fewer
    # peers to wait for. TP stays at 4 so the Engram head shard stays legal
    # (24 hash columns over 4 shards), and these runs deliberately use FEWER
    # dies -- if latency improves anyway, waiting dominates compute and there
    # is no other explanation.
    ("replica_dp2tp4",     "replica",    2,  4, "0,1,2,3,4,5,6,7", {},                             []),
    ("replica_dp1tp4",     "replica",    1,  4, "0,1,2,3",         {},                             []),

    # --- topology: more dies behind one request ---------------------------
    # DP2/TP8 is legal only with dp_shared_memory, which collapses the Engram
    # shard count to tp_size (8), and 24 % 8 == 0. Without it the shard count
    # is tp*dp = 16 and startup fails on the head-divisibility check.
    # DP1/TP16 is doubly blocked -- platform.py restricts Engram to TP in
    # {1,2,4,8}, and 24 % 16 != 0 regardless -- so it is not in the matrix.
    ("topo_dp2tp8",        "topology",   2,  8, None, {},                                          []),

    # --- scheduler: DP straggler bubbles ----------------------------------
    # The mechanism aimed squarely at the measured root cause: all-gather each
    # rank's running count once per engine step and stop admitting when any
    # rank is at capacity. Legal here because there is no kv_transfer_config.
    ("sched_balance",      "scheduler",  4,  4, None, {},   ["--additional-config-scheduler-balance"]),
    ("sched_balance_dp2",  "scheduler",  2,  4, "0,1,2,3,4,5,6,7", {},
                                                            ["--additional-config-scheduler-balance"]),

    # --- communication ----------------------------------------------------
    ("comm_no_dsacp",      "comm",       4,  4, None, {"enable_dsa_cp": False},                    []),
    ("comm_mc2_0_overlap", "comm",       4,  4, None,
        {"enable_fused_mc2": 0, "multistream_overlap_shared_expert": True},                        []),

    # --- batching ---------------------------------------------------------
    ("batch_16k",          "batch",      4,  4, None, {},  ["--max-num-batched-tokens", "16384"]),
    ("batch_seqs64",       "batch",      4,  4, None, {},  ["--max-num-seqs", "64"]),
]

# Prompt lengths for the TTFT probe, and the concurrency for the QPS probe.
TTFT_LENGTHS = [2048, 32768, 131072]
QPS_CONCURRENCY = [4, 16]
QPS_PROMPT_TOKENS = 4096
QPS_OUTPUT_TOKENS = 64


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _post(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(port, proc, timeout_s):
    """Block until /v1/models answers, the process dies, or the timeout."""
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False, f"process exited with code {proc.returncode} before becoming ready"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                json.loads(r.read().decode())
            return True, ""
        except Exception:
            time.sleep(5)
    return False, f"not ready after {timeout_s}s"


def make_prompt(approx_tokens):
    """Unique every call: a repeated prompt would be served from the prefix
    cache and report a throughput that no real workload can reach."""
    chunk = "the quick brown fox jumps over the lazy dog and then rests a while . "
    reps = max(1, approx_tokens // 16 + 1)
    return uuid.uuid4().hex + " " + (chunk * reps)[: approx_tokens * 6]


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def measure_ttft(port, model, n_tokens, repeats, timeout):
    """TTFT via a streaming request: time until the first content chunk."""
    url = f"http://127.0.0.1:{port}/v1/completions"
    samples, prompt_tokens = [], 0
    for _ in range(repeats):
        payload = {"model": model, "prompt": make_prompt(n_tokens), "max_tokens": 8,
                   "temperature": 0, "stream": True}
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        first = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw in resp:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    chunk = json.loads(body)
                    text = chunk.get("choices", [{}])[0].get("text", "")
                    if first is None and text:
                        first = time.perf_counter() - t0
                    u = chunk.get("usage") or {}
                    prompt_tokens = int(u.get("prompt_tokens", prompt_tokens))
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        if first is not None:
            samples.append(first)
    if not samples:
        return {"error": "no first token observed"}
    if not prompt_tokens:
        prompt_tokens = n_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "ttft_median_s": round(statistics.median(samples), 4),
        "ttft_min_s": round(min(samples), 4),
        "samples": len(samples),
        "prefill_tok_per_s": round(prompt_tokens / min(samples), 1),
    }


def measure_qps(port, model, concurrency, duration_s, timeout):
    """Sustained completed-requests-per-second at a fixed concurrency."""
    url = f"http://127.0.0.1:{port}/v1/completions"
    stop_at = time.time() + duration_s
    done, failed, latencies, out_tokens = 0, 0, [], 0

    def worker():
        nonlocal done, failed, out_tokens
        while time.time() < stop_at:
            t0 = time.perf_counter()
            try:
                body = _post(url, {"model": model, "prompt": make_prompt(QPS_PROMPT_TOKENS),
                                   "max_tokens": QPS_OUTPUT_TOKENS, "temperature": 0,
                                   "stream": False}, timeout)
            except Exception:
                failed += 1
                continue
            latencies.append(time.perf_counter() - t0)
            out_tokens += int((body.get("usage") or {}).get("completion_tokens", 0))
            done += 1

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(concurrency):
            pool.submit(worker)
    elapsed = time.time() - t_start
    if not done:
        return {"error": f"no request completed ({failed} failed)"}
    return {
        "concurrency": concurrency,
        "elapsed_s": round(elapsed, 2),
        "completed": done,
        "failed": failed,
        "qps": round(done / elapsed, 3),
        "output_tok_per_s": round(out_tokens / elapsed, 1),
        "latency_median_s": round(statistics.median(latencies), 3),
        "latency_p90_s": round(sorted(latencies)[int(0.9 * len(latencies)) - 1], 3),
    }


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

def build_command(model_path, port, dp, tp, additional, extra_cli, args):
    add = dict(BASE_ADDITIONAL)
    add.update(additional)
    # enable_dsa_cp requires sequence-parallel MoE, which requires tp > 1.
    if tp == 1:
        add["enable_dsa_cp"] = False
        add["enable_shared_expert_dp"] = False

    cli = [
        "vllm", "serve", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(args.max_model_len),
        "--max-num-batched-tokens", "8192",
        "--max-num-seqs", "32",
        "--served-model-name", args.model_name,
        "--gpu-memory-utilization", "0.9",
        "--data-parallel-size", str(dp),
        "--tensor-parallel-size", str(tp),
        "--enable-expert-parallel",
        "--tokenizer-mode", "deepseek_v41",
        "--reasoning-parser", "deepseek_v41",
        "--tool-call-parser", "deepseek_v41",
        "--enable-auto-tool-choice",
        "--safetensors-load-strategy", "lazy",
        "--model-loader-extra-config", '{"enable_multithread_load":true,"num_threads":128}',
        "--quantization", "ascend",
        "--block-size", "128",
        "--seed", "1234",
        "--no-enable-prefix-caching",
        "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--async-scheduling",
    ]

    scheduler_balance = "--additional-config-scheduler-balance" in extra_cli
    extra_cli = [c for c in extra_cli if c != "--additional-config-scheduler-balance"]
    if scheduler_balance:
        add["scheduler_config"] = {"enable_balance_scheduling": True}

    # dp_shared_memory needs more than one replica, and it is what collapses
    # the Engram head shard count from tp*dp to tp. Without it DP2/TP8 fails
    # the 24-hash-column divisibility check at startup.
    engram = {"cpu_offload": True, "dp_shared_memory": dp > 1}
    cli += ["--engram-config", json.dumps(engram)]
    cli += ["--additional-config", json.dumps(add)]
    cli += extra_cli
    return cli


def run_one(entry, args, results_dir):
    name, group, dp, tp, devices, additional, extra_cli = entry
    out_path = os.path.join(results_dir, f"{name}.json")
    if args.resume and os.path.exists(out_path):
        print(f"[skip] {name} (already on disk)")
        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)

    record = {"name": name, "group": group, "dp": dp, "tp": tp,
              "additional": additional, "extra_cli": extra_cli}
    cmd = build_command(args.model, args.port, dp, tp, additional, extra_cli, args)
    log_path = os.path.join(results_dir, f"{name}.serve.log")
    print(f"\n=== {name}  (DP{dp}/TP{tp}) ===")
    print("  " + " ".join(cmd[:6]) + " ...")
    print(f"  log: {log_path}")

    env = dict(os.environ)
    if devices:
        # Restrict the run to a subset of the node so replica count can be
        # varied independently of how many dies the whole job may touch.
        env["ASCEND_RT_VISIBLE_DEVICES"] = devices
        record["devices"] = devices
    env.update({
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
        "HCCL_BUFFSIZE": "1024",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    })

    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            ready, why = wait_ready(args.port, proc, args.startup_timeout)
            if not ready:
                record["status"] = "startup_failed"
                record["reason"] = why
                record["log_tail"] = _tail(log_path, 40)
                print(f"  [FAILED] {why}")
            else:
                print("  ready; measuring TTFT")
                record["ttft"] = {
                    str(n): measure_ttft(args.port, args.model_name, n, args.ttft_repeats,
                                         args.request_timeout)
                    for n in TTFT_LENGTHS
                }
                print("  measuring QPS")
                record["qps"] = {
                    str(c): measure_qps(args.port, args.model_name, c, args.qps_duration,
                                        args.request_timeout)
                    for c in QPS_CONCURRENCY
                }
                record["status"] = "ok"
        finally:
            _terminate(proc)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    print(f"  written {out_path}")
    return record


def _tail(path, n):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


def _terminate(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=120)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(20)  # let the devices settle before the next launch


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to the W8A8 checkpoint")
    ap.add_argument("--model-name", default="dsv41")
    ap.add_argument("--port", type=int, default=8900)
    ap.add_argument("--max-model-len", type=int, default=150000)
    ap.add_argument("--only", default="", help="comma-separated groups: baseline,topology,scheduler,comm,batch")
    ap.add_argument("--skip", default="", help="comma-separated run names to skip")
    ap.add_argument("--list", action="store_true", help="print the matrix and exit")
    ap.add_argument("--resume", action="store_true", help="skip runs whose JSON already exists")
    ap.add_argument("--ttft-repeats", type=int, default=3)
    ap.add_argument("--qps-duration", type=int, default=120)
    ap.add_argument("--startup-timeout", type=int, default=5400)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    groups = {g for g in args.only.split(",") if g}
    skip = {s for s in args.skip.split(",") if s}
    entries = [e for e in MATRIX if (not groups or e[1] in groups) and e[0] not in skip]

    if args.list:
        print(f"{'name':<24} {'group':<10} {'DP':>3} {'TP':>3}  {'devices':<18} overrides")
        for name, group, dp, tp, dev, add, extra in entries:
            print(f"{name:<24} {group:<10} {dp:>3} {tp:>3}  {dev or 'all':<18} {add or ''} {' '.join(extra)}")
        print(f"\n{len(entries)} runs. Each loads the full checkpoint; budget "
              f"startup + {len(TTFT_LENGTHS) * args.ttft_repeats} TTFT requests + "
              f"{len(QPS_CONCURRENCY) * args.qps_duration}s of load per run.")
        return 0

    os.makedirs(args.results_dir, exist_ok=True)
    rep = Report("sweep", "TTFT / QPS across topology and scheduler configurations")
    rep.fact("runs_planned", [e[0] for e in entries])

    records = []
    for entry in entries:
        try:
            records.append(run_one(entry, args, args.results_dir))
        except KeyboardInterrupt:
            print("\ninterrupted; results so far are on disk, re-run with --resume")
            break
        except Exception as exc:
            print(f"  [ERROR] {type(exc).__name__}: {exc}")
            records.append({"name": entry[0], "status": "error", "reason": str(exc)})

    ok = [r for r in records if r.get("status") == "ok"]
    for r in records:
        rep.check(f"run.{r['name']}", r.get("status") == "ok",
                  "completed", r.get("status", "?"),
                  detail=r.get("reason", "") or "")
    rep.fact("completed", len(ok))
    rep.note(f"Run `python3 -I analyze.py --results-dir {args.results_dir}` for the comparison "
             "table. Raw per-run JSON and serve logs are in that directory.")
    return rep.emit(args.results_dir)


if __name__ == "__main__":
    raise SystemExit(main())
