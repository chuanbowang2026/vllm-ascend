# TTFT / QPS sweep

Measures time-to-first-token and sustained throughput across parallel
topologies and scheduler settings, and prints which configuration wins for
each. Nothing has to be interpreted while it runs.

## Why a sweep and not one optimisation

Profiling on this node measured prefill wall-clock as roughly **66% wait, 21%
communication, 12% compute**, at an **MFU of 11–16%**.

With compute that small a share, kernel-level work cannot move the result much.
What can is how much of the machine a single request is allowed to use: under
`DP4/TP4` one request occupies **4 of 16 dies**, and the other 12 dummy-step
through the expert-parallel collectives so the group can complete. Fewer DP
ranks put more silicon behind each request, at the cost of fewer independent
engines behind the queue.

That is a measurement, not an argument, so this sweep measures it.

## Run it

```bash
cd tests/e2e/decoder_swa_bounded_replay/sweep

python3 -I sweep.py --model /path/to/DeepSeek-V4.1-Flash-w8a8 --list   # see the matrix
python3 -I sweep.py --model /path/to/DeepSeek-V4.1-Flash-w8a8          # run it
python3 -I analyze.py                                                  # the table
```

Eight runs. Each loads the full checkpoint, so budget startup time per run and
expect this to be an overnight job. It is safe to interrupt:

```bash
python3 -I sweep.py --model ... --resume        # picks up where it stopped
python3 -I sweep.py --model ... --only topology # just the three topology runs
```

If you only have time for one slice, run `--only topology`. That is where the
large TTFT differences should appear if the DP-occupancy theory is right.

## The matrix

| run | what it tests |
|---|---|
| `baseline_dp4tp4` | the documented recipe, unchanged — everything is relative to this |
| `topo_dp2tp8` | 8 dies per request instead of 4 |
| `topo_dp1tp16` | all 16 dies behind one request |
| `sched_balance` | `enable_balance_scheduling`: stops admitting work when any DP rank is at capacity, which is the mechanism aimed at straggler bubbles |
| `comm_no_dsacp` | DSA-CP off. It divides the indexer's `O(T·S)` scoring by TP but costs one all-to-all per layer on all 40, including the two that have no indexer |
| `comm_mc2_0_overlap` | the non-fused MoE path with shared-expert multistream overlap, which `enable_fused_mc2: 1` force-disables |
| `batch_16k` | larger prefill chunks |
| `batch_seqs64` | more concurrent sequences |

`topo_dp1tp16` sets `enable_dsa_cp` and `enable_shared_expert_dp` to false
automatically, because both require `tensor_parallel_size > 1` paired with
sequence-parallel MoE and would otherwise be silently dropped.

## How it measures

**TTFT** streams the request and times the first content chunk, so it includes
queueing and scheduling rather than prefill compute alone. Three repeats per
length; the median is reported and the minimum drives the derived
tokens-per-second.

**QPS** holds a fixed concurrency for a fixed wall-clock duration and counts
completed requests, so it reflects the steady state rather than a burst.

**Every prompt carries a nonce.** An earlier version of the benchmark in this
repository reused one prompt per length, hit the prefix cache 99.2% of the
time, and reported a throughput no real workload can reach.

## Output

```
results/<run>.json         per-run measurements, plus the failure reason and
                           last 40 log lines if it did not start
results/<run>.serve.log    full server log
results/analyze.json       the comparison, machine-readable
```

`analyze.py` prints TTFT and QPS tables with the speedup over baseline, then
names the best configuration for latency and the best for throughput. Expect
those to differ — they trade against each other here.

## Reading the result

- **A large TTFT gain from `topo_dp1tp16`** confirms that single-request
  latency was bounded by DP occupancy rather than by compute, and the fix is a
  deployment choice: a low-DP service for latency-sensitive traffic, the
  DP4 service for batch.
- **A gain from `sched_balance`** means the wait bucket was DP stragglers, and
  more scheduling work is worth doing.
- **Little movement anywhere** means the wait is something else — host-side
  scheduling, HCCL synchronisation, or startup effects — and the next step is
  to break down that 66% directly rather than keep sweeping.
