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

Measured on this node by 16-rank alignment: TP ranks **inside** one replica
stall at the same instant (within 1 ms), so they are not waiting on each
other. A busy replica waits for the other DP replicas to reach the
Engram-hash expert-parallel convergence point, and an idle replica
dummy-steps its way there. The wait is **between replicas**, not inside one.

| run | what it tests |
|---|---|
| `baseline_dp4tp4` | the documented recipe, unchanged — everything is relative to this |
| `replica_dp2tp4` | 2 replicas instead of 4, on 8 of 16 dies |
| `replica_dp1tp4` | 1 replica, on 4 of 16 dies — nothing to wait for |
| `topo_dp2tp8` | 8 dies behind one request instead of 4 |
| `sched_balance` | `enable_balance_scheduling`, aimed squarely at straggler bubbles |
| `sched_balance_dp2` | the same, with fewer replicas to balance |
| `comm_no_dsacp` | DSA-CP off |
| `comm_mc2_0_overlap` | non-fused MoE with shared-expert multistream overlap |
| `batch_16k` / `batch_seqs64` | larger chunks / more concurrent sequences |

**The `replica_*` runs are the decisive ones.** They use *fewer* dies than the
baseline, so if latency improves anyway, waiting dominates compute and nothing
else explains it. TP is pinned at 4 so the Engram head shard stays legal — 24
hash columns over 4 shards — which keeps the experiment free of the
constraints below.

### Engram constrains which topologies can run at all

`DeepseekV41Engram` shards its 24 hash columns across `tp_size` when
`dp_shared_memory` is on, and across `tp_size * dp_size` when it is not
(`engram/embedding.py` `_get_shard_info`). The column count must divide
evenly, and `platform.py` additionally restricts Engram to `TP ∈ {1,2,4,8}`.

| config | shards | legal |
|---|---|---|
| DP4/TP4, shared | 4 | yes |
| DP2/TP8, shared | 8 | yes |
| DP2/TP8, **not** shared | 16 | no — 24 % 16 |
| DP1/TP16 | 16 | no, twice over: TP not whitelisted, and 24 % 16 |

So the sweep sets `dp_shared_memory` per run — on when there is more than one
replica, off otherwise, since it requires peers to share with. A DP2/TP8
attempt that fails the divisibility check was almost certainly launched
without it. `DP1/TP16` is not in the matrix because it cannot be made to work
without replicating or padding the Engram table.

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

- **`replica_dp1tp4` beats the baseline on TTFT** while using a quarter of the
  node: confirms the wait is inter-replica, and the deployment answer is a
  low-replica service for latency-sensitive traffic alongside the DP4 service
  for batch.
- **`sched_balance` closes a bimodal latency distribution** (a measured
  p25/p75 split of 26k vs 38.7k tokens/s at concurrency 4 points at uneven DP
  admission): confirms the bubbles are schedulable away without changing the
  topology, which is the cheaper fix of the two.
- **Neither moves**: the wait is not replica scheduling after all, and the
  next step is to break down `wait_event` by which collective it blocks on
  rather than to keep sweeping configurations.
