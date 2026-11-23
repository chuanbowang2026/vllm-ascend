#!/usr/bin/env python3
"""Single-operator validation of the ori_win_floor kernel patch.

Replays one captured npu_sparse_flash_mla call (see capture_smla_args.py) three
ways and checks the properties that the patch must have. Needs an NPU and the
rebuilt operator package; needs NO model weights beyond the capture step.

Verdict on the first line; exit 0 PASS / 1 FAIL / 2 INCONCLUSIVE.

    python3 -I test_ori_win_floor.py --dump /tmp/smla_consumer.pt

Checks, in order of importance:

  K1  absent floor is BIT-IDENTICAL to the captured (pre-patch) output.
      This is the no-regression guarantee for all 20 encoder layers and for
      every deployment that leaves the feature off.
  K2  a floor of 0 is also bit-identical (Max(x, 0, 0) == Max(x, 0)).
  K3  a floor beyond every query position does not crash and does not produce
      NaN/Inf. This is the Min(floor, mask_right) clamp: without it,
      oriMaskRight - oriMaskLeft + 1 underflows as uint32.
  K4  a floor inside the sequence actually CHANGES the output. A patch that
      silently ignores the tensor would pass K1-K3; only this catches it.
  K5  monotonicity: raising the floor never widens the attended set, so the
      output must keep changing (or stay equal) but never revert to the
      unfloored value once it has diverged.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from verdict import Report  # noqa: E402

SCALAR_KEYS = {
    "softmax_scale", "cmp_ratio", "ori_mask_mode", "cmp_mask_mode",
    "ori_win_left", "ori_win_right", "layout_q", "layout_kv",
    "topk_value_mode", "return_softmax_lse",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="file written by capture_smla_args.py")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    rep = Report("test_ori_win_floor", "single-op validation of the ori_win_floor patch")

    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception as exc:
        rep.check("import", None, detail=f"{type(exc).__name__}: {exc}")
        return rep.emit(args.results_dir)

    if not os.path.exists(args.dump):
        rep.check("dump_exists", None, actual=args.dump,
                  detail="run capture_smla_args.py against a live engine first")
        return rep.emit(args.results_dir)

    payload = torch.load(args.dump, map_location="cpu")
    reference_out = payload.pop("__output__", None)
    q = payload.pop("q")

    dev = "npu"
    kwargs = {}
    for k, v in payload.items():
        if k in SCALAR_KEYS or not hasattr(v, "to"):
            kwargs[k] = v
        else:
            kwargs[k] = v.to(dev)
    q = q.to(dev)
    kwargs.pop("ori_win_floor", None)

    cu = kwargs.get("cu_seqlens_q")
    seqused = kwargs.get("seqused_ori_kv")
    if cu is None or seqused is None:
        rep.check("capture_has_batch_info", None,
                  detail="dump lacks cu_seqlens_q / seqused_ori_kv; cannot build a floor")
        return rep.emit(args.results_dir)
    num_reqs = int(cu.numel() - 1)
    rep.fact("num_reqs", num_reqs)
    rep.fact("q_shape", list(q.shape))
    rep.fact("seqused_ori_kv", seqused[:num_reqs].tolist())
    rep.fact("ori_win_left", kwargs.get("ori_win_left"))
    rep.fact("ori_mask_mode", kwargs.get("ori_mask_mode"))

    op = torch.ops._C_ascend.npu_sparse_flash_mla

    def run(floor_values) -> "torch.Tensor":
        kw = dict(kwargs)
        if floor_values is not None:
            kw["ori_win_floor"] = torch.tensor(floor_values, dtype=torch.int32, device=dev)
        out, _ = op(q, **kw)
        return out.float().cpu()

    # --- K1: absent floor reproduces the capture bit-for-bit ---------------
    try:
        base = run(None)
    except Exception as exc:
        rep.check("K1.absent_floor_runs", False, detail=f"{type(exc).__name__}: {exc}",
                  critical=True)
        return rep.emit(args.results_dir)

    if reference_out is None:
        rep.check("K1.bitwise_vs_capture", None, detail="dump has no recorded output")
    else:
        same = torch.equal(base, reference_out.float())
        rep.check("K1.bitwise_vs_capture", same, "bit-identical",
                  f"max_abs_diff={float((base - reference_out.float()).abs().max()):.3e}",
                  critical=True,
                  detail="absent ori_win_floor must not change any existing path")

    # --- K2: floor 0 is a no-op -------------------------------------------
    zero = run([0] * num_reqs)
    rep.check("K2.floor_zero_is_noop", torch.equal(zero, base), "bit-identical",
              f"max_abs_diff={float((zero - base).abs().max()):.3e}", critical=True)

    # --- K3: floor above every position must not underflow -----------------
    huge = [int(seqused[i]) + 1024 for i in range(num_reqs)]
    try:
        out_huge = run(huge)
        finite = bool(torch.isfinite(out_huge).all())
        rep.check("K3.floor_above_sequence_is_safe", finite, "finite output",
                  f"finite={finite}", critical=True,
                  detail="guards the uint32 underflow of oriMaskRight - oriMaskLeft + 1")
    except Exception as exc:
        rep.check("K3.floor_above_sequence_is_safe", False,
                  detail=f"{type(exc).__name__}: {exc}", critical=True)

    # --- the only floors that can possibly bite ----------------------------
    # The mask is bottom-right aligned: a request's last query row sits at
    # absolute position seqused-1 and already reads only [seqused-1-win_left,
    # seqused-1]. A floor at or below that natural left edge narrows NOTHING,
    # so sweeping fractions of seqused (which is what an earlier version of
    # this file did) mostly produces no-ops and makes a correct kernel look
    # broken. The meaningful range is inside the last window.
    win_left = int(kwargs.get("ori_win_left") or 0)
    edges = [int(seqused[i]) - 1 - win_left for i in range(num_reqs)]   # no-op boundary
    lasts = [int(seqused[i]) - 1 for i in range(num_reqs)]              # single-key boundary
    rep.fact("natural_left_edges", edges)
    rep.fact("last_positions", lasts)
    if min(lasts) <= max(0, min(edges)):
        rep.check("floor_range_is_testable", None,
                  detail="captured call has no window to narrow (seqused <= ori_win_left); "
                         "capture a longer prefill chunk")
        return rep.emit(args.results_dir)

    def floor_at(frac: float):
        """Interpolate inside each request's last window."""
        return [max(0, int(edges[i] + frac * (lasts[i] - edges[i]))) for i in range(num_reqs)]

    # --- K4: a floor INSIDE the window must change the result --------------
    out_mid = run(floor_at(0.5))
    changed = not torch.equal(out_mid, base)
    rep.check("K4.in_window_floor_changes_output", changed, "different from unfloored",
              f"max_abs_diff={float((out_mid - base).abs().max()):.3e}", critical=True,
              detail=("A patch that silently ignores the tensor still passes K1-K3, so this is "
                      "the check that proves the floor is wired. The floor used here is "
                      "halfway between the natural left edge and the last position, which is "
                      "the only interval where a floor can narrow anything."))

    # --- K4b: a floor AT the natural edge must be a no-op ------------------
    out_edge = run([max(0, e) for e in edges])
    rep.check("K4b.floor_at_natural_edge_is_noop", torch.equal(out_edge, base),
              "bit-identical", f"max_abs_diff={float((out_edge - base).abs().max()):.3e}",
              detail="a floor that does not exceed max(pos-win_left, 0) must change nothing; "
                     "if it does, the index frame is off by a constant")

    # --- K5: monotone narrowing across the window --------------------------
    rows, prev = [], base
    for frac in (0.25, 0.5, 0.75, 1.0):
        cur = run(floor_at(frac))
        rows.append({"frac": frac, "floor": floor_at(frac)[0],
                     "diff_vs_base": float((cur - base).abs().max()),
                     "diff_vs_prev": float((cur - prev).abs().max())})
        prev = cur
    rep.fact("floor_sweep", rows)
    grows = all(rows[i]["diff_vs_base"] >= rows[i - 1]["diff_vs_base"] for i in range(1, len(rows)))
    rep.check("K5.monotone_narrowing", grows and rows[-1]["diff_vs_base"] > 0,
              "divergence from base grows as the floor rises", rows,
              detail="raising the floor can only remove keys, so the output must move away "
                     "from the unfloored result monotonically; a non-monotone sweep means the "
                     "floor is being applied in the wrong index frame")

    rep.note("Frame of reference: ori_win_floor[b] is an ABSOLUTE index in the same logical "
             "KV frame as the kernel's oriMaskLeft/oriMaskRight, i.e. [0, seqused_ori_kv[b]). "
             "A frame mismatch is silent -- wrong attention, no error -- so K4/K5 are the only "
             "signals that it is right.")
    return rep.emit(args.results_dir)


if __name__ == "__main__":
    raise SystemExit(main())
