"""Stage 2 of RQ3: run the arms over a capture-shift ladder and test the adaptation differential.

WHAT THIS DOES
    For each arm it grafts the trained layer into stock RVM (or not, for `stock`), runs every
    clip-variant of one condition's ladder (24 paired foregrounds x levels 0-4), and scores
    alpha against the clean truth each variant came from (`source_clip` in the manifest).
    Every arm runs the same path: seq_chunk 1, the same warmup, the same truth.

    Arms (tasks.md 2026-10-11, Stage 2):
        stock           no graft                                  reference
        capacity        trained layer, inner_lr 0                 no adaptation (lower bound)
        arm2            trained layer, inner_lr LR                the method
        arm6a_ascent    inner_lr LR, gradient ASCENT              sabotage
        arm6b_shuffled  inner_lr LR, targets spatially permuted   sabotage
        arm6c_stats     inner_lr LR, target = per-channel mean    control (2026-10-20; joins
                                                                  the isolation rule if run)
        arm6d_zero      inner_lr LR, target = 0                   diagnostic (2026-10-20 (i))
        arm6e_random    inner_lr LR, random direction, same norm  control (2026-10-20, D plan;
                                                                  joins the isolation rule)
        bn_m<m>         stock RVM, BatchNorm statistics follow    baseline (2026-10-26; Schneider
                        the stream with momentum m, reset per clip 2020, rvm_ttt/bn_adapt.py)
    The default --configs is still the original five; the later arms run only if named.
    --full-metrics ARMS adds Grad and Conn (evaluate_lr.py) for those arms; rules stay on MAD.
        aug_<name>      stock RVM path with other full-RVM weights   baseline (2026-10-27, plan E;
                        (--alt-rvm aug_<name>=PATH, train_aug.py)    reading as the BN baseline)
    --inner-loss defaults to the checkpoint's own (C: mse, C2: corr). --reuse copies arms
    from an earlier run of the same checkpoint / LR / graft point / warmup.
    Arm 5 (in-distribution) is level 0 of every row; it is a slice, not a run.

PRE-REGISTERED READING (tasks.md 2026-10-11) -- read before the output
    g(f, L) = (MAD_capacity - MAD_arm2) / MAD_stock, per paired foreground f and level L.
    SHIFT-SPECIFIC  one-sided sign test on g(f,Lmax) - g(f,0) over foregrounds, p < 0.05,
                    AND Spearman rho(level, g) > 0, AND arm2 / stock < 0.98 at Lmax.
    UNIFORM         g > 0 over all clip-variants (one-sided sign test, p < 0.05) but the
                    level test fails: adaptation helps, not because of the shift.
    NO ADAPTATION   the overall g > 0 test fails.
    Sabotage: for each 6x arm, the mean over levels of mean((MAD_6x - MAD_arm2) / MAD_stock).
    If either is <= 0.01, adaptation is NOT isolated and that overrides a positive verdict.

TRUTH CHECK
    `--reference validation_blur.json` with `--configs stock --warmup 0` compares stock's
    per-clip MAD with the earlier stock run (seq_chunk 12). Pre-registered: every clip
    within 1% relative, or the source_clip mapping is wrong and nothing else should run.

USAGE
    python run_arms.py --spectrum D:/.../tier_a_capture/blur
        --ttt-checkpoint D:/.../ttt_run_alpha/ttt_step17500.pth --out D:/.../stage2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import types
from typing import Dict, List

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork                                       # noqa: E402
from inference import convert_video                                    # noqa: E402
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD   # noqa: E402
from rvm_ttt.ttt_convgru import graft                                  # noqa: E402
from rvm_ttt.ttt_inplace import resolve_loss_kind                      # noqa: E402
from rvm_ttt.bn_adapt import OnlineBN                                  # noqa: E402

from validate_spectrum import clip_dirs, log, score, spearman          # noqa: E402
from sweep_inner_lr import DeltaRecorder                               # noqa: E402

DEFAULT_ARMS = ["stock", "capacity", "arm2", "arm6a_ascent", "arm6b_shuffled"]
BN_ARMS = [f"bn_m{m:g}" for m in (0.01, 0.03, 0.1, 0.3, 1.0)]   # tasks.md 2026-10-26, item 2
ALL_ARMS = DEFAULT_ARMS + ["arm6c_stats", "arm6d_zero", "arm6e_random"] + BN_ARMS
CONTROL_ARMS = ("arm6a_ascent", "arm6b_shuffled", "arm6c_stats", "arm6e_random")  # isolation
C2_CONTROLS = ("arm6a_ascent", "arm6b_shuffled", "arm6c_stats")     # C2's pre-registered set
DIAG_ARMS = ("arm6d_zero",)                                          # reported, never gated


def arm_kwargs(name: str, lr: float):
    return {"stock": None,
            "capacity": dict(inner_lr=0.0),
            "arm2": dict(inner_lr=lr),
            "arm6a_ascent": dict(inner_lr=lr, inner_ascent=True),
            "arm6b_shuffled": dict(inner_lr=lr, shuffle_targets=True),
            "arm6c_stats": dict(inner_lr=lr, stats_targets=True),
            "arm6d_zero": dict(inner_lr=lr, zero_targets=True),
            "arm6e_random": dict(inner_lr=lr, random_direction=True)}.get(name)  # bn_m*: None


def full_metric_fns() -> Dict:
    """Grad and Conn from RVM's low-res evaluator (numpy; Grad min-max normalises per frame)."""
    try:
        import xlsxwriter  # noqa: F401  evaluate_lr needs it only for its Excel report
    except ImportError:
        sys.modules["xlsxwriter"] = types.ModuleType("xlsxwriter")
    from evaluation.evaluate_lr import MetricGRAD, MetricCONN
    return {"grad": MetricGRAD(), "conn": MetricCONN()}


def p_one_sided(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2). validate_spectrum.sign_test is two-sided."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def run_arm(name, args, subset, clips, meta, truth_root) -> Dict:
    """Run one arm over every clip-variant and score it. Predictions are rewritten."""
    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    if name in args.alt_rvm:                # plan E: offline blur-trained weights, no graft
        blob = torch.load(args.alt_rvm[name])
        model.load_state_dict(blob.get("rvm_state_dict", blob))
    rec, kw = None, arm_kwargs(name, args.inner_lr)
    if kw is not None and args.loss_kind != "mse":
        kw = {**kw, "loss_kind": args.loss_kind}
    if kw is not None:
        torch.manual_seed(args.seed)        # shuffle permutations, reproducible per arm
        module = graft(model, args.graft_point, **kw)
        module.load_state_dict(torch.load(args.ttt_checkpoint)["ttt_state_dict"])
        rec = DeltaRecorder(module)
    bn = OnlineBN(model, float(name[4:])) if name.startswith("bn_m") else None
    extra = full_metric_fns() if name in args.full_metrics else None
    tag = f"{args.pred_tag}_" if args.pred_tag else ""     # PLAN Q: no more overwriting
    pred_root = args.spectrum.rstrip("/\\") + f"_pred_{tag}{name}"
    shutil.rmtree(pred_root, ignore_errors=True)
    metrics = (MetricMAD(), MetricMSE(), MetricDTSSD())
    torch.cuda.reset_peak_memory_stats()

    rows, frames, infer_s = [], 0, 0.0
    for i, clip in enumerate(clips, 1):
        m_i = meta[clip]
        out_dir = os.path.join(pred_root, subset, clip, "pha")
        if bn is not None:
            bn.reset()                      # a new video starts from the trained statistics
        t0 = time.time()
        with torch.no_grad():
            convert_video(model, input_source=os.path.join(args.spectrum, subset, clip, "com"),
                          output_type="png_sequence", output_alpha=out_dir,
                          downsample_ratio=args.downsample_ratio, seq_chunk=args.seq_chunk,
                          progress=False)
        infer_s += time.time() - t0
        frames += len(os.listdir(out_dir))
        true_dir = os.path.join(truth_root, subset, m_i["source_clip"], "pha")
        s = score(true_dir, out_dir, *metrics, warmup=args.warmup, per_frame=True, extra=extra)
        rows.append({"clip": clip, "level": m_i["level"], "pair_key": m_i["source_clip"],
                     "fg": m_i.get("foreground_clip"),
                     "mad": s["mad"], "mse": s["mse"], "dtssd": s["dtssd"],
                     **{m: s[m] for m in ("grad", "conn") if m in s},
                     "per_frame_mad": s["_per_frame"]["mad"]})
        if i % 24 == 0 or i == len(clips):
            log(f"  [{name}] {i}/{len(clips)}  last L{m_i['level']} MAD {s['mad']:.3f}")
    res = {"arm": name, "kwargs": kw, "rows": rows,
           "fps": frames / infer_s if infer_s else 0.0,
           "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)}
    if rec is not None:
        res.update(rec.summary())
    if bn is not None:
        res.update(bn_momentum=bn.m, bn_layers=len(bn.bns))
    return res


def mean_sem(v: List[float]):
    m = sum(v) / len(v)
    var = sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)
    return round(m, 5), round(math.sqrt(var / len(v)), 5)


def analyse(arms: Dict[str, Dict], fg_of: Dict[str, str] = None) -> Dict:
    """Per-level tables for every arm, then the pre-registered reading where possible."""
    key = lambda r: (r["pair_key"], r["level"])           # noqa: E731
    by = {a: {key(r): r for r in res["rows"]} for a, res in arms.items()}
    levels = sorted({r["level"] for r in next(iter(arms.values()))["rows"]})
    out = {"per_level": {}}
    for a in arms:
        out["per_level"][a] = {}
        for lv in levels:
            rs = [r for r in arms[a]["rows"] if r["level"] == lv]
            ms = [m for m in ("mad", "mse", "dtssd", "grad", "conn") if all(m in r for r in rs)]
            ent = {m: mean_sem([r[m] for r in rs]) for m in ms}
            if "stock" in arms:
                st = [by["stock"][key(r)]["mad"] for r in rs]
                ent["R_vs_stock"] = round(sum(r["mad"] for r in rs) / sum(st), 5)
                for m in ms[1:]:                # full metrics (2026-10-26): R per metric
                    st = [by["stock"][key(r)].get(m) for r in rs]
                    if None not in st and sum(st):
                        ent[f"R_vs_stock_{m}"] = round(sum(r[m] for r in rs) / sum(st), 5)
            out["per_level"][a][str(lv)] = ent
    if not {"stock", "capacity", "arm2"} <= set(arms):
        out["verdict"] = "not evaluated: needs stock, capacity and arm2"
        return out

    ks = sorted(by["stock"])
    g = {k: (by["capacity"][k]["mad"] - by["arm2"][k]["mad"]) / by["stock"][k]["mad"] for k in ks}
    lo, hi = levels[0], levels[-1]
    fgs = sorted({k[0] for k in ks})
    diffs = [g[(f, hi)] - g[(f, lo)] for f in fgs]
    n_lv = sum(1 for d in diffs if d != 0)
    p_lv = p_one_sided(sum(1 for d in diffs if d > 0), n_lv)
    rho = spearman([k[1] for k in ks], [g[k] for k in ks])
    n_all = sum(1 for k in ks if g[k] != 0)
    p_all = p_one_sided(sum(1 for k in ks if g[k] > 0), n_all)
    r_hi = out["per_level"]["arm2"][str(hi)]["R_vs_stock"]
    shift = p_lv < 0.05 and rho > 0 and r_hi < 0.98
    verdict = ("SHIFT-SPECIFIC ADAPTATION" if shift else
               "UNIFORM ADAPTATION" if p_all < 0.05 else "NO ADAPTATION")
    def minus_arm2(a):
        per = [np.mean([(by[a][k]["mad"] - by["arm2"][k]["mad"]) / by["stock"][k]["mad"]
                        for k in ks if k[1] == lv]) for lv in levels]
        return round(float(np.mean(per)), 5)
    sab = {a: minus_arm2(a) for a in CONTROL_ARMS if a in arms}
    diag = {a: minus_arm2(a) for a in DIAG_ARMS if a in arms}
    clustered = None
    if fg_of:                         # 24 ladders share 10 foregrounds (tasks.md 2026-10-20)
        cl = {}
        for f, d in zip(fgs, diffs):
            cl.setdefault(fg_of.get(f, f), []).append(d)
        cm = [float(np.mean(v)) for v in cl.values()]
        k_c, n_c = sum(1 for d in cm if d > 0), sum(1 for d in cm if d != 0)
        clustered = {"clusters": len(cm), "increases": k_c,
                     "p_one_sided": round(p_one_sided(k_c, n_c), 6)}
    isolated = all(v > 0.01 for v in sab.values()) if sab else None
    if verdict != "NO ADAPTATION" and isolated is False:
        verdict += " -- OVERRIDDEN: adaptation not isolated (a sabotage arm is within 1 point)"
    out.update({
        "g_mean_per_level": {str(lv): round(float(np.mean([g[k] for k in ks if k[1] == lv])), 5)
                             for lv in levels},
        "capacity_gain_per_level": {
            str(lv): round(float(np.mean([1 - by["capacity"][k]["mad"] / by["stock"][k]["mad"]
                                          for k in ks if k[1] == lv])), 5) for lv in levels},
        "level_test": {"increases": sum(1 for d in diffs if d > 0), "n": n_lv,
                       "p_one_sided": round(p_lv, 6), "spearman_rho": round(rho, 4)},
        "overall_test": {"positive": sum(1 for k in ks if g[k] > 0), "n": n_all,
                         "p_one_sided": round(p_all, 6)},
        "arm2_R_at_top_level": r_hi, "sabotage_minus_arm2": sab,
        "sabotage_all_over_1pt": isolated, "verdict": verdict,
        "diagnostic_minus_arm2": diag, "level_test_clustered": clustered})
    def rule(controls):
        iso = all(sab[a] > 0.01 for a in controls)
        ok = shift and iso and clustered["p_one_sided"] < 0.05
        return ("GOOD" if ok else "BAD") + (
            f": shift-specific {shift}, {'/'.join(a[6:] for a in controls)} all > 1 pt {iso}, "
            f"clustered level test p {clustered['p_one_sided']}")
    if clustered is not None and all(a in arms for a in C2_CONTROLS):
        out["c2_rule"] = rule(C2_CONTROLS)               # C2's pre-registered rule, unchanged
    if clustered is not None and all(a in arms for a in CONTROL_ARMS):
        out["four_control_rule"] = rule(CONTROL_ARMS)    # D's rule (tasks.md 2026-10-20)
    for fam, prefix, label in (("bn_baseline", "bn_m", "BN"), ("aug_baseline", "aug_", "AUG")):
        members = [a for a in arms if a.startswith(prefix)]
        if members:
            out[fam] = bn_baseline(by, ks, levels, fgs, fg_of, members, minus_arm2, label)
    return out


def bn_baseline(by, ks, levels, fgs, fg_of, bns, minus_arm2, label="BN") -> Dict:
    """A baseline family vs C2: BN statistics (tasks.md 2026-10-26, item 2) or blur-trained
    weights (2026-10-27, plan E). Best member = lowest mean MAD over levels, picked on this
    ladder (favours the baseline)."""
    lo, hi = levels[0], levels[-1]
    per = {}
    for a in bns:
        g = {k: (by["stock"][k]["mad"] - by[a][k]["mad"]) / by["stock"][k]["mad"] for k in ks}
        diffs = [g[(f, hi)] - g[(f, lo)] for f in fgs]
        cl = {}
        for f, d in zip(fgs, diffs):
            cl.setdefault((fg_of or {}).get(f, f), []).append(d)
        cm = [float(np.mean(v)) for v in cl.values()]
        at_hi = [(by[a][k]["mad"] - by["arm2"][k]["mad"]) / by["stock"][k]["mad"]
                 for k in ks if k[1] == hi]
        lv_mad = [np.mean([by[a][k]["mad"] for k in ks if k[1] == lv]) for lv in levels]
        g_lv = {str(lv): round(float(np.mean([g[k] for k in ks if k[1] == lv])), 5)
                for lv in levels}
        k_d, n_d = sum(d > 0 for d in diffs), sum(d != 0 for d in diffs)
        k_c, n_c = sum(d > 0 for d in cm), sum(d != 0 for d in cm)
        per[a] = {"mean_mad_over_levels": round(float(np.mean(lv_mad)), 5),
                  "minus_arm2_mean": minus_arm2(a),
                  "minus_arm2_top": round(float(np.mean(at_hi)), 5),
                  "g_bn_per_level": g_lv,
                  "level_test": {"increases": k_d, "n": n_d,
                                 "p_one_sided": round(p_one_sided(k_d, n_d), 6)},
                  "level_test_clustered": {"clusters": len(cm), "increases": k_c,
                                           "p_one_sided": round(p_one_sided(k_c, n_c), 6)}}
    best = min(per, key=lambda a: per[a]["mean_mad_over_levels"])
    dm, dt = per[best]["minus_arm2_mean"], per[best]["minus_arm2_top"]
    reading = (f"C2 BEATS {label}" if dm > 0.01 and dt > 0.01 else
               f"{label} BEATS C2" if dm < -0.01 or dt < -0.01 else "TIE")
    return {"arms": per, "best": best, "reading": reading + f": best {best}, best{label} - C2 = "
            f"{100 * dm:+.2f} pt over levels, {100 * dt:+.2f} pt at L{hi}"}


def per_frame_curves(arms: Dict[str, Dict]) -> Dict:
    """Mean per-frame MAD per arm and level: how adaptation's effect develops over a clip."""
    out = {}
    for a, res in arms.items():
        out[a] = {}
        for lv in sorted({r["level"] for r in res["rows"]}):
            series = [r["per_frame_mad"] for r in res["rows"] if r["level"] == lv]
            n = min(len(s) for s in series)
            out[a][str(lv)] = [round(float(np.mean([s[t] for s in series])), 5) for t in range(n)]
    return out


def truth_check(rows: List[Dict], reference: str) -> Dict:
    with open(reference, encoding="utf-8") as fh:
        ref = {c["clip"]: c["mad"] for c in json.load(fh)["clips"]}
    rel = {r["clip"]: abs(r["mad"] / ref[r["clip"]] - 1) for r in rows}
    worst = max(rel, key=rel.get)
    return {"clips": len(rel), "worst_clip": worst, "worst_rel_diff": round(rel[worst], 6),
            "pass": rel[worst] <= 0.01}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", required=True,
                    help="one condition's ladder, e.g. tier_a_capture/blur")
    ap.add_argument("--truth", default=None, help="clean truth root; default: the manifest's")
    ap.add_argument("--ttt-checkpoint", default=None, help="needed for every arm but stock")
    ap.add_argument("--graft-point", default="decode4_add")
    ap.add_argument("--inner-lr", type=float, default=0.3, help="fixed by the pilot (Stage 1)")
    ap.add_argument("--configs", default=",".join(DEFAULT_ARMS), help=f"from {ALL_ARMS}")
    ap.add_argument("--inner-loss", default=None, choices=["mse", "corr"],
                    help="default: the checkpoint's own")
    ap.add_argument("--reuse", default=None, help="earlier run_arms JSON to copy arms from")
    ap.add_argument("--warmup", type=int, default=10, help="Decision A")
    ap.add_argument("--reference", default=None,
                    help="earlier stock run's JSON for the truth check (needs --warmup 0)")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--downsample-ratio", type=float, default=None)
    ap.add_argument("--seq-chunk", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-metrics", default="", help="arms that also get Grad and Conn (slow)")
    ap.add_argument("--alt-rvm", action="append", default=[], metavar="aug_NAME=PATH",
                    help="an arm running other full-RVM weights (train_ttt/train_aug.py)")
    ap.add_argument("--pred-tag", default="",
                    help="prediction folders become <spectrum>_pred_<tag>_<arm> (PLAN Q)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.full_metrics = {a.strip() for a in args.full_metrics.split(",") if a.strip()}
    args.alt_rvm = dict(a.split("=", 1) for a in args.alt_rvm)
    if any(not n.startswith("aug_") for n in args.alt_rvm):
        raise SystemExit("--alt-rvm names must start with aug_")

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = set(names) - set(ALL_ARMS) - set(args.alt_rvm)
    if unknown:
        raise SystemExit(f"unknown arms {sorted(unknown)}; choose from {ALL_ARMS}")
    if (any(n != "stock" and n not in BN_ARMS and n not in args.alt_rvm for n in names)
            and not args.ttt_checkpoint):
        raise SystemExit("--ttt-checkpoint is required for every arm except stock and bn_m*")
    if set(names) & set(BN_ARMS) and args.seq_chunk != 1:
        raise SystemExit("bn_m* arms need --seq-chunk 1 (statistics must stay causal)")
    if args.reference and args.warmup != 0:
        raise SystemExit("--reference compares with a warmup-0 run; pass --warmup 0")
    blob = torch.load(args.ttt_checkpoint) if args.ttt_checkpoint else None
    args.loss_kind = resolve_loss_kind(blob, args.inner_loss)
    if args.loss_kind != "mse" and not args.graft_point.endswith("_inplace"):
        raise SystemExit("--inner-loss corr needs an *_inplace graft point")

    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    subset = manifest["subset"]
    meta = {c["clip"]: c for c in manifest["clips"]}
    fg_of = {c["source_clip"]: c["foreground_clip"] for c in manifest["clips"]
             if "foreground_clip" in c} or None
    truth_root = args.truth or manifest["truth_root"]
    clips = clip_dirs(os.path.join(args.spectrum, subset))
    ckpt = None
    if args.ttt_checkpoint:
        with open(args.ttt_checkpoint, "rb") as fh:
            ckpt = {"path": os.path.abspath(args.ttt_checkpoint),
                    "sha256": hashlib.sha256(fh.read()).hexdigest()}
    log(f"[info] {manifest['condition']}: {len(clips)} clip-variants, truth {truth_root}; "
        f"arms {names}; inner_lr {args.inner_lr}; warmup {args.warmup}; seq_chunk {args.seq_chunk}")

    arms, reused = {}, []
    if args.reuse:
        with open(args.reuse, encoding="utf-8") as fh:
            old = json.load(fh)
        same = {"ttt_checkpoint": (old.get("ttt_checkpoint") or {}).get("sha256"),
                "inner_lr": old.get("inner_lr"), "graft_point": old.get("graft_point"),
                "warmup": old.get("warmup"), "seq_chunk": old.get("seq_chunk"),
                "condition": old.get("condition"), "inner_loss": old.get("inner_loss", "mse")}
        want = {"ttt_checkpoint": (ckpt or {}).get("sha256"), "inner_lr": args.inner_lr,
                "graft_point": args.graft_point, "warmup": args.warmup,
                "seq_chunk": args.seq_chunk, "condition": manifest["condition"],
                "inner_loss": args.loss_kind}
        if same != want:
            raise SystemExit(f"--reuse mismatch: {args.reuse} has {same}, this run {want}")
        for name in names:
            if name in old["arms"]:
                arms[name] = old["arms"][name]
                reused.append(name)
        log(f"[reuse] {reused} from {args.reuse}")
    for name in names:
        if name in arms:
            continue
        log(f"\n[arm] {name}")
        arms[name] = run_arm(name, args, subset, clips, meta, truth_root)
        r = arms[name]
        log(f"  {r['fps']:.1f} fps, peak {r['peak_mb']} MB"
            + (f", max|dW| {r['max_dW_mean']:.3e}, drift {r['max_drift']:.3f}, guard clip "
               f"{r['guard_clipped']} skip {r['guard_skipped']}" if "max_drift" in r else ""))

    result = {"condition": manifest["condition"], "spectrum": args.spectrum,
              "truth_root": truth_root, "ttt_checkpoint": ckpt, "graft_point": args.graft_point,
              "inner_lr": args.inner_lr, "inner_loss": args.loss_kind, "reused": reused,
              "pred_tag": args.pred_tag, "checkpoint": args.checkpoint, "variant": args.variant,
              "warmup": args.warmup, "seq_chunk": args.seq_chunk,
              "seed": args.seed, "gpu": torch.cuda.get_device_name(),
              "full_metrics": sorted(args.full_metrics),
              "alt_rvm": {n: {"path": os.path.abspath(p), "sha256": hashlib.sha256(
                  open(p, "rb").read()).hexdigest()} for n, p in args.alt_rvm.items()}}
    if args.reference and "stock" in arms:
        result["truth_check"] = tc = truth_check(arms["stock"]["rows"], args.reference)
        log(f"\n  TRUTH CHECK: {'PASS' if tc['pass'] else 'FAIL'} -- worst clip {tc['worst_clip']} "
            f"rel diff {tc['worst_rel_diff']:.2e} over {tc['clips']} clips (tolerance 1%)")
    arms = {n: arms[n] for n in names}               # table order = --configs order
    result["analysis"] = an = analyse(arms, fg_of)
    result["per_frame_curves"] = per_frame_curves(arms)
    result["arms"] = arms

    log("\n=== MAD by level (R vs stock) ===")
    for a in arms:
        log(f"  {a:<16}" + "".join(
            f"  L{lv} {e['mad'][0]:.3f}"
            + (f" ({e['R_vs_stock']:.3f})" if "R_vs_stock" in e else "")
            for lv, e in an["per_level"][a].items()))
    if "level_test" in an:
        log(f"  g by level: {an['g_mean_per_level']}")
        log(f"  level test: {an['level_test']}   overall: {an['overall_test']}")
        log(f"  sabotage minus arm2: {an['sabotage_minus_arm2']}")
        log(f"  level test clustered by foreground: {an['level_test_clustered']}")
        if an["diagnostic_minus_arm2"]:
            log(f"  diagnostic minus arm2: {an['diagnostic_minus_arm2']}")
        if "c2_rule" in an:
            log(f"  C2 RULE: {an['c2_rule']}")
        if "four_control_rule" in an:
            log(f"  FOUR-CONTROL RULE (D): {an['four_control_rule']}")
        for fam in ("bn_baseline", "aug_baseline"):
            if fam in an:
                log(f"  {fam.upper().replace('_', ' ')}: {an[fam]['reading']}")
    log(f"\n  VERDICT: {an['verdict']}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    log(f"\n[ok] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
