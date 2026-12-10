"""RQ6: the speed and memory cost of each design, measured in one controlled run.

WHY A DEDICATED RUN
    Stages 2-3 timed each arm inside a run that also wrote PNGs and scored them, one arm after
    another, so the same arm ranged 33-46 fps between runs (tasks.md 2026-10-12). Those
    numbers cannot be reported. This script times the model alone, on frames already on the
    GPU, with the configurations interleaved and repeated, so order and warm-up cannot
    masquerade as cost.

WHAT IS MEASURED (per configuration x resolution)
    - Streaming latency: one frame at a time with the recurrent state passed back (batch 1,
      seq_chunk 1, as in every evaluation), CUDA-event timed and synchronised per frame.
      Reported: median, p90, p95, p99 (ms); fps = 1000 / mean latency. (p95 added by PLAN
      S3.1c; the measurement helpers now live in bench_measure.py.)
    - Throughput: the same frames with one synchronise at the end (fps).
    - Peak memory: max allocated during the measured frames (MB), and the activation part,
      i.e. peak minus what was allocated before the first measured frame.
    - State size: bytes held in the recurrent state after the last frame (KB).
    - Trained parameters added by the design.
    Frames are synthetic (seeded uniform noise): every design's compute is content-
    independent (no data-dependent branching; the guards are torch.where), and synthetic
    frames take PNG decoding out of the timing.

CONFIGURATIONS (default; the checkpoints are the ones scored in Stage 2)
    stock     RVM MobileNetV3, no graft
    B         decode4_add,     alpha-only checkpoint (step 17500), inner LR 0.3
    C2_lr0    decode4_inplace, corr checkpoint (step 16500), inner LR 0  (graft overhead only)
    C2        decode4_inplace, corr checkpoint (step 16500), inner LR 0.09
    D_lr0     decode4_pixel,   checkpoint (step 18000), inner LR 0
    D         decode4_pixel,   checkpoint (step 18000), inner LR 0.15
    Each round runs every configuration once, in an order rotated by one each round.

RESOLUTIONS (default)
    512x288   downsample_ratio 1.0  (the evaluation resolution)
    1920x1080 downsample_ratio 0.25 (RVM's own HD setting; decode4 is then 17x30)

PRE-REGISTERED REPORTING (tasks.md 2026-10-21, RQ6; amended 2026-10-22 and again 2026-10-26
by the author, before the next run, after a laptop run switched between a ~55 W and a ~33 W
GPU power limit while every round still looked "clean") -- report-only, no gate
    - The script logs the GPU every 0.5 s (nvidia-smi: SM clock, temperature, power draw,
      ENFORCED POWER LIMIT, clock-event reasons) and keeps a time window per measurement
      (round x design x resolution).
    - A measurement COUNTS only if, in every log sample inside its window, the enforced power
      limit is at least 50% of the run's maximum, and there is no thermal or hardware slowdown
      flag (0x20, 0x40, 0x8, 0x80). Amended 2026-10-26 from "equals the maximum": on a laptop
      with Dynamic Boost the limit moves continuously (70-87 W on the RTX 5070 Ti), and the
      state this rule exists to exclude is the ~33 W idle limit (38% of the maximum). The SW power cap flag (0x4) is normal under load
      and is reported, not excluded.
    - Overhead is PAIRED within a round: latency(design) / latency(stock) - 1, using only
      rounds where both measurements count; the median over those rounds, with min and max.
    - REPORTABLE only if every design has >= 3 counted pairs at every resolution; otherwise
      INDICATIVE, with the counts printed.
    - Absolute latency / fps / memory = medians over counted measurements. The paper states the
      GPU, its power limit, and "real-time" = >= 30 fps streaming at 1920x1080 at that limit.

MODNET (PLAN R, tasks.md 2026-11-24; needs --modnet-repo and --modnet-ckpt)
    modnet      MODNet as the part I/II adapter runs it, timed from the GPU frame: bilinear
                resize to 512 short side (896x512 for both resolutions), Normalize(0.5, 0.5),
                modnet(x, True)[2], resize back.
    modnet_soc  the same prediction, THEN one soc_adaptation_iter step through modnet_part2's
                StepCtl (Adam --soc-lr 3e-5, betas (0.9, 0.99)), exactly as part II's online SOC.
                The per-clip backup copy is made once before timing. "state" = the backup's
                parameters + Adam's moments; trained params = all of MODNet's.
    The overhead of modnet_soc is paired within round against modnet, not RVM's stock.
    PLAN S3.4a variants (same pairing): modnet_soc_k5 / _k10 (one SOC step every 5 / 10 frames),
    modnet_soc_df (detail + fusion branches only), modnet_soc_bf16 (SOC step under bf16).

USAGE (from RVM-TTT\\tier_a)
    python bench_cost.py --out D:/.../rq6_cost_5070ti.json
    (H100: the same, --out rq6_cost_h100.json; checkpoints via --dataset)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork                                       # noqa: E402
from rvm_ttt.ttt_convgru import graft                                  # noqa: E402
from rvm_ttt.ttt_inplace import resolve_loss_kind                      # noqa: E402
from bench_measure import (GpuLog, ModnetBench, measure, nbytes,     # noqa: E402, F401
                           window_stats)

RESOLUTIONS = {"512x288": (288, 512, 1.0), "1920x1080": (1080, 1920, 0.25)}
SOC_VARIANTS = {"modnet_soc_k5": {"every": 5}, "modnet_soc_k10": {"every": 10},
                "modnet_soc_df": {"params": "detail_fusion"}, "modnet_soc_bf16": {"amp": "bf16"}}


class Tee:
    """Everything printed also goes to <out>_summary.txt (the author's standing rule)."""

    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def configs(dataset: str):
    j = lambda *p: os.path.join(dataset, *p)                            # noqa: E731
    c2 = j("ttt_run_inplace_corr", "ttt_step16500.pth")
    d = j("ttt_run_pixel", "ttt_step18000.pth")
    b = j("ttt_run_alpha", "ttt_step17500.pth")
    return {"stock": None,
            "B": ("decode4_add", b, 0.3),
            "C2_lr0": ("decode4_inplace", c2, 0.0),
            "C2": ("decode4_inplace", c2, 0.09),
            "D_lr0": ("decode4_pixel", d, 0.0),
            "D": ("decode4_pixel", d, 0.15)}


def build(cfg, args):
    if cfg is not None and cfg[0] == "modnet":
        mb = ModnetBench(args.modnet_repo, cfg[1], cfg[2], **(cfg[3] if len(cfg) > 3 else {}))
        return mb, mb.trained
    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    trained = 0
    if cfg is not None:
        point, ckpt, lr = cfg
        blob = torch.load(ckpt)
        kind = resolve_loss_kind(blob, None)
        kw = {"loss_kind": kind} if kind != "mse" else {}
        head = graft(model, point, inner_lr=lr, **kw)
        head.load_state_dict(blob["ttt_state_dict"])
        head.eval()
        trained = sum(p.numel() for p in head.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    if args.fp16:
        model = model.half()
    return model, trained


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=r"D:\Bach_Khoa\Thac_si\Dataset",
                    help="root holding ttt_run_alpha, ttt_run_inplace_corr, ttt_run_pixel")
    ap.add_argument("--configs", default="stock,B,C2_lr0,C2,D_lr0,D")
    ap.add_argument("--resolutions", default="512x288,1920x1080")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--pool", type=int, default=16, help="distinct frames cycled through")
    ap.add_argument("--fp16", action="store_true", help="half precision (evaluation used fp32)")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--gpu-index", type=int, default=0, help="nvidia-smi index of this GPU")
    ap.add_argument("--gpu-log", default=None, help="default: <out>_gpu.csv")
    ap.add_argument("--modnet-repo", default=None, help="PLAN R: enables modnet, modnet_soc")
    ap.add_argument("--modnet-ckpt", default=None)
    ap.add_argument("--soc-lr", type=float, default=3e-5, help="part II's pilot LR")
    ap.add_argument("--locked-mhz", default="", help="record only: the SM clock lock in force "
                    "(nvidia-smi -lgc), e.g. 1800; empty = not locked")
    ap.add_argument("--dry-run", action="store_true",
                    help="build each config, time 5 frames per resolution, print, exit")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.stdout = Tee(os.path.splitext(args.out)[0] + "_summary.txt")

    allc = configs(args.dataset)
    if args.modnet_repo and args.modnet_ckpt:
        allc["modnet"] = ("modnet", args.modnet_ckpt, 0.0)
        allc["modnet_soc"] = ("modnet", args.modnet_ckpt, args.soc_lr)
        for name, kw in SOC_VARIANTS.items():                       # PLAN S3.4a
            allc[name] = ("modnet", args.modnet_ckpt, args.soc_lr, kw)
    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    if set(names) - set(allc) or "stock" not in names:
        raise SystemExit(f"--configs must include stock, from {list(allc)}")
    for n in names:
        if allc[n] is not None and not os.path.exists(allc[n][1]):
            raise SystemExit(f"{n}: checkpoint not found: {allc[n][1]}")
    res = [r.strip() for r in args.resolutions.split(",") if r.strip()]
    torch.backends.cudnn.benchmark = False             # as in every evaluation run
    if args.rounds < 3:
        raise SystemExit("--rounds must be >= 3: reportable needs 3 counted pairs per design")
    print(f"[info] {torch.cuda.get_device_name()}, torch {torch.__version__}, "
          f"{'fp16' if args.fp16 else 'fp32'}; {args.rounds} rounds x {len(names)} configs x "
          f"{len(res)} resolutions; {args.warmup} warm-up + {args.frames} timed frames", flush=True)

    if args.dry_run:                                   # PLAN R: check before the rounds
        quick = argparse.Namespace(**{**vars(args), "warmup": 2, "frames": 5, "pool": 2})
        for n in names:
            model, tp = build(allc[n], args)
            for r in res:
                h, w, dr = RESOLUTIONS[r]
                m = measure(model, h, w, dr, quick)
                print(f"  [dry] {n:<10} {r:>9}: {m['median_ms']:7.2f} ms  peak {m['peak_mb']:7.1f} MB  "
                      f"state {m['state_kb']:9.1f} KB  +{tp:,} params", flush=True)
            del model
            torch.cuda.empty_cache()
        return 0

    runs = {n: {r: [] for r in res} for n in names}
    trained, windows = {}, []                          # (round, design, resolution, t0, t1)
    log = GpuLog(args.gpu_log or os.path.splitext(args.out)[0] + "_gpu.csv", args.gpu_index)
    try:
        for rnd in range(args.rounds):
            order = names[rnd % len(names):] + names[:rnd % len(names)]
            for n in order:
                model, trained[n] = build(allc[n], args)
                for r in res:
                    h, w, dr = RESOLUTIONS[r]
                    t0 = dt.datetime.now()
                    m = measure(model, h, w, dr, args)
                    windows.append((rnd, n, r, t0, dt.datetime.now()))
                    runs[n][r].append(m)
                    print(f"  round {rnd + 1}  {n:<7} {r:>9}: median {m['median_ms']:7.2f} ms  "
                          f"{m['fps_stream']:6.1f} fps  peak {m['peak_mb']:7.1f} MB", flush=True)
                del model
                torch.cuda.empty_cache()
    finally:
        samples = log.stop()

    limits = [s["limit_w"] for s in samples if s["limit_w"] is not None]
    full = max(limits) if limits else None
    check = {}                                          # (round, design, res) -> window stats
    for rnd, n, r, a, b in windows:
        check[(rnd, n, r)] = window_stats(samples, a, b, full)
        runs[n][r][rnd]["window"] = check[(rnd, n, r)]
    print(f"\n  full power limit in this run: {full} W "
          f"({sum(1 for c in check.values() if c['counts'])}/{len(check)} measurements count)")
    for (rnd, n, r), c in sorted(check.items()):
        if not c["counts"]:
            print(f"    excluded: round {rnd + 1} {n} {r}: {c['why']}")

    summary, short = {}, []
    ref_of = lambda n: ("modnet" if n.startswith("modnet_soc") and "modnet" in names  # noqa: E731
                        else "stock")
    for r in res:
        for n in names:
            ref = ref_of(n)
            st = runs[ref][r]
            ms = runs[n][r]
            use = [i for i in range(len(ms)) if check[(i, n, r)]["counts"]]
            pairs = [i for i in use if check[(i, ref, r)]["counts"]]
            if n != ref and len(pairs) < 3:
                short.append(f"{n} at {r}: {len(pairs)} counted pairs")
            src = use or list(range(len(ms)))
            ent = {k: round(statistics.median(ms[i][k] for i in src), 3)
                   for k in ms[0] if k != "window"}
            ratio = [ms[i]["median_ms"] / st[i]["median_ms"] - 1 for i in pairs]
            ent.update(rounds_median_ms=[round(m["median_ms"], 3) for m in ms],
                       counted_rounds=[i + 1 for i in use], paired_rounds=[i + 1 for i in pairs],
                       overhead_pct=round(100 * statistics.median(ratio), 2) if ratio else None,
                       overhead_pct_min=round(100 * min(ratio), 2) if ratio else None,
                       overhead_pct_max=round(100 * max(ratio), 2) if ratio else None,
                       peak_delta_mb=round(statistics.median(
                           ms[i]["peak_mb"] - st[i]["peak_mb"] for i in pairs), 2) if pairs else None,
                       trained_params=trained[n], overhead_vs=ref)
            summary.setdefault(r, {})[n] = ent

    reportable = full is not None and not short
    verdict = ("REPORTABLE: every design has >= 3 counted pairs at every resolution" if reportable
               else "INDICATIVE ONLY: " + ("no power-limit log" if full is None else "; ".join(short)))
    fmt = lambda v, f: "  n/a " if v is None else format(v, f)                # noqa: E731
    print(f"\n=== RQ6 cost at the full power limit ({full} W); overhead paired within round, "
          f"median [min, max] ===")
    for r in res:
        print(f"  {r}")
        for n, e in summary[r].items():
            print(f"    {n:<7} {e['median_ms']:7.2f} ms ({fmt(e['overhead_pct'], '+6.1f')}% "
                  f"[{fmt(e['overhead_pct_min'], '+.0f')}, {fmt(e['overhead_pct_max'], '+.0f')}], "
                  f"{len(e['paired_rounds'])} pairs)  stream {e['fps_stream']:6.1f} fps  "
                  f"throughput {e['fps_throughput']:6.1f} fps  peak {e['peak_mb']:7.1f} MB "
                  f"({fmt(e['peak_delta_mb'], '+.1f')})  state {e['state_kb']:8.1f} KB  "
                  f"+{e['trained_params']:,} params")
    print(f"  {verdict}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "host": platform.node(),
                   "precision": "fp16" if args.fp16 else "fp32", "rounds": args.rounds,
                   "locked_mhz": args.locked_mhz or None,
                   "warmup": args.warmup, "frames": args.frames, "configs": allc,
                   "gpu_log": log.path if log.proc else None, "gpu_log_fields":
                   [log.limit_field, log.field], "full_power_limit_w": full,
                   "verdict": verdict, "summary": summary, "runs": runs},
                  fh, indent=1, default=str)
    print(f"\n[ok] wrote {args.out}")
    if args.locked_mhz:
        print("REMINDER: the GPU clock is still locked. Unlock it now (admin): nvidia-smi -rgc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
