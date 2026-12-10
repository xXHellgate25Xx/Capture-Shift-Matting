"""Measurement helpers for bench_cost.py (moved out of it unchanged by PLAN S3.1c, tasks.md
2026-12-03, to keep bench_cost.py under 500 lines), plus:
    - p95 latency in every measurement (latency_stats);
    - ModnetBench variants for the lighter online SOC of PLAN S3.4a: one SOC step every `every`
      frames, `params` = all | detail_fusion, `amp` = none | bf16 (modnet_part2's own helpers,
      so the timed step is exactly the evaluated one).
"""

from __future__ import annotations

import copy
import datetime as dt
import statistics
import subprocess
import sys
import time

import torch

SLOWDOWN = 0x8 | 0x20 | 0x40 | 0x80       # HW slowdown, SW/HW thermal, HW power brake
POWER_CAP = 0x4                           # SW power cap: reported, not excluded
LIMIT_FRACTION = 0.5                      # counts if enforced limit >= 50% of the run's max


class GpuLog:
    """nvidia-smi in the background; samples are matched to measurement windows afterwards."""

    def __init__(self, path: str, index: int, interval_ms: int = 500) -> None:
        self.path, self.proc, self.field, self.limit_field = path, None, None, None
        base = ["nvidia-smi", "-i", str(index), "--format=csv,noheader,nounits"]
        for limit in ("enforced.power.limit", "power.limit"):
            for field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
                q = f"--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,{limit},{field}"
                try:
                    r = subprocess.run(base + [q], capture_output=True, text=True, timeout=20)
                    ok = r.returncode == 0 and _num(r.stdout.split(",")[4]) is not None
                except (OSError, subprocess.TimeoutExpired, IndexError):
                    ok = False
                if ok:
                    self.field, self.limit_field = field, limit
                    self.fh = open(path, "w", encoding="utf-8")
                    self.proc = subprocess.Popen(base + [q, "-lms", str(interval_ms)],
                                                 stdout=self.fh, stderr=subprocess.DEVNULL)
                    break
            if self.proc:
                break
        print("[gpu-log] " + (f"logging {self.limit_field} + {self.field} -> {path}" if self.proc
                              else "nvidia-smi or its power limit unavailable: NO LOG, result "
                                   "will be INDICATIVE"), flush=True)

    def stop(self):
        samples = []
        if not self.proc:
            return samples
        self.proc.terminate()
        self.proc.wait(timeout=20)
        self.fh.close()
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                p = [x.strip() for x in line.split(",")]
                try:
                    samples.append({"t": dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f"),
                                    "sm_mhz": float(p[1]), "temp_c": float(p[2]),
                                    "power_w": _num(p[3]), "limit_w": _num(p[4]),
                                    "reasons": int(p[5], 16)})
                except (ValueError, IndexError):
                    continue
        return samples


def _num(x: str):
    x = x.strip()
    try:
        return float(x)
    except ValueError:
        return None                       # "[N/A]", "N/A", "[Not Supported]"


def window_stats(samples, t0, t1, full_limit):
    w = [s for s in samples if t0 <= s["t"] <= t1]
    if not w or full_limit is None:
        return {"samples": len(w), "counts": False, "why": "no log" if not w else "no power limit"}
    low = [s for s in w if s["limit_w"] is None or s["limit_w"] < LIMIT_FRACTION * full_limit]
    bad = [s for s in w if s["reasons"] & SLOWDOWN]
    why = "; ".join(x for x in (
        f"power limit below {LIMIT_FRACTION * full_limit:.1f} W in {len(low)}/{len(w)} samples"
        if low else "",
        f"slowdown flags {sorted({hex(s['reasons'] & SLOWDOWN) for s in bad})}" if bad else "") if x)
    pw = [s["power_w"] for s in w if s["power_w"] is not None]
    return {"samples": len(w), "counts": not low and not bad, "why": why,
            "limit_w_min": min((s["limit_w"] for s in w if s["limit_w"] is not None), default=None),
            "power_w_median": statistics.median(pw) if pw else None,
            "sm_mhz_median": statistics.median(s["sm_mhz"] for s in w),
            "temp_c_max": max(s["temp_c"] for s in w),
            "power_cap_share": round(sum(1 for s in w if s["reasons"] & POWER_CAP) / len(w), 3)}


class ModnetBench:
    """MODNet, optionally with online SOC, for measure_modnet (PLAN R)."""

    def __init__(self, repo: str, ckpt: str, lr: float, every: int = 1, params: str = "all",
                 amp: str = "none") -> None:
        sys.path.insert(0, repo)
        from src.models.modnet import MODNet
        from src.trainer import soc_adaptation_iter
        from modnet_part2 import StepCtl, soc_trainable
        net = MODNet(backbone_pretrained=False)
        sd = torch.load(ckpt, map_location="cuda")
        net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        self.net = net.cuda().eval()
        self.every, self.amp, self.t = every, amp, 0
        n_train = soc_trainable(self.net, params) if lr > 0 else 0
        self.dp = torch.nn.DataParallel(self.net)          # soc_adaptation_iter needs .module
        self.soc = soc_adaptation_iter if lr > 0 else None
        self.ctl = StepCtl(self.dp.parameters(), lr) if lr > 0 else None
        self.backup = copy.deepcopy(self.dp) if lr > 0 else None
        self.trained = n_train

    def step(self, frame: torch.Tensor) -> torch.Tensor:
        """One streaming frame (1, 3, h, w) in [0, 1] -> alpha (1, 1, h, w)."""
        h, w = frame.shape[-2:]
        rh, rw = (512, int(w / h * 512)) if w >= h else (int(h / w * 512), 512)
        x = (torch.nn.functional.interpolate(frame, size=(rh - rh % 32, rw - rw % 32),
                                             mode="bilinear", align_corners=False) - 0.5) / 0.5
        self.net.eval()
        with torch.no_grad():                               # predict frame t first (causal)
            m = torch.nn.functional.interpolate(self.net(x, True)[2], size=(h, w),
                                                mode="bilinear", align_corners=False)
        if self.soc is not None and self.t % self.every == 0:   # then one SOC step on frame t
            from modnet_part2 import soc_step
            soc_step(self.soc, self.dp, self.backup, self.ctl, x, self.amp)
        self.t += 1
        return m

    def state_bytes(self) -> int:
        if self.ctl is None:
            return 0
        n = sum(nbytes(p.data) for p in self.backup.parameters())
        for st in self.ctl.opt.state.values():
            n += sum(nbytes(v) for v in st.values() if torch.is_tensor(v))
        return n


def nbytes(obj) -> int:
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(o) for o in obj)
    return 0


def latency_stats(lat, thr, peak, before, state) -> dict:
    """Per-measurement statistics. Latency is per frame (CUDA events, synchronised per frame);
    streaming fps = 1000 / MEAN latency; median and the 90/95/99th percentiles are reported."""
    q = sorted(lat)
    pct = lambda p: q[min(len(q) - 1, int(p * len(q)))]                 # noqa: E731
    return {"median_ms": statistics.median(lat), "p90_ms": pct(0.90), "p95_ms": pct(0.95),
            "p99_ms": pct(0.99), "mean_ms": statistics.fmean(lat),
            "fps_stream": 1000.0 / statistics.fmean(lat), "fps_throughput": thr,
            "peak_mb": peak / 2**20, "activation_mb": (peak - before) / 2**20,
            "state_kb": state / 1024}


def measure_modnet(mb, h, w, args):
    """measure() for ModnetBench: same frames, timing and statistics."""
    g = torch.Generator(device="cuda").manual_seed(0)
    frames = torch.rand(args.pool, 1, 3, h, w, device="cuda", generator=g)
    for i in range(args.warmup):
        mb.step(frames[i % args.pool])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    lat = []
    for i in range(args.frames):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        mb.step(frames[i % args.pool])
        e.record()
        torch.cuda.synchronize()
        lat.append(s.elapsed_time(e))
    peak = torch.cuda.max_memory_allocated()
    state = mb.state_bytes()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(args.frames):
        mb.step(frames[i % args.pool])
    torch.cuda.synchronize()
    thr = args.frames / (time.perf_counter() - t0)
    del frames
    return latency_stats(lat, thr, peak, before, state)


def measure(model, h, w, dr, args):
    if isinstance(model, ModnetBench):
        return measure_modnet(model, h, w, args)
    dtype = torch.float16 if args.fp16 else torch.float32
    g = torch.Generator(device="cuda").manual_seed(0)
    frames = torch.rand(args.pool, 1, 3, h, w, device="cuda", dtype=dtype, generator=g)
    rec = [None] * 4
    with torch.no_grad():
        for i in range(args.warmup):
            _, _, *rec = model(frames[i % args.pool], *rec, downsample_ratio=dr)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        lat = []
        for i in range(args.frames):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            _, _, *rec = model(frames[i % args.pool], *rec, downsample_ratio=dr)
            e.record()
            torch.cuda.synchronize()
            lat.append(s.elapsed_time(e))
        peak = torch.cuda.max_memory_allocated()
        state = nbytes(rec)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(args.frames):
            _, _, *rec = model(frames[i % args.pool], *rec, downsample_ratio=dr)
        torch.cuda.synchronize()
        thr = args.frames / (time.perf_counter() - t0)
    del frames
    return latency_stats(lat, thr, peak, before, state)
