"""Part II of Paper 1 on MODNet: SOC, SOC as an online test-time update, and the fitted-base
control (tasks.md 2026-11-22, PLAN K).

MODES
    pilot     choose soc_online's LR on RVM's own pilot: the 10 clips the C2 sweep staged
              (--spectrum = its work dir: in_degraded = blur 3.02 = L3, in_clean = L0;
              --truth = tier_a_sd), disjoint from the 24 evaluation subjects; grid --lr-grid;
              best R_blur with R_clean <= 1.00; PROCEED if R_blur < 0.98.
    ladder    run arms on one ladder and write run_arms-format JSON (+ run_arms.analyse and
              the MODNet rule). Arms:
                stock        the base weights (--base), no update
                capacity     soc_online at LR 0 (= stock exactly; a wiring check)
                soc_online   per clip: a fresh copy of the base, backup = the clip-start weights,
                             frame t predicted, then ONE SOC step on frame t (causal, label-free)
                ascent       soc_online with every gradient negated before the Adam step
                random       soc_online with every gradient replaced by a random direction of
                             the same per-tensor norm before the Adam step
                soc_offline  MODNet's published SOC, transductive: every 10th frame of all the
                             ladder's clip-variants, 10 epochs, Adam 1e-5 (0.9, 0.99), backup
                             re-copied each epoch; then the adapted weights are evaluated
              Lighter online SOC (PLAN S3.4a, tasks.md 2026-12-03; defaults = the original arm,
              bit for bit): --soc-every k (one SOC step every k frames, after frame 0, k, 2k..),
              --soc-params detail_fusion (backbone and semantic branch frozen: only the detail
              and fusion branches adapt), --amp bf16 (the SOC step under bfloat16 autocast; the
              prediction stays fp32; bf16 needs no loss scaling, which soc_adaptation_iter's
              own backward() leaves no room for). A non-default variant is appended to --tag.
              --max-clips N runs the first N clip-variants only (a smoke test: no analysis).
    finetune  FT0-MODNet: supervised fine-tuning on RVM's FT0 data (train_ttt loaders),
              MODNet's own supervised objective with a trimap made from alpha (unknown band =
              10 px each side of 0.01 < alpha < 0.99), Adam --ft-lr (1e-4), 20,000 steps, one
              frame per step, no blur, seed 0.
              PLAN M (default): --train decoder (backbone frozen, every BatchNorm kept in
              eval, RVM's FT0 recipe) and --select pilot: every --pilot-every steps the 10
              pilot clips are scored at L3 and L0; checkpoint = lowest L3 MAD among
              checkpoints with L0 MAD <= stock's. GATE: such a checkpoint exists (exit 2 if
              not). The 38 validation windows are logged at every check, not used.
              PLAN K's first attempt = --train all --select val (whole network, BN in train
              mode inside MODNet's step, lowest validation MAD at blur 3.02).

MODNet's code (Apache-2.0) is imported from --modnet-repo, never copied: the SOC and supervised
steps are its own soc_adaptation_iter / supervised_training_iter. The ascent and random
controls only change the gradients that its own optimizer.step() applies (StepCtl below).
Pre- and post-processing are run_stock_models.MODNetAdapter's (the published demo pipeline).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from run_arms import analyse, full_metric_fns, p_one_sided                # noqa: F401
from run_stock_models import METRICS, MODNetAdapter
from validate_spectrum import clip_dirs, log, score
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD     # noqa: E402

PILOT = ["0007", "0024", "0049", "0073", "0097", "0009", "0027", "0051", "0075", "0099"]
ONLINE_ARMS = {"capacity": None, "soc_online": None, "ascent": "ascent", "random": "random"}
NAMES = {"capacity": "capacity", "soc_online": "arm2", "ascent": "arm6a_ascent",
         "random": "arm6e_random", "stock": "stock", "soc_offline": "soc_offline"}
SOC_PARAMS = ("all", "detail_fusion")
AMP = {"none": None, "bf16": torch.bfloat16}


def soc_trainable(net, mode: str) -> int:
    """detail_fusion: freeze the backbone and the semantic (lr) branch, so SOC's backward pass
    stops at the detail and fusion branches. StepCtl keeps only parameters that require grad.
    Returns the number of trainable parameters."""
    if mode == "detail_fusion":
        for m in (net.backbone, net.lr_branch):
            for p in m.parameters():
                p.requires_grad_(False)
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def soc_step(fn, dp, backup, ctl, x, amp: str = "none") -> None:
    """One SOC iteration, optionally under autocast (bf16)."""
    if AMP[amp] is None:
        fn(dp, backup, ctl, x)
        return
    with torch.autocast("cuda", dtype=AMP[amp]):
        fn(dp, backup, ctl, x)


def variant_suffix(args) -> str:
    s = "" if args.soc_every == 1 else f"_k{args.soc_every}"
    s += "" if args.soc_params == "all" else "_df"
    return s + ("" if args.amp == "none" else f"_{args.amp}")


class StepCtl:
    """An optimizer handed to MODNet's own iteration functions; for the controls it edits the
    gradients just before the Adam step."""

    def __init__(self, params, lr: float, mode=None, seed: int = 0, betas=(0.9, 0.99)) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=lr, betas=betas)
        self.mode = mode
        self.gen = torch.Generator(device="cuda").manual_seed(seed)

    def zero_grad(self) -> None:
        self.opt.zero_grad()

    def step(self) -> None:
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                if self.mode == "ascent":
                    p.grad.neg_()
                elif self.mode == "random":
                    r = torch.randn(p.grad.shape, generator=self.gen, device=p.grad.device)
                    p.grad.copy_(r * (p.grad.norm() / r.norm().clamp_min(1e-30)))
        self.opt.step()


class Runner:
    def __init__(self, args) -> None:
        self.args = args
        self.ad = MODNetAdapter(args.modnet_repo, args.base)
        self.dp = nn.DataParallel(self.ad.net)            # soc_adaptation_iter needs .module
        from src.trainer import soc_adaptation_iter, supervised_training_iter
        self.soc_iter, self.sup_iter = soc_adaptation_iter, supervised_training_iter
        self.base_sd = copy.deepcopy(self.ad.net.state_dict())
        self.mets, self.extra = (MetricMAD(), MetricMSE(), MetricDTSSD()), full_metric_fns()
        if args.mode == "ladder":
            self.n_trainable = soc_trainable(self.ad.net, args.soc_params)

    def reset(self) -> None:
        self.ad.net.load_state_dict(self.base_sd)
        self.ad.net.eval()

    def frames(self, com_dir):
        for name in sorted(os.listdir(com_dir)):
            yield cv2.cvtColor(cv2.imread(os.path.join(com_dir, name), cv2.IMREAD_COLOR),
                               cv2.COLOR_BGR2RGB)

    def write(self, m, out_dir, i) -> None:
        cv2.imwrite(os.path.join(out_dir, f"{i:04d}.png"),
                    (np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8))

    def run_clip(self, com_dir, out_dir, arm, lr) -> None:
        """One clip; for the online arms the weights are reset at the start (episodic)."""
        os.makedirs(out_dir, exist_ok=True)
        online = arm in ONLINE_ARMS
        if online:
            self.reset()
            ctl = StepCtl(self.dp.parameters(), 0.0 if arm == "capacity" else lr,
                          ONLINE_ARMS[arm], seed=self.args.seed)
            backup = copy.deepcopy(self.dp)
        for i, rgb in enumerate(self.frames(com_dir)):
            self.ad.net.eval()
            self.write(self.ad.matte(rgb), out_dir, i)    # predict frame t first (causal)
            if online and i % self.args.soc_every == 0:
                soc_step(self.soc_iter, self.dp, backup, ctl, self.ad.preprocess(rgb).cuda(),
                         self.args.amp)
        self.ad.net.eval()

    def score_clip(self, truth_root, subset, m_i, out_dir, warmup) -> dict:
        true_dir = os.path.join(truth_root, subset, m_i["source_clip"], "pha")
        s = score(true_dir, out_dir, *self.mets, warmup=warmup, per_frame=True, extra=self.extra)
        return {"clip": m_i["clip"], "level": m_i["level"], "pair_key": m_i["source_clip"],
                "fg": m_i.get("foreground_clip"), **{m: s[m] for m in METRICS},
                "per_frame_mad": s["_per_frame"]["mad"]}

    def offline_soc(self, spectrum, subset, clips) -> None:
        """MODNet's published SOC on every 10th frame of the ladder; leaves the weights adapted."""
        self.reset()
        imgs = []
        for c in clips:
            names = sorted(os.listdir(os.path.join(spectrum, subset, c, "com")))[::10]
            imgs += [os.path.join(spectrum, subset, c, "com", n) for n in names]
        opt = StepCtl(self.dp.parameters(), 1e-5)
        rng = random.Random(self.args.seed)
        for epoch in range(10):
            backup = copy.deepcopy(self.dp)
            rng.shuffle(imgs)
            for path in imgs:
                rgb = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                self.soc_iter(self.dp, backup, opt, self.ad.preprocess(rgb).cuda())
            log(f"  [soc_offline] epoch {epoch + 1}/10 over {len(imgs)} frames")
        self.ad.net.eval()


def load_ladder(spectrum, truth):
    with open(os.path.join(spectrum, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    meta = {c["clip"]: c for c in man["clips"]}
    fg_of = {c["source_clip"]: c["foreground_clip"] for c in man["clips"]
             if c.get("foreground_clip")}
    clips = clip_dirs(os.path.join(spectrum, man["subset"]))
    return man, meta, fg_of, truth or man["truth_root"], clips


def modnet_rule(an: dict) -> str:
    """(a) of PLAN K: shift-specific (paired and clustered p < 0.05) AND ascent, random > 1 pt."""
    lt, cl = an.get("level_test", {}), an.get("level_test_clustered", {})
    shift = lt.get("p_one_sided", 1) < 0.05 and cl.get("p_one_sided", 1) < 0.05
    sab = an.get("sabotage_minus_arm2", {})
    iso = all(sab.get(a, -1) > 0.01 for a in ("arm6a_ascent", "arm6e_random"))
    verdict = "GOOD" if shift and iso else "BAD"
    return (f"{verdict}: shift-specific {shift}, ascent/random > 1 pt {iso}, "
            f"paired p {lt.get('p_one_sided')}, clustered p {cl.get('p_one_sided')}")


def mode_ladder(args, R) -> dict:
    man, meta, fg_of, truth_root, clips = load_ladder(args.spectrum, args.truth)
    subset, arms = man["subset"], {}
    clips = clips[:args.max_clips] if args.max_clips else clips
    tag = args.tag + variant_suffix(args)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        pred_root = args.spectrum.rstrip("/\\") + f"_pred_modnet2_{tag}_{arm}"
        t0, rows = time.time(), []
        if arm == "soc_offline":
            R.offline_soc(args.spectrum, subset, clips)
        for i, c in enumerate(clips, 1):
            out = os.path.join(pred_root, subset, c, "pha")
            if arm in ("stock", "soc_offline"):
                if arm == "stock":
                    R.reset()
                R.run_clip(os.path.join(args.spectrum, subset, c, "com"), out, "none", 0.0)
            else:
                R.run_clip(os.path.join(args.spectrum, subset, c, "com"), out, arm, args.lr)
            rows.append(R.score_clip(truth_root, subset, meta[c], out, args.warmup))
            if i % 24 == 0 or i == len(clips):
                lv = meta[c]["level"]
                log(f"  [{arm}] {i}/{len(clips)}  last L{lv} MAD {rows[-1]['mad']:.3f}")
        arms[NAMES[arm]] = {"arm": arm, "rows": rows, "seconds": round(time.time() - t0, 1)}
    res = {"model": "modnet", "base": args.base, "condition": man["condition"],
           "spectrum": args.spectrum, "lr": args.lr, "warmup": args.warmup, "arms": arms,
           "soc_every": args.soc_every, "soc_params": args.soc_params, "amp": args.amp,
           "trainable_params": R.n_trainable, "tag": tag, "max_clips": args.max_clips}
    if "stock" in arms and not args.max_clips:
        if "capacity" not in arms:       # run_arms.analyse needs it; LR 0 = stock by construction
            arms["capacity"] = dict(arms["stock"], arm="capacity (= stock, LR 0, not run)")
        res["analysis"] = analyse(arms, fg_of)
        if "arm2" in arms:
            res["modnet_rule"] = modnet_rule(res["analysis"])
            log(f"  MODNET RULE: {res['modnet_rule']}")
    return res


def pilot_eval(R, root: str, truth: str, pred_root: str, arm: str = "none", lr: float = 0.0,
               warmup: int = 10) -> dict:
    """MAD per pilot clip on the C2 sweep's staged frames: L3 = in_degraded (blur 3.02),
    L0 = in_clean; truth from tier_a_sd. arm "none" = the current weights, no update."""
    with open(os.path.join(truth, "manifest.json"), encoding="utf-8") as fh:
        subset = json.load(fh)["subset"]
    out = {}
    for lv, sub in ((3, "in_degraded"), (0, "in_clean")):
        out[f"L{lv}"] = {}
        for c in PILOT:
            com = os.path.join(root, sub, subset, c, "com")
            if not os.path.isdir(com):
                raise SystemExit(f"pilot clip missing: {com}")
            pred = os.path.join(pred_root, f"L{lv}", subset, c, "pha")
            R.run_clip(com, pred, arm, lr)
            out[f"L{lv}"][c] = score(os.path.join(truth, subset, c, "pha"), pred,
                                     *R.mets, warmup=warmup)["mad"]
    return out


def mean(d: dict) -> float:
    return sum(d.values()) / len(d)


def mode_pilot(args, R) -> dict:
    pred_root = os.path.splitext(args.out)[0] + "_pred"
    out, per, grid = {}, {}, [float(x) for x in args.lr_grid.split(",")]
    for lr in [0.0] + grid:
        per[str(lr)] = pilot_eval(R, args.spectrum, args.truth, pred_root,
                                  "capacity" if lr == 0 else "soc_online", lr, args.warmup)
        mads = {3: mean(per[str(lr)]["L3"]), 0: mean(per[str(lr)]["L0"])}
        out[str(lr)] = mads
        log(f"  [pilot] lr {lr:g}: L3 {mads[3]:.4f}  L0 {mads[0]:.4f}")
    st = out["0.0"]
    table = {k: {"R_blur": v[3] / st[3], "R_clean": v[0] / st[0],
                 "wins_L3": sum(per[k]["L3"][c] < per["0.0"]["L3"][c] for c in PILOT)}
             for k, v in out.items() if k != "0.0"}
    ok = {k: t for k, t in table.items() if t["R_clean"] <= 1.0}
    best = min(ok, key=lambda k: ok[k]["R_blur"]) if ok else None
    proceed = best is not None and ok[best]["R_blur"] < 0.98
    log(f"  PILOT: best lr {best}, PROCEED {proceed}")
    return {"pilot_root": args.spectrum, "truth": args.truth, "pilot_subjects": PILOT,
            "stock": st, "table": table, "per_clip": per, "best_lr": best, "proceed": proceed}


def trimap_of(alpha: torch.Tensor, side: int = 10) -> torch.Tensor:
    """0 = background, 1 = foreground, 0.5 = unknown band of `side` px each side."""
    k = 2 * side + 1
    some = (alpha > 0.01).float()
    full = (alpha > 0.99).float()
    dil = F.max_pool2d(some, k, 1, side)
    ero = 1.0 - F.max_pool2d(1.0 - full, k, 1, side)
    tri = ero.clone()
    tri[(dil - ero) > 0] = 0.5
    return tri


def to_modnet(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def prepare_training(R, train: str, lr: float):
    """decoder: the backbone frozen and every BatchNorm kept in eval (RVM's FT0 recipe);
    MODNet's supervised_training_iter calls modnet.train(), so the wrapper's train() is a
    no-op. all: PLAN K's first attempt (whole network, BN in train mode)."""
    net = R.ad.net
    if train == "decoder":
        bb = {id(p) for p in net.backbone.parameters()}
        for p in net.backbone.parameters():
            p.requires_grad_(False)
        params = [p for p in net.parameters() if id(p) not in bb]
        net.eval()
        R.dp.train = lambda mode=True: R.dp
    else:
        params = list(R.dp.parameters())
    return torch.optim.Adam(params, lr=lr)


def mode_finetune(args, R) -> dict:
    import train_ttt
    from train_aug import motion_blur
    from train_ttt import VAL_SEED, composite, make_loaders
    for k, v in dict(resolution=512, seq_length=8, resolution_hw=[288, 512], batch_size=1,
                     num_workers=4, val_per_clip=2, no_static_affine=False,
                     val_batches=38).items():
        setattr(args, k, v)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train_loader, valid_loader = make_loaders(args)
    size = tuple(MODNetAdapter.preprocess(np.zeros((288, 512, 3), np.uint8)).shape[-2:])
    opt = prepare_training(R, args.train, args.ft_lr)
    pilot = args.select == "pilot"
    every = args.pilot_every if pilot else args.val_every
    ppred = os.path.join(args.out_dir, "pilot_pred")

    def predict(src):                                   # (1, 3, 288, 512) in [0, 1]
        x = (to_modnet(src, size) - 0.5) / 0.5
        return to_modnet(R.dp(x, True)[2], src.shape[-2:])

    @torch.no_grad()
    def validate(blur=3.02):
        R.ad.net.eval()
        st, py = torch.get_rng_state(), random.getstate()
        torch.manual_seed(VAL_SEED)
        random.seed(VAL_SEED)
        mads = []
        for i, (fgr, pha, bgr) in enumerate(valid_loader):
            if i >= args.val_batches:
                break
            src = motion_blur(composite(fgr.cuda(), pha.cuda(), bgr.cuda()), blur)
            for t in range(src.shape[1]):
                p = predict(src[:, t])
                mads.append(float((p - pha.cuda()[:, t]).abs().mean() * 1e3))
        torch.set_rng_state(st)
        random.setstate(py)
        return sum(mads) / len(mads)

    def check(step):
        h = {"step": step, "val_blur": validate(), "val_clean": validate(0.0)}
        if pilot:
            pe = pilot_eval(R, args.pilot_root, args.pilot_truth, ppred, warmup=args.warmup)
            h.update(pilot_L3=mean(pe["L3"]), pilot_L0=mean(pe["L0"]), pilot_per_clip=pe)
        return h

    hist, best = [check(0)], None
    log(f"[finetune] BASELINE (stock MODNet), train {args.train}, select {args.select}, "
        f"LR {args.ft_lr:g}: validation (38 windows) blur {hist[0]['val_blur']:.4f}, clean "
        f"{hist[0]['val_clean']:.4f}" + (f"; pilot L3 {hist[0]['pilot_L3']:.4f}, L0 "
                                         f"{hist[0]['pilot_L0']:.4f}" if pilot else ""))
    step, t0 = 0, time.time()
    while step < args.steps:
        for fgr, pha, bgr in train_loader:
            if step >= args.steps:
                break
            img = composite(fgr.cuda(), pha.cuda(), bgr.cuda())[:, 0]
            a = to_modnet(pha.cuda()[:, 0], size)
            R.sup_iter(R.dp, opt, (to_modnet(img, size) - 0.5) / 0.5, trimap_of(a), a)
            step += 1
            if step % every == 0 or step == args.steps:
                h = check(step)
                hist.append(h)
                if pilot:
                    eligible = h["pilot_L0"] <= hist[0]["pilot_L0"]
                    better = eligible and (best is None or h["pilot_L3"] < best["pilot_L3"])
                else:
                    better = best is None or h["val_blur"] < best["val_blur"]
                tag = ""
                if better:
                    best, tag = h, "  <- best"
                    torch.save(R.ad.net.state_dict(), os.path.join(args.out_dir, "ft0_modnet.pth"))
                speed = step / (time.time() - t0)
                extra = (f"  pilot L3 {h['pilot_L3']:.4f} L0 {h['pilot_L0']:.4f}"
                         f"{'' if eligible else ' (L0 > stock)'}" if pilot else "")
                log(f"  step {step:>6}  {speed:.1f} it/s  val blur {h['val_blur']:.4f}  "
                    f"clean {h['val_clean']:.4f}{extra}{tag}")
    gate = (best is not None) if pilot else None
    if pilot:
        log(f"[finetune] GATE (a checkpoint with pilot L0 <= stock's {hist[0]['pilot_L0']:.4f}): "
            + (f"PASS, step {best['step']}, pilot L3 {best['pilot_L3']:.4f} (stock "
               f"{hist[0]['pilot_L3']:.4f}), L0 {best['pilot_L0']:.4f}" if gate else
               "FAIL, no ft0_modnet.pth written"))
    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as fh:
        json.dump({"history": hist, "best": best, "gate": gate,
                   "args": {k: str(v) for k, v in vars(args).items()}}, fh, indent=1)
    return {"best": best, "gate": gate, "history": hist}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pilot", "ladder", "finetune"])
    ap.add_argument("--modnet-repo", required=True)
    ap.add_argument("--base", required=True, help="the webcam ckpt or ft0_modnet.pth")
    ap.add_argument("--spectrum", default=None)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--arms", default="stock,soc_online,ascent,random,soc_offline")
    ap.add_argument("--lr", type=float, default=None, help="soc_online LR (from the pilot)")
    ap.add_argument("--lr-grid", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    ap.add_argument("--tag", default="stock", help="names the prediction folders")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=None, help="finetune: matting-data")
    ap.add_argument("--partition", default="foreground_partition.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--val-every", type=int, default=500, help="finetune --select val only")
    ap.add_argument("--train", default="decoder", choices=["decoder", "all"])
    ap.add_argument("--select", default="pilot", choices=["pilot", "val"])
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--pilot-every", type=int, default=1000)
    ap.add_argument("--pilot-root", default=None, help="finetune: the C2 sweep dir")
    ap.add_argument("--pilot-truth", default=None, help="finetune: tier_a_sd")
    ap.add_argument("--out-dir", default=None, help="finetune: where ft0_modnet.pth goes")
    ap.add_argument("--soc-every", type=int, default=1, help="ladder: SOC step every k frames")
    ap.add_argument("--soc-params", default="all", choices=SOC_PARAMS)
    ap.add_argument("--amp", default="none", choices=list(AMP))
    ap.add_argument("--max-clips", type=int, default=0, help="ladder smoke test: first N clips")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.soc_every < 1:
        raise SystemExit("--soc-every must be >= 1")
    if args.mode == "pilot" and not (args.spectrum and args.truth):
        raise SystemExit("--mode pilot needs --spectrum (the C2 sweep dir) and --truth (tier_a_sd)")
    if args.mode == "ladder" and args.lr is None and set(args.arms.split(",")) & set(ONLINE_ARMS):
        raise SystemExit("--lr is required for the online arms (take it from the pilot)")
    if args.mode == "finetune":
        if args.select == "pilot" and not (args.pilot_root and args.pilot_truth):
            raise SystemExit("--select pilot needs --pilot-root and --pilot-truth")
        os.makedirs(args.out_dir, exist_ok=True)
        import train_ttt
        train_ttt.assert_no_leak(args.data_root, args.partition)
    torch.manual_seed(args.seed)
    R = Runner(args)
    run = {"pilot": mode_pilot, "ladder": mode_ladder, "finetune": mode_finetune}[args.mode]
    res = run(args, R)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    log(f"[ok] {args.out}")
    return 2 if res.get("gate") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
