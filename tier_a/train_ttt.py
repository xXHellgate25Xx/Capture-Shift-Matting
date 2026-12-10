"""Train the TTT layer's outer loop with the RVM backbone frozen.

WHY THIS EXISTS
    Measured 2026-09-25: grafting `TTTConvGRU` with its projections at random
    initialisation costs +127% MAD against stock RVM **with the inner loop provably off**
    (`max|dW|` = 0). The damage is entirely the untrained outer parameters, and no learning
    rate repairs a random projection. Arm 2 is not runnable until these ~62k parameters are
    learned.

WHAT IS TRAINED
    Only the grafted module: `theta_k`, `theta_v`, `theta_q`, `w0`, `b0`, `norm`,
    `out_proj`, `gate`. Every RVM parameter is frozen -- that is the premise of the RQ3
    claim, since RVM's ConvGRU state is already O(1) and adaptivity is the only
    justification for the graft.

    Trained with the **inner loop active**. That is what makes this test-time training
    rather than an adapter: the outer parameters learn to make the inner update useful, so
    backpropagation runs *through* it. Training at `inner_lr=0` and testing above it would
    be a train/test mismatch.

THE LEAK GUARD
    The Tier-A spectrum is built from VideoMatte240K's train split. This refuses to start
    if any staged training clip appears in `foreground_partition.json`'s `heldout` list --
    a check, not a convention, because the failure it prevents is silent and fatal to every
    arm-2 number.

TWO SUBTLETIES THAT ARE EASY TO GET WRONG
    1. **The backbone stays in eval() while the grafted module is in train().** RVM
       contains BatchNorm; putting the whole model in train mode would update running
       statistics even with `requires_grad=False`, quietly altering the frozen baseline.
       `TTTConvGRU` needs `training=True` for `create_graph`, so the two modes are set
       separately.
    2. **Mixed precision is OFF by default.** The inner loop already diverges at
       `inner_lr=10` in fp32 (`max|dW|` goes NaN); fp16 gradients through a per-frame
       autograd.grad are an unnecessary second way to lose the run. Enable with `--amp`
       once the loss curve is known to be stable.

ON RVM'S AUGMENTATION, WHICH INCLUDES NOISE AND BLUR
    `VideoMatteTrainAugmentation` sets `prob_noise=0.1` and `prob_blur=0.02`. It is used
    here unchanged, because it is what stock RVM was trained with and disabling it would
    handicap the grafted layer relative to the backbone it must cooperate with.

    The consequence is a framing correction, not a code change: the capture-shift axis
    cannot be described as "shift the model has never seen". It must be "shift severe
    enough to degrade the model despite its training augmentation" -- which the measured
    monotone degradation supports, and which is the stronger claim anyway.

USAGE
    python train_ttt.py --data-root D:/.../matting-data --steps 200      # smoke test
    python train_ttt.py --data-root D:/.../matting-data --steps 20000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from typing import Dict

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork                                        # noqa: E402
from train_loss import matting_loss                                     # noqa: E402
from dataset.videomatte import (VideoMatteDataset,                      # noqa: E402
                                VideoMatteTrainAugmentation,
                                VideoMatteValidAugmentation)
from dataset.augmentation import (MotionAugmentation, TrainFrameSampler,   # noqa: E402
                                 ValidFrameSampler)
from rvm_ttt.ttt_convgru import graft                                   # noqa: E402


_LOG_FILE = None
VAL_SEED = 0  # seeds every validation pass: stock and trained see identical inputs


def log(msg: str) -> None:
    """Print immediately, and mirror to disk if a log file has been opened.

    Mirroring is not a nicety for a run this long. stdout lives only in the terminal that
    launched it, so a crash, a Ctrl-C or a closed window at minute 60 of a 70-minute run
    leaves no record of the curve that was building. The file is flushed per line for the
    same reason the print is.
    """
    print(msg, flush=True)
    if _LOG_FILE is not None:
        _LOG_FILE.write(msg + "\n")
        _LOG_FILE.flush()


def save_history(out_dir: str, payload: dict) -> None:
    """Rewrite history.json in place.

    Called at every logging interval rather than once at the end, so an interrupted run
    still leaves a readable loss and gradient curve. Writing the whole file each time is
    wasteful and irrelevant at this size.
    """
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def assert_no_leak(data_root: str, partition_path: str) -> None:
    """Refuse to train on anything the arms are scored on.

    Checked rather than assumed: the contamination is invisible at training time and
    invalidates every arm-2 number afterwards.
    """
    with open(partition_path, encoding="utf-8") as fh:
        part = json.load(fh)
    heldout = set(part["heldout"])
    for split in ("train", "valid"):
        d = os.path.join(data_root, "VideoMatte240K_JPEG_SD", split, "fgr")
        if not os.path.isdir(d):
            raise SystemExit(f"missing staged data: {d} -- run prepare_training_data.py")
        staged = set(os.listdir(d))
        bad = staged & heldout
        if bad:
            raise SystemExit(
                f"LEAK: {len(bad)} staged {split} clips are in the held-out list "
                f"({sorted(bad)[:8]}...). The spectrum is built from these; training on "
                f"them would contaminate every arm-2 number. Re-stage with "
                f"prepare_training_data.py.")
        log(f"[guard] {split}: {len(staged)} clips staged, none held out")


def build_model(args):
    """Load stock RVM, graft the TTT layer, freeze everything else.

    Returns (model, ttt_module, trainable_parameter_count).
    """
    model = MattingNetwork(args.variant).cuda()
    model.load_state_dict(torch.load(args.checkpoint))

    # eval() FIRST: RVM has BatchNorm, and train mode would update running statistics even
    # with requires_grad=False, silently shifting the frozen baseline out from under the
    # comparison.
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    kw = {"loss_kind": args.inner_loss} if args.inner_loss != "mse" else {}
    ttt = graft(model, args.graft_point, inner_lr=args.inner_lr, **kw)
    ttt.train()                      # needs training=True so create_graph is set
    for p in ttt.parameters():
        p.requires_grad_(True)

    n = sum(p.numel() for p in ttt.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    log(f"[model] trainable {n:,} parameters in the grafted layer; {frozen:,} frozen")
    return model, ttt, n


def make_loaders(args):
    """RVM's own dataset, augmentation and frame samplers, unchanged."""
    root = args.data_root
    vm = os.path.join(root, "VideoMatte240K_JPEG_SD")

    # `size` is TWO different types in RVM's own call, and mixing them up is silent.
    # The dataset uses it as a scalar (`if min(w, h) > self.size`) to decide downsampling;
    # the augmentation passes it to `F.resized_crop`, which takes (h, w).
    #
    # NOT square by default, and this is the correction of 2026-09-27. RVM trains at
    # 512x512, but VideoMatte240K SD frames are 768x432 (aspect 1.778), so every training
    # and validation sample carries a fixed 1.78x vertical stretch. The Tier-A spectrum is
    # native 512x288. A 3.5M-parameter backbone trained across four stages generalises out
    # of that distortion; a 62k layer specialises into it, and then reads -84% on distorted
    # validation and +23..27% WORSE than stock on native-aspect evaluation.
    #
    # It is a systematic bias rather than diversity: every sample carries the same stretch,
    # so nothing in training ever rewards robustness to its absence. Three controlled tests
    # eliminated the alternatives -- 4x data volume changed nothing, background source
    # accounted for ~4 pp of a 27 pp gap, and validation is already un-augmented.
    size_tuple = tuple(args.resolution_hw)

    common = dict(background_image_dir=os.path.join(root, "Backgrounds", "train"),
                  background_video_dir=os.path.join(root, "BackgroundVideos", "train"))
    train_ds = VideoMatteDataset(
        videomatte_dir=os.path.join(vm, "train"),
        size=args.resolution, seq_length=args.seq_length,
        seq_sampler=TrainFrameSampler(),
        transform=train_augmentation(size_tuple), **common)
    valid_ds = VideoMatteDataset(
        videomatte_dir=os.path.join(vm, "valid"),
        background_image_dir=os.path.join(root, "Backgrounds", "valid"),
        background_video_dir=os.path.join(root, "BackgroundVideos", "valid"),
        size=args.resolution, seq_length=args.seq_length,
        seq_sampler=ValidFrameSampler(),
        transform=valid_augmentation(size_tuple, not args.no_static_affine))
    # Clip-stratified: unshuffled, the old 20 batches were all windows of clip 0454
    # (ADDENDUM 36). Take --val-per-clip windows evenly spaced through every clip.
    by_clip: Dict[int, list] = {}
    for i, (clip, _) in enumerate(valid_ds.videomatte_idx):
        by_clip.setdefault(clip, []).append(i)
    k = args.val_per_clip
    idx = [ids[j * len(ids) // k] for ids in by_clip.values() for j in range(min(k, len(ids)))]
    args.val_clips = [valid_ds.videomatte_clips[valid_ds.videomatte_idx[i][0]] for i in idx]
    args.val_batches = len(idx)
    log(f"[data] {len(train_ds)} train sequences, {len(valid_ds)} valid; validating on "
        f"{len(idx)} = {k} per clip x {len(by_clip)} clips, seed {VAL_SEED}")
    return (DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True, drop_last=True),
            DataLoader(Subset(valid_ds, idx), batch_size=1, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True))


#: VideoMatte240K SD frames are 768x432, aspect 1.778. RVM's default
#: `aspect_ratio_range=(0.9, 1.1)` cannot satisfy a near-square crop at full area on such a
#: frame, so torchvision's RandomResizedCrop.get_params exhausts its ten attempts and falls
#: back to a CENTRE CROP of 475x432 -- 62% of the width. Validation and training were
#: therefore zoomed in on the subject while the evaluation spectrum uses the full frame.
#:
#: Subject scale is what the whole 27 pp gap turned out to be: stock RVM scores alpha MAD
#: 65 on full-size subjects (affine off), 37 when static_affine shrinks them 0.5-1.0x, and
#: 3.7 on the spectrum's small full-frame subjects. Matting difficulty scales with boundary
#: length. Setting the range to the source aspect makes the crop a no-op.
SOURCE_ASPECT = (1.7, 1.85)


def train_augmentation(size_tuple):
    """RVM's training augmentation probabilities, with the centre crop disabled.

    Same probabilities as `VideoMatteTrainAugmentation`, only `aspect_ratio_range` widened
    to the source aspect so the crop is a no-op and subject scale matches the evaluation
    spectrum. Training and validation must agree on this or the fix is half-applied.
    """
    return MotionAugmentation(
        size=size_tuple, prob_fgr_affine=0.3, prob_bgr_affine=0.3, prob_noise=0.1,
        prob_color_jitter=0.3, prob_grayscale=0.02, prob_sharpness=0.1, prob_blur=0.02,
        prob_hflip=0.5, prob_pause=0.03, aspect_ratio_range=SOURCE_ASPECT)


def valid_augmentation(size_tuple, static_affine: bool):
    """Validation augmentation, with `static_affine` optionally disabled.

    `VideoMatteValidAugmentation` sets every `prob_*` to zero but leaves `static_affine`
    at its default True, and that transform is NOT probability-gated -- it applies a
    rotation of +/-10 degrees, +/-10% translation, shear of +/-5 degrees and a scale of
    U(0.5, 1.0) on the foreground against U(1.0, 1.5) on the background, to every sample.

    Under suspicion because stock RVM scores alpha MAD 37.2 on these composites against
    3.7 on the evaluation spectrum -- ten times worse, and far worse than RVM's published
    ~6-7. A baseline that broken makes any improvement over it uninterpretable.
    """
    # Both branches must carry SOURCE_ASPECT. An earlier version applied it only when
    # static_affine was off, so the default path still used RVM's (0.9, 1.1) and stayed
    # cropped -- the dump measured 0.570 alpha coverage against the spectrum's 0.181 and
    # looked like the fix had failed, when it had simply not been reached.
    return MotionAugmentation(size=size_tuple, prob_fgr_affine=0, prob_bgr_affine=0,
                              prob_noise=0, prob_color_jitter=0, prob_grayscale=0,
                              prob_sharpness=0, prob_blur=0, prob_hflip=0, prob_pause=0,
                              static_affine=static_affine,
                              aspect_ratio_range=SOURCE_ASPECT)


def composite(fgr, pha, bgr):
    """The matting equation, as RVM's own train step forms it."""
    return fgr * pha + bgr * (1 - pha)


@torch.no_grad()
def validate(model, loader, args, max_batches: int) -> Dict[str, float]:
    """Validation loss. no_grad here does NOT disable the inner loop.

    `forward_single_frame` re-enters autograd with `torch.enable_grad()` precisely so the
    inner update still runs under inference conditions -- which is the whole point of
    test-time training, and why `inference_mode` would break it where `no_grad` does not.

    Seeded (backgrounds and `static_affine` are random); RNG restored after; see inputs_sha256.
    """
    rng_state, py_state = torch.get_rng_state(), random.getstate()
    torch.manual_seed(VAL_SEED)
    random.seed(VAL_SEED)
    digest, acc, n, per_clip = hashlib.sha256(), {}, 0, {}
    for i, (fgr, pha, bgr) in enumerate(loader):
        if i >= max_batches:
            break
        digest.update(b"".join(t.numpy().tobytes() for t in (fgr, pha, bgr)))
        fgr, pha, bgr = fgr.cuda(), pha.cuda(), bgr.cuda()
        src = composite(fgr, pha, bgr)
        pred_fgr, pred_pha = model(src, downsample_ratio=args.downsample_ratio)[:2]
        loss = matting_loss(pred_fgr, pred_pha, fgr, pha)
        # Every term: the total is mostly foreground; the spectrum scores alpha MAD alone.
        for k, v in loss.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        # Alpha MAD on the same scale the spectrum uses (x1e3), for a direct comparison.
        mad = float((pred_pha - pha).abs().mean() * 1e3)
        acc["pha_mad_x1e3"] = acc.get("pha_mad_x1e3", 0.0) + mad
        per_clip.setdefault(args.val_clips[i], []).append(mad)
        n += 1
    torch.set_rng_state(rng_state)
    random.setstate(py_state)
    out = {k: v / max(1, n) for k, v in acc.items()}
    out["per_clip_pha_mad_x1e3"] = {c: sum(v) / len(v) for c, v in per_clip.items()}
    out["inputs_sha256"] = digest.hexdigest()
    out["valid_loss"] = out.pop("total")
    out["batches"] = n
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--partition", default="foreground_partition.json")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--graft-point", default="decode4")
    ap.add_argument("--inner-lr", type=float, default=1.0, help="1.0 for B and C; C2: tasks.md")
    ap.add_argument("--inner-loss", default="mse", choices=["mse", "corr"], help="*_inplace only")
    ap.add_argument("--lr", type=float, default=1e-4, help="outer-loop (Adam) rate")
    ap.add_argument("--seed", type=int, default=None, help="seeds P's init, data order and "
                    "augmentation; default unseeded, as every run before 2026-10-26")
    ap.add_argument("--fgr-weight", type=float, default=1.0, help="weight of the foreground "
                    "terms: 1.0 = RVM's loss exactly, 0.0 = alpha only (tasks.md 2026-10-11)")
    ap.add_argument("--seq-length", type=int, default=8,
                    help="backprop runs through the inner loop, holding a graph per frame; "
                         "this is the likeliest OOM. Halve it before anything else.")
    ap.add_argument("--resolution", type=int, default=512,
                    help="scalar the DATASET uses for its downsample decision; keep at 512")
    ap.add_argument("--resolution-hw", type=int, nargs=2, default=[288, 512],
                    help="H W the AUGMENTATION resizes crops to. Default 288x512 preserves "
                         "VideoMatte240K's native 1.778 aspect and matches the evaluation "
                         "spectrum. RVM's 512 512 imposes a fixed 1.78x vertical stretch, "
                         "which a 62k layer specialises into -- see make_loaders.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--downsample-ratio", type=float, default=1.0,
                    help="1.0, matching RVM's own low-res training branch (train.py:354 "
                         "passes downsample_ratio=1; its --downsample-ratio of 0.25 applies "
                         "only to the HR branch at line 359, which is not used here). "
                         "The 2026-09-26 run trained at 0.25 and was evaluated at auto=1.0, "
                         "so the layer saw decode4 features at 128x128 in training and "
                         "512x288 at test -- a 4x mismatch that made it look excellent on "
                         "matched-ratio validation (-38%) and catastrophic on the spectrum "
                         "(+50%).")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-per-clip", type=int, default=2, help="windows per clip")
    ap.add_argument("--val-batches", type=int, default=20, help="overridden; see above")
    ap.add_argument("--amp", action="store_true",
                    help="off by default; the inner loop already diverges at inner_lr=10 "
                         "in fp32, and fp16 through a per-frame autograd.grad is a second "
                         "way to lose the run")
    ap.add_argument("--out-dir", default="ttt_checkpoints")
    ap.add_argument("--no-static-affine", action="store_true",
                    help="disable the unconditional rotate/shear/scale in the VALIDATION "
                         "augmentation. See valid_augmentation for why it is suspect.")
    ap.add_argument("--dump-split", default="train", choices=["train", "valid"])
    ap.add_argument("--dump-samples", type=int, default=0,
                    help="write N validation composites and their alpha to --out-dir. "
                         "Looking at a broken baseline beats reasoning about it.")
    ap.add_argument("--validate-only", default=None, metavar="CKPT",
                    help="skip training: validate this checkpoint against the untrained "
                         "layer (= stock, since out_proj is zeroed) and print every loss "
                         "component side by side. Settles whether a large drop in total "
                         "matting_loss is actually a drop in ALPHA error, which is all the "
                         "spectrum measures.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    global _LOG_FILE
    _LOG_FILE = open(os.path.join(args.out_dir, "train_log.txt"), "a", encoding="utf-8")
    log(f"\n===== run started {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    assert_no_leak(args.data_root, args.partition)
    if args.seed is not None:  # init, shuffle, worker seeds; CUDA kernels stay non-deterministic
        torch.manual_seed(args.seed), random.seed(args.seed)

    model, ttt, n_param = build_model(args)
    train_loader, valid_loader = make_loaders(args)

    if args.dump_samples:
        from torchvision.utils import save_image
        # Dump from TRAIN by default: the training distribution is what has to match the
        # evaluation spectrum, and the valid split here is both unrepresentative (raw alpha
        # coverage 0.327 against the spectrum's 0.204) and, as staged, inside training.
        loader = valid_loader if args.dump_split == "valid" else train_loader
        n = 0
        for fgr, pha, bgr in loader:
            if n >= args.dump_samples:
                break
            src = composite(fgr, pha, bgr)
            save_image(src[0, 0], os.path.join(args.out_dir, f"sample{n}_com.png"))
            save_image(pha[0, 0], os.path.join(args.out_dir, f"sample{n}_pha.png"))
            n += 1
        log(f"[dump] {n} validation composites -> {args.out_dir} "
            f"(static_affine {'OFF' if args.no_static_affine else 'ON'})")
        # EXIT. Without this the dump fell through into a full training run -- two of them,
        # ~2.5 hours, before anyone noticed. A diagnostic must not have side effects.
        return 0

    if args.validate_only:
        ttt.eval()
        before = validate(model, valid_loader, args, args.val_batches)
        ttt.load_state_dict(torch.load(args.validate_only)["ttt_state_dict"])
        after = validate(model, valid_loader, args, args.val_batches)
        if before["inputs_sha256"] != after["inputs_sha256"]:
            log("[STOP] stock and trained passes saw different inputs; no comparison.")
            return 1
        log(f"\n=== {args.val_batches} validation batches, {args.validate_only} ===")
        log(f"  {'term':<18}{'stock':>12}{'trained':>12}{'change':>11}")
        for k in ["pha_l1", "pha_laplacian", "pha_coherence", "fgr_l1", "fgr_coherence",
                  "valid_loss", "pha_mad_x1e3"]:
            if k in before and k in after:
                b, a = before[k], after[k]
                log(f"  {k:<18}{b:>12.5f}{a:>12.5f}{100 * (a / b - 1) if b else 0:>+10.1f}%")
        b, a = before["per_clip_pha_mad_x1e3"], after["per_clip_pha_mad_x1e3"]
        for c in b:
            log(f"    {c}  {b[c]:8.3f} -> {a[c]:8.3f}  {100 * (a[c] / b[c] - 1):+7.1f}%")
        log(f"  trained beats stock on {sum(a[c] < b[c] for c in b)}/{len(b)} clips "
            f"(pha_mad_x1e3 per clip; inputs {after['inputs_sha256'][:12]})")
        log("\n  pha_mad_x1e3 is the quantity the spectrum scores. If the total improves "
            "while that does not, the -84% was never a claim about alpha.")
        return 0
    opt = Adam([p for p in ttt.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    log(f"[train] inner_lr {args.inner_lr}, outer lr {args.lr}, seq {args.seq_length}, "
        f"{args.resolution}px, amp {args.amp}, fgr-weight {args.fgr_weight}, seed {args.seed}")
    log("[train] step 0 shows near-zero gradient except on out_proj: it is zero-initialised, "
        "so d(out)/d(y) = 0 until it moves. Training bootstraps from there.")

    # Baseline BEFORE any training. `out_proj` is zero-initialised, so at a `*_add` point this
    # IS stock RVM's validation loss; at a replacement point it is stock minus a ConvGRU
    # on exactly this data. Without it, a later "VALID 0.195" means nothing: there is no way
    # to tell whether the layer helped, hurt, or did nothing.
    ttt.eval()
    base = validate(model, valid_loader, args, args.val_batches)
    ttt.train()
    log(f"[train] BASELINE valid {base['valid_loss']:.5f}  pha MAD {base['pha_mad_x1e3']:.5f} "
        f"(layer at init; = stock for *_add / *_inplace). Later VALIDs compare to this.")

    step, t0, running, running_gnorm = 0, time.time(), 0.0, 0.0
    history = [{"step": 0, "valid_loss": base["valid_loss"], "baseline": True}]
    while step < args.steps:
        for fgr, pha, bgr in train_loader:
            if step >= args.steps:
                break
            fgr, pha, bgr = fgr.cuda(), pha.cuda(), bgr.cuda()
            src = composite(fgr, pha, bgr)
            with torch.amp.autocast("cuda", enabled=args.amp):
                pred_fgr, pred_pha = model(src, downsample_ratio=args.downsample_ratio)[:2]
                loss = matting_loss(pred_fgr, pred_pha, fgr, pha)
                w = args.fgr_weight  # 1.0 returns RVM's `total` itself: identical to earlier runs
                obj = loss["total"] if w == 1.0 else (loss["pha_l1"] + loss["pha_coherence"]
                      + loss["pha_laplacian"] + w * (loss["fgr_l1"] + loss["fgr_coherence"]))
            scaler.scale(obj).backward()
            # Read the gradient BEFORE zero_grad(set_to_none=True), or it measures nothing.
            gnorm = sum(float(p.grad.detach().norm()) for p in ttt.parameters()
                        if p.grad is not None)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            running += float(obj.detach())
            running_gnorm += gnorm
            step += 1
            if step % args.log_every == 0:
                log(f"  step {step:>6}  loss {running / args.log_every:.5f}  "
                    f"grad-norm {running_gnorm / args.log_every:.3e}  "
                    f"{step / (time.time() - t0):.2f} it/s  guard {ttt.guard_report()}")
                history.append({"step": step, "train_loss": running / args.log_every,
                                "grad_norm": running_gnorm / args.log_every})
                save_history(args.out_dir, {"args": vars(args), "history": history})
                running = running_gnorm = 0.0
            if step % args.val_every == 0 or step == args.steps:
                ttt.eval()
                v = validate(model, valid_loader, args, args.val_batches)
                ttt.train()
                d = 100 * (v["valid_loss"] / base["valid_loss"] - 1)
                pm = 100 * (v["pha_mad_x1e3"] / base["pha_mad_x1e3"] - 1)
                log(f"  step {step:>6}  VALID {v['valid_loss']:.5f} {d:+.2f}%  pha MAD "
                    f"{v['pha_mad_x1e3']:.5f} {pm:+.2f}%  vs baseline, {v['batches']} batches")
                history.append({"step": step, **v,
                                "pct_vs_baseline": round(d, 3)})
                save_history(args.out_dir, {"args": vars(args), "history": history})
                torch.save({"ttt_state_dict": ttt.state_dict(), "step": step,
                            "inner_lr": args.inner_lr, "graft_point": args.graft_point,
                            "valid_loss": v["valid_loss"], "inner_loss": args.inner_loss},
                           os.path.join(args.out_dir, f"ttt_step{step}.pth"))

    save_history(args.out_dir, {"args": vars(args), "trainable_params": n_param,
                                "baseline_valid_loss": base["valid_loss"],
                                "history": history})
    log(f"\n[ok] {step} steps, checkpoints and history in {args.out_dir}")
    log("The layer is trained, NOT shown to help. Re-run sweep_inner_lr.py on the trained "
        "weights before any arm is scored: matching stock is a real, reportable outcome.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
