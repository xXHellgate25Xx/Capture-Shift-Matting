"""(E) The blur-augmentation baseline: train RVM offline on blurred clips, no test-time training.

WHY THIS EXISTS (tasks.md 2026-10-27, PLAN E)
    The obvious reviewer question for Paper 1: RVM saw blur on only 2% of its training samples,
    so does simply training on more blur give what C2's test-time updates give? This trains
    that baseline as favourably as we can:
        - the blur is the ladder's OWN kernel (`apply_capture_shift._blur_kernel`: horizontal,
          antialiased box of fractional length), length ~ U(1.0, 3.37), i.e. exactly the test
          family up to L4 -- an oracle augmentation;
        - the checkpoint is the lowest pha MAD on BLURRED validation (length 3.02, the
          Gate 3 rung), which favours the baseline on blur. Clean validation is logged too.

    Two modes, everything else as C2's training (Adam 1e-4, 20,000 steps, seq 8, 288x512,
    alpha-only loss, RVM's own augmentation otherwise unchanged):
        --train gru       the decode4 ConvGRU only: the SAME weights C2 adapts (221,376 for
                          MobileNetV3), offline instead of online. The matched comparison.
        --train decoder   the whole recurrent decoder + projection heads: the stronger baseline.
    The backbone stays frozen, and the whole network stays in eval(): BatchNorm statistics
    never move (train_ttt.py, "two subtleties").

PLAN H (tasks.md 2026-11-07): --ttt corr
    Grafts C2 (decode4_inplace, corr loss, --inner-lr) BEFORE training, so the decoder and
    P are trained jointly, with the test-time update active and the outer gradient flowing
    through it (the head is in train() for training steps, eval() for validation). The
    selected step is also exported as rvm_jt.pth (RVM weights under stock key names, for
    run_arms/sweep --checkpoint) and ttt_jt.pth (P in train_ttt's format, for
    --ttt-checkpoint). Without --ttt nothing changes.

OUTPUT
    <out-dir>/aug_best.pth (lowest blurred validation), aug_step<N>.pth (the last step),
    history.json and train_log.txt. A checkpoint holds the FULL RVM state_dict under
    `rvm_state_dict`, which `run_arms.py --alt-rvm aug_gru=<path>` loads as an arm.

USAGE
    python train_aug.py --data-root D:/.../matting-data --train gru --out-dir D:/.../aug_run_gru
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.optim import Adam

import train_ttt
from train_ttt import REPO, VAL_SEED, assert_no_leak, composite, graft, log, make_loaders
from apply_capture_shift import _blur_kernel
from model import MattingNetwork                                        # noqa: E402

ALPHA_TERMS = ("pha_l1", "pha_coherence", "pha_laplacian")


def motion_blur(x: torch.Tensor, length: float) -> torch.Tensor:
    """The ladder's horizontal box blur on (..., H, W) in torch; same kernel, edge padding."""
    if length <= 1.0:
        return x
    w = torch.as_tensor(_blur_kernel(float(length)), dtype=x.dtype, device=x.device)
    r = len(w) // 2
    flat = x.reshape(-1, 1, x.shape[-2], x.shape[-1])
    out = F.conv2d(F.pad(flat, (r, r, 0, 0), mode="replicate"), w.view(1, 1, 1, -1))
    return out.reshape(x.shape)


def select_trainable(model: torch.nn.Module, mode: str) -> List[torch.nn.Parameter]:
    """Freeze everything, then unfreeze what `mode` trains. The model stays in eval()."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if mode == "gru":
        mods = [model.decoder.decode4.gru]
    elif mode == "decoder":
        mods = [model.decoder, model.project_mat]
    else:
        raise ValueError(f"--train must be gru or decoder, not {mode!r}")
    params = [p for m in mods for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    return params


def augment(src: torch.Tensor, p_aug: float, len_min: float, len_max: float):
    """Blur each sequence of the batch with probability p_aug, one length for all its frames."""
    lengths = []
    for b in range(src.shape[0]):
        if float(torch.rand(())) < p_aug:
            length = len_min + (len_max - len_min) * float(torch.rand(()))
            src[b] = motion_blur(src[b], length)
            lengths.append(round(length, 3))
        else:
            lengths.append(None)
    return src, lengths


def alpha_objective(model, src, pha, fgr, downsample_ratio: float) -> torch.Tensor:
    pred_fgr, pred_pha = model(src, downsample_ratio=downsample_ratio)[:2]
    loss = train_ttt.matting_loss(pred_fgr, pred_pha, fgr, pha)
    return sum(loss[k] for k in ALPHA_TERMS)       # = train_ttt's objective at fgr-weight 0


def export_jt(model, head, args, step: int):
    """(RVM state_dict under stock key names, P in train_ttt's checkpoint format)."""
    rvm = {k.replace("decoder.decode4.gru.gru.", "decoder.decode4.gru.", 1): v
           for k, v in model.state_dict().items() if not k.startswith("decoder.decode4.gru.head.")}
    ttt = {"ttt_state_dict": head.state_dict(), "step": step, "inner_lr": args.inner_lr,
           "graft_point": "decode4_inplace", "inner_loss": args.ttt, "joint": True}
    return rvm, ttt


@torch.no_grad()
def validate(model, loader, args, blur_len: float) -> Dict:
    """pha MAD (x1e3) on the seeded validation windows, clean (blur_len 0) or blurred."""
    rng_state, py_state = torch.get_rng_state(), random.getstate()
    torch.manual_seed(VAL_SEED)
    random.seed(VAL_SEED)
    digest, mads = hashlib.sha256(), []
    for i, (fgr, pha, bgr) in enumerate(loader):
        if i >= args.val_batches:
            break
        digest.update(b"".join(t.numpy().tobytes() for t in (fgr, pha, bgr)))
        fgr, pha, bgr = fgr.cuda(), pha.cuda(), bgr.cuda()
        src = motion_blur(composite(fgr, pha, bgr), blur_len)
        pred_pha = model(src, downsample_ratio=args.downsample_ratio)[1]
        mads.append(float((pred_pha - pha).abs().mean() * 1e3))
    torch.set_rng_state(rng_state)
    random.setstate(py_state)
    return {"pha_mad_x1e3": sum(mads) / max(1, len(mads)), "batches": len(mads),
            "inputs_sha256": digest.hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--partition", default="foreground_partition.json")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--train", required=True, choices=["gru", "decoder"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--p-aug", type=float, default=0.5, help="blur probability per sequence")
    ap.add_argument("--len-min", type=float, default=1.0)
    ap.add_argument("--len-max", type=float, default=3.37, help="the ladder's L4 length")
    ap.add_argument("--val-len", type=float, default=3.02, help="blurred validation (L3 rung)")
    ap.add_argument("--seq-length", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--resolution-hw", type=int, nargs=2, default=[288, 512])
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--downsample-ratio", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-per-clip", type=int, default=2)
    ap.add_argument("--no-static-affine", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ttt", default=None, choices=["corr"], help="plan H: train WITH C2 grafted")
    ap.add_argument("--inner-lr", type=float, default=0.3, help="with --ttt only")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_ttt._LOG_FILE = open(os.path.join(args.out_dir, "train_log.txt"), "a", encoding="utf-8")
    log(f"\n===== train_aug started {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    assert_no_leak(args.data_root, args.partition)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model = MattingNetwork(args.variant).cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    head = None
    if args.ttt:
        if args.train != "decoder":
            raise SystemExit("--ttt needs --train decoder (P lives inside the decoder)")
        head = graft(model, "decode4_inplace", inner_lr=args.inner_lr, loss_kind=args.ttt)
    params = select_trainable(model, args.train)          # sets eval() everywhere
    if head is not None:
        head.train()                                      # create_graph through the update
    n_param = sum(p.numel() for p in params)
    log(f"[model] --train {args.train}: {n_param:,} trainable parameters; backbone frozen; "
        f"eval() throughout (BN statistics fixed)")
    train_loader, valid_loader = make_loaders(args)
    opt = Adam(params, lr=args.lr)
    log(f"[train] lr {args.lr}, steps {args.steps}, blur p {args.p_aug}, length "
        f"U({args.len_min}, {args.len_max}), validation clean + length {args.val_len}, "
        f"seed {args.seed}, ttt {args.ttt} (inner lr {args.inner_lr if args.ttt else '-'})")

    def val_pair(step):
        if head is not None:
            head.eval()
        clean = validate(model, valid_loader, args, 0.0)
        blur = validate(model, valid_loader, args, args.val_len)
        if head is not None:
            head.train()
        if clean["inputs_sha256"] != blur["inputs_sha256"]:
            raise SystemExit("[STOP] clean and blurred validation saw different inputs")
        return {"step": step, "val_clean": clean["pha_mad_x1e3"],
                "val_blur": blur["pha_mad_x1e3"], "inputs": clean["inputs_sha256"][:12]}

    base = val_pair(0)
    log(f"[train] BASELINE (step 0: stock RVM, + untrained P with --ttt) pha MAD clean "
        f"{base['val_clean']:.5f}, blurred {base['val_blur']:.5f}; inputs {base['inputs']}")
    history, best = [base], None
    meta = {"args": vars(args), "trainable_params": n_param}

    def save(name, step, v):
        torch.save({"rvm_state_dict": model.state_dict(), "step": step, "train": args.train,
                    "val_clean": v["val_clean"], "val_blur": v["val_blur"], "seed": args.seed,
                    "aug": {"p": args.p_aug, "len": [args.len_min, args.len_max]}},
                   os.path.join(args.out_dir, name))

    step, t0, running, blurred = 0, time.time(), 0.0, 0
    while step < args.steps:
        for fgr, pha, bgr in train_loader:
            if step >= args.steps:
                break
            fgr, pha, bgr = fgr.cuda(), pha.cuda(), bgr.cuda()
            src, lengths = augment(composite(fgr, pha, bgr), args.p_aug,
                                   args.len_min, args.len_max)
            obj = alpha_objective(model, src, pha, fgr, args.downsample_ratio)
            obj.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            running += float(obj.detach())
            blurred += sum(x is not None for x in lengths)
            step += 1
            if step % args.log_every == 0:
                log(f"  step {step:>6}  loss {running / args.log_every:.5f}  "
                    f"{step / (time.time() - t0):.2f} it/s  blurred {blurred}/{step}")
                running = 0.0
            if step % args.val_every == 0 or step == args.steps:
                v = val_pair(step)
                history.append(v)
                tag = ""
                if best is None or v["val_blur"] < best["val_blur"]:
                    best, tag = v, "  <- best (blurred)"
                    save("aug_best.pth", step, v)
                    if head is not None:
                        rvm, ttt = export_jt(model, head, args, step)
                        torch.save(rvm, os.path.join(args.out_dir, "rvm_jt.pth"))
                        torch.save(ttt, os.path.join(args.out_dir, "ttt_jt.pth"))
                dc = 100 * (v["val_clean"] / base["val_clean"] - 1)
                db = 100 * (v["val_blur"] / base["val_blur"] - 1)
                log(f"  step {step:>6}  VALID clean {v['val_clean']:.5f} {dc:+.2f}%  "
                    f"blurred {v['val_blur']:.5f} {db:+.2f}%{tag}")
                with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as fh:
                    json.dump({**meta, "best": best, "history": history}, fh, indent=2)
    save(f"aug_step{step}.pth", step, history[-1])
    log(f"\n[ok] {step} steps; best blurred validation at step {best['step']} "
        f"({best['val_blur']:.5f}) -> aug_best.pth; history in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
