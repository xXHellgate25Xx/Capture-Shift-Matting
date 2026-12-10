"""Part I of Paper 1: stock robustness of real-time matting models on the capture-shift ladders
(tasks.md 2026-11-22, PLAN J; VMFormer, BGMv2 and MatAnyone added by PLAN L).

WHAT THIS DOES
    Runs one unmodified matting model over every clip-variant of one ladder (the same
    manifest, truth, frame pairing and warmup as run_arms.py), writes its alpha as PNGs to
    <spectrum>_pred_<model>, scores MAD / MSE / dtSSD / Grad / Conn, and describes how the
    error grows with the level: per-level means, R = MAD(level) / MAD(L0), Spearman rho,
    the paired L0 -> L4 sign test per subject and inversions of the level means (the
    2026-09-25 axis rule, used here as "does this model degrade along the axis").

    Each model runs with its PUBLISHED preprocessing and nothing tuned (pre-registered).

ADAPTERS
    rvm      RVM through inference.convert_video, exactly as run_arms' stock arm. Used for
             the harness parity gate (--parity-ref): it must reproduce an earlier run_arms
             JSON's stock per-clip MAD within 1e-4 relative, or the run stops.
    modnet   MODNet (Apache-2.0; the repo is NOT copied here, --modnet-repo points at it),
             following demo/video_matting/custom/run.py: BGR->RGB; short side to 512, each
             side floored to a multiple of 32; ToTensor + Normalize(0.5, 0.5);
             modnet(x, True)[2]; the matte resized back to the frame size. The demo calls
             cv2.resize(img, (w, h), cv2.INTER_AREA), which passes INTER_AREA as `dst`, so
             the interpolation it actually uses is the default bilinear; that EFFECTIVE
             behaviour is what is reproduced. The checkpoint's DataParallel "module."
             prefix is stripped.
    vmformer VMFormer (MIT; --repo, --ckpt), following inference_vm.py with GETTING_STARTED's
             low-res flags (--masks --num_frames 20 --query_temporal weight_sum --fpn_temporal):
             PIL RGB, ToTensor + ImageNet Normalize, no resize, non-overlapping 20-frame windows
             (non-causal within a window), model.inference, bilinear upsample, sigmoid.
             Env-forced, model-neutral patches (the repo is untouched): the repo's own
             pure-PyTorch ms_deform_attn_core_pytorch replaces the uncompiled CUDA op (so its
             fps is not reported); a torchvision.models.utils shim; weights_only=False.
             The build args come from inference_vm.get_args_parser itself (parsed with ast).
    bgmv2    BackgroundMattingV2 (MIT; --repo, --ckpt = pytorch_mobilenetv2.pth), MattingBase at
             512x288 (author's choice, PLAN L: its HD setting runs the base on 480x270; the
             refiner only upsamples to HD/4K). Inputs ToTensor RGB in [0, 1]; pha = output 0.
             Background = the clip's static clean plate (truth bgr/0000.png) degraded with the
             clip-variant's own condition and param (noise seed 1; the composites used 0);
             for h264 / h264_420 the plate is round-tripped through libx264 as a 1-frame clip.
    matanyone MatAnyone (S-Lab 1.0, research only; --repo, --ckpt), following
             evaluation/inference_matanyone_yt.py: frame 0 repeated 10x as warmup, the
             first-frame mask dilated then eroded by 10 px, fp16 autocast, inference_mode, a
             fresh InferenceCore per clip. Mask = ORACLE: clean truth alpha of frame 0 >=
             --mask-thresh / 255 (128 = 0.5; 50 = the paper's training binarisation, PLAN O).
    --pred-suffix keeps a variant's prediction folder apart (e.g. matanyone at 50).
    Alpha is stored as RVM's writer stores it: clip to [0, 1], x255, truncated to uint8.

USAGE
    python run_stock_models.py --model modnet --modnet-repo D:/.../MODNet
        --modnet-ckpt D:/.../MODNet/pretrained/modnet_webcam_portrait_matting.ckpt
        --spectrum D:/.../tier_a_capture/blur --compare D:/.../tier_a_full_blur.json
        --out D:/.../tier_a_stock_modnet_blur.json
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import sys
import time
import types
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from run_arms import REPO, full_metric_fns, mean_sem, p_one_sided   # noqa: F401
from validate_spectrum import clip_dirs, log, score, spearman
from model import MattingNetwork                                    # noqa: E402
from inference import convert_video                                 # noqa: E402
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD  # noqa: E402

METRICS = ("mad", "mse", "dtssd", "grad", "conn")


def write_alpha(out_dir: str, i: int, m: np.ndarray) -> None:
    cv2.imwrite(os.path.join(out_dir, f"{i:04d}.png"),
                (np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8))


def import_as(alias: str, pkg_dir: str):
    """Import a repo's package under another name (BGMv2's `model` would shadow RVM's)."""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(pkg_dir, "__init__.py"),
                                                  submodule_search_locations=[pkg_dir])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


class RVMAdapter:
    def __init__(self, ckpt: str, variant: str) -> None:
        self.net = MattingNetwork(variant).eval().cuda()
        self.net.load_state_dict(torch.load(ckpt))

    def run_clip(self, com_dir: str, out_dir: str) -> None:
        with torch.no_grad():
            convert_video(self.net, input_source=com_dir, output_type="png_sequence",
                          output_alpha=out_dir, downsample_ratio=None, seq_chunk=1,
                          progress=False)


class MODNetAdapter:
    REF = 512

    def __init__(self, repo: str, ckpt: str) -> None:
        sys.path.insert(0, repo)
        from src.models.modnet import MODNet
        net = MODNet(backbone_pretrained=False)
        sd = torch.load(ckpt, map_location="cuda")
        net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        self.net = net.cuda().eval()

    @classmethod
    def preprocess(cls, rgb: np.ndarray) -> torch.Tensor:
        """uint8 HxWx3 RGB -> (1, 3, rh, rw) in [-1, 1], as the official video demo."""
        h, w = rgb.shape[:2]
        if w >= h:
            rh, rw = cls.REF, int(w / h * cls.REF)
        else:
            rh, rw = int(h / w * cls.REF), cls.REF
        rh, rw = rh - rh % 32, rw - rw % 32
        x = cv2.resize(rgb, (rw, rh))                      # effective demo behaviour: bilinear
        t = torch.from_numpy(x).permute(2, 0, 1).float().div(255.0)
        return ((t - 0.5) / 0.5)[None]

    def matte(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        with torch.no_grad():
            m = self.net(self.preprocess(rgb).cuda(), True)[2][0, 0].float().cpu().numpy()
        return cv2.resize(m, (w, h))

    def run_clip(self, com_dir: str, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        for i, name in enumerate(sorted(os.listdir(com_dir))):
            bgr = cv2.imread(os.path.join(com_dir, name), cv2.IMREAD_COLOR)
            write_alpha(out_dir, i, self.matte(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


class VMFormerAdapter:
    WINDOW = 20
    FLAGS = ["--masks", "--num_frames", "20", "--query_temporal", "weight_sum", "--fpn_temporal"]
    FPS_VALID = False                      # pure-PyTorch deformable attention, not the CUDA op

    def __init__(self, repo: str, ckpt: str) -> None:
        import torchvision.transforms as T
        sys.path.insert(0, repo)
        shim = types.ModuleType("torchvision.models.utils")
        shim.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules.setdefault("torchvision.models.utils", shim)
        sys.modules.setdefault("MultiScaleDeformableAttention",
                               types.ModuleType("MultiScaleDeformableAttention"))
        from models.ops.functions import ms_deform_attn_func as msda

        def apply(value, shapes, level_start, loc, attn, im2col_step):
            hw = [(int(h), int(w)) for h, w in shapes.tolist()]
            return msda.ms_deform_attn_core_pytorch(value, hw, loc, attn)
        msda.MSDeformAttnFunction.apply = staticmethod(apply)
        from models import build_model
        with open(os.path.join(repo, "inference_vm.py"), encoding="utf-8") as fh:
            fn = next(n for n in ast.parse(fh.read()).body
                      if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser")
        ns = {"argparse": argparse, "np": np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "inference_vm.py", "exec"), ns)
        args = ns["get_args_parser"]().parse_args(self.FLAGS + ["--model_path", ckpt])
        net, _, _ = build_model(args)
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.load = net.load_state_dict(blob["model"])             # strict
        self.net = net.cuda().eval()
        self.tf = T.Compose([T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def run_clip(self, com_dir: str, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        names = sorted(os.listdir(com_dir))
        if len(names) % self.WINDOW:
            raise SystemExit(f"{com_dir}: {len(names)} frames, not a multiple of {self.WINDOW}")
        with torch.no_grad():
            for s in range(0, len(names), self.WINDOW):
                img = torch.cat([self.tf(Image.open(os.path.join(com_dir, n))).unsqueeze(0)
                                 for n in names[s:s + self.WINDOW]], 0).cuda()
                self.net.num_frames = img.shape[0]
                for j, mask in enumerate(self.net.inference(img, img.shape[-1], img.shape[-2])):
                    m = F.interpolate(mask, img.shape[-2:], mode="bilinear", align_corners=False)
                    write_alpha(out_dir, s + j, m[0][0].sigmoid().float().cpu().numpy())


class BGMv2Adapter:
    PLATE_SEED = 1

    def __init__(self, repo: str, ckpt: str) -> None:
        import torchvision.transforms as T
        pkg = import_as("bgmv2_model", os.path.join(repo, "model"))
        net = pkg.MattingBase("mobilenetv2")
        res = net.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        bad = list(res.missing_keys) + [k for k in res.unexpected_keys
                                        if not k.startswith("refiner.")]
        if bad:
            raise SystemExit(f"BGMv2 checkpoint does not fit MattingBase: {bad[:5]}")
        self.unused = list(res.unexpected_keys)
        self.net = net.cuda().eval()
        self.tt = T.ToTensor()
        self.plate = None

    def prepare(self, condition: str, param, truth_clip: str) -> None:
        bdir = os.path.join(truth_clip, "bgr")
        with Image.open(os.path.join(bdir, sorted(os.listdir(bdir))[0])) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.float32)
        if param is not None and condition.startswith("h264"):
            # PLAN S3.3: the plate goes through the same codec, as a one-frame clip
            import tempfile
            from apply_capture_shift import H264_PIX
            from capture_codec import h264_roundtrip
            first = sorted(os.listdir(bdir))[0]
            with tempfile.TemporaryDirectory(prefix="plate_") as tmp:
                h264_roundtrip(bdir, tmp, int(param), names=[first], pix_fmt=H264_PIX[condition])
                with Image.open(os.path.join(tmp, first)) as im:
                    a = np.asarray(im.convert("RGB"), dtype=np.float32)
        elif param is not None:
            from apply_capture_shift import degrade      # lazy: modnet_part2 imports this file
            a = degrade(a, condition, param, np.random.default_rng(self.PLATE_SEED))
        plate = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        self.plate = self.tt(plate).unsqueeze(0).cuda()

    def run_clip(self, com_dir: str, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        with torch.no_grad():
            for i, name in enumerate(sorted(os.listdir(com_dir))):
                with Image.open(os.path.join(com_dir, name)) as im:
                    src = self.tt(im.convert("RGB")).unsqueeze(0).cuda()
                pha = self.net(src, self.plate)[0]
                write_alpha(out_dir, i, pha[0, 0].float().cpu().numpy())


class MatAnyoneAdapter:
    N_WARMUP, R_ERODE, R_DILATE = 10, 10, 10

    def __init__(self, repo: str, ckpt: str, thresh: int = 128) -> None:
        self.thresh = int(thresh)
        sys.path.insert(0, repo)
        from matanyone.utils.get_default_model import get_matanyone_model
        from matanyone.inference.inference_core import InferenceCore
        from matanyone.utils import inference_utils as iu
        self.Core, self.iu = InferenceCore, iu
        import matanyone
        self.code = os.path.dirname(os.path.abspath(matanyone.__file__))   # which copy ran
        log(f"[matanyone] code from {self.code}")
        self.net = get_matanyone_model(ckpt, torch.device("cuda"))
        self.mask = None

    def prepare(self, condition: str, param, truth_clip: str) -> None:
        pdir = os.path.join(truth_clip, "pha")
        a = cv2.imread(os.path.join(pdir, sorted(os.listdir(pdir))[0]), cv2.IMREAD_GRAYSCALE)
        self.mask = np.where(a >= self.thresh, 255, 0).astype(np.uint8)   # oracle mask

    def run_clip(self, com_dir: str, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        w = self.N_WARMUP
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda"):
            vframes, _, length, _ = self.iu.read_frame_from_videos(com_dir)
            vframes = torch.cat([vframes[0].unsqueeze(0).repeat(w, 1, 1, 1), vframes], 0).float()
            mask = self.iu.gen_dilate(self.mask, self.R_DILATE, self.R_DILATE)
            mask = self.iu.gen_erosion(mask, self.R_ERODE, self.R_ERODE)
            mask = torch.from_numpy(mask).float().cuda()
            proc = self.Core(self.net, cfg=self.net.cfg)
            for ti in range(length + w):
                image = (vframes[ti] / 255.).float().cuda()
                if ti == 0:
                    proc.step(image, mask, objects=[1])
                    prob = proc.step(image, first_frame_pred=True)
                elif ti <= w:
                    prob = proc.step(image, first_frame_pred=True)
                else:
                    prob = proc.step(image)
                m = proc.output_prob_to_mask(prob)
                if ti > w - 1:
                    write_alpha(out_dir, ti - w, m.float().cpu().numpy())


REPO_MODELS = {"vmformer": VMFormerAdapter, "bgmv2": BGMv2Adapter, "matanyone": MatAnyoneAdapter}


def build(args):
    if args.model == "rvm":
        return RVMAdapter(args.rvm_ckpt, args.rvm_variant)
    if args.model == "modnet":
        if not (args.modnet_repo and args.modnet_ckpt):
            raise SystemExit("--model modnet needs --modnet-repo and --modnet-ckpt")
        return MODNetAdapter(args.modnet_repo, args.modnet_ckpt)
    if args.model in REPO_MODELS:
        if not (args.repo and args.ckpt):
            raise SystemExit(f"--model {args.model} needs --repo and --ckpt")
        if args.model == "matanyone":
            return MatAnyoneAdapter(args.repo, args.ckpt, args.mask_thresh)
        return REPO_MODELS[args.model](args.repo, args.ckpt)
    raise SystemExit(f"unknown --model {args.model!r}")


def degradation(rows: List[Dict]) -> Dict:
    """Per-level means, R vs L0, Spearman, paired L0->Lmax sign test, inversions."""
    levels = sorted({r["level"] for r in rows})
    per = {}
    for lv in levels:
        rs = [r for r in rows if r["level"] == lv]
        per[str(lv)] = {m: mean_sem([r[m] for r in rs])
                        for m in METRICS if all(m in r for r in rs)}
    base = per[str(levels[0])]["mad"][0]
    for lv in levels:
        per[str(lv)]["R_vs_L0"] = round(per[str(lv)]["mad"][0] / base, 5)
    by = {(r["pair_key"], r["level"]): r["mad"] for r in rows}
    keys = sorted({r["pair_key"] for r in rows})
    lo, hi = levels[0], levels[-1]
    inc = sum(by[(k, hi)] > by[(k, lo)] for k in keys)
    means = [per[str(lv)]["mad"][0] for lv in levels]
    rho = spearman([r["level"] for r in rows], [r["mad"] for r in rows])
    return {"per_level": per,
            "spearman_rho": round(rho, 4),
            "paired_increase": {"increases": inc, "n": len(keys),
                                "p_one_sided": round(p_one_sided(inc, len(keys)), 8)},
            "inversions": sum(means[i + 1] < means[i] for i in range(len(means) - 1)),
            "increase_at_top_pct": round(100 * (means[-1] / means[0] - 1), 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", required=True)
    ap.add_argument("--model", required=True, choices=["rvm", "modnet", *REPO_MODELS])
    ap.add_argument("--truth", default=None)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rvm-ckpt", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--rvm-variant", default="mobilenetv3")
    ap.add_argument("--modnet-repo", default=None)
    ap.add_argument("--modnet-ckpt", default=None)
    ap.add_argument("--repo", default=None, help="vmformer / bgmv2 / matanyone: the clone")
    ap.add_argument("--ckpt", default=None, help="vmformer / bgmv2 / matanyone: the weights")
    ap.add_argument("--mask-thresh", type=int, default=128, help="matanyone oracle mask, /255")
    ap.add_argument("--pred-suffix", default="", help="appended to the prediction folder name")
    ap.add_argument("--parity-ref", default=None, help="run_arms JSON: stock MAD must match")
    ap.add_argument("--parity-clips", type=int, default=5)
    ap.add_argument("--compare", default=None, help="run_arms JSON whose stock (RVM) to compare")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    subset, truth_root = manifest["subset"], args.truth or manifest["truth_root"]
    meta = {c["clip"]: c for c in manifest["clips"]}
    clips = clip_dirs(os.path.join(args.spectrum, subset))
    if args.parity_ref:
        clips = clips[:args.parity_clips]
    adapter = build(args)
    pred_root = args.spectrum.rstrip("/\\") + f"_pred_{args.model}{args.pred_suffix}"
    shutil.rmtree(pred_root, ignore_errors=True)
    mets, extra = (MetricMAD(), MetricMSE(), MetricDTSSD()), full_metric_fns()
    log(f"[info] {args.model} on {manifest['condition']}: {len(clips)} clip-variants; "
        f"warmup {args.warmup}")
    rows, frames, infer_s = [], 0, 0.0
    for i, clip in enumerate(clips, 1):
        m_i = meta[clip]
        out_dir = os.path.join(pred_root, subset, clip, "pha")
        if hasattr(adapter, "prepare"):          # BGMv2's plate, MatAnyone's oracle mask
            adapter.prepare(manifest["condition"], m_i["param"],
                            os.path.join(truth_root, subset, m_i["source_clip"]))
        t0 = time.time()
        adapter.run_clip(os.path.join(args.spectrum, subset, clip, "com"), out_dir)
        infer_s += time.time() - t0
        frames += len(os.listdir(out_dir))
        true_dir = os.path.join(truth_root, subset, m_i["source_clip"], "pha")
        s = score(true_dir, out_dir, *mets, warmup=args.warmup, per_frame=True, extra=extra)
        rows.append({"clip": clip, "level": m_i["level"], "pair_key": m_i["source_clip"],
                     "fg": m_i.get("foreground_clip"),
                     **{m: s[m] for m in METRICS}, "per_frame_mad": s["_per_frame"]["mad"]})
        if i % 24 == 0 or i == len(clips):
            log(f"  [{args.model}] {i}/{len(clips)}  last L{m_i['level']} MAD {s['mad']:.3f}")

    result = {"model": args.model, "condition": manifest["condition"], "spectrum": args.spectrum,
              "truth_root": truth_root, "warmup": args.warmup, "rows": rows,
              "fps": (round(frames / infer_s, 2) if infer_s else 0.0)
                     if getattr(adapter, "FPS_VALID", True) else None,
              "pred_suffix": args.pred_suffix,
              **({"code": adapter.code} if hasattr(adapter, "code") else {}),
              **({"mask_thresh": args.mask_thresh} if args.model == "matanyone" else {}),
              "checkpoint": {"rvm": args.rvm_ckpt, "modnet": args.modnet_ckpt}.get(args.model,
                                                                              args.ckpt)}
    if args.parity_ref:
        with open(args.parity_ref, encoding="utf-8") as fh:
            ref = {r["clip"]: r["mad"] for r in json.load(fh)["arms"]["stock"]["rows"]}
        rel = {r["clip"]: abs(r["mad"] / ref[r["clip"]] - 1) for r in rows}
        ok = max(rel.values()) <= 1e-4
        result["parity"] = {"max_rel": max(rel.values()), "per_clip": rel, "pass": ok}
        log(f"  PARITY vs {os.path.basename(args.parity_ref)}: max rel {max(rel.values()):.2e} "
            f"-> {'PASS' if ok else 'FAIL'}")
    else:
        result["degradation"] = degradation(rows)
        d = result["degradation"]
        log(f"  {args.model} {manifest['condition']}: L0 MAD {d['per_level']['0']['mad'][0]:.3f}, "
            f"top +{d['increase_at_top_pct']}%, rho {d['spearman_rho']}, "
            f"paired {d['paired_increase']['increases']}/{d['paired_increase']['n']}, "
            f"inversions {d['inversions']}")
        if args.compare:
            with open(args.compare, encoding="utf-8") as fh:
                result["compare_rvm"] = degradation(json.load(fh)["arms"]["stock"]["rows"])
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    log(f"[ok] {args.out}")
    return 0 if result.get("parity", {}).get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
