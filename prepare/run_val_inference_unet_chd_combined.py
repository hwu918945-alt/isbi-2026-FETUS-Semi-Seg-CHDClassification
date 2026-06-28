#!/usr/bin/env python3
"""Run CHD UNet segmentation (train_unet_chd.py preprocessing) + DINOv3 FiLM classifier."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
_sys_p = Path(__file__).resolve().parent
if str(_sys_p) not in sys.path:
    sys.path.insert(0, str(_sys_p))
_dinov3_p = _sys_p / "dinov3"
if _dinov3_p.exists() and str(_dinov3_p) not in sys.path:
    sys.path.insert(0, str(_dinov3_p))
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

logger = logging.getLogger("val_infer_unet_chd")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEG_CKPT = PROJECT_ROOT / "weights/seg/best.pth"
DEFAULT_CLS_SCRIPT = PROJECT_ROOT / "prepare/infer_full_pos7_hist_rel_v2_revise_vote_v2.py"
DEFAULT_CLS_CKPT = PROJECT_ROOT / "weights/cls/best_fc_stage1_k4.pt"
DEFAULT_CLS_WEIGHTS = PROJECT_ROOT / "weights/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
DEFAULT_CLS_DISEASE_JSON = PROJECT_ROOT / "cls_index_find/disease_cases.json"
DEFAULT_CLS_THRESHOLDS = "0.5,0.5,0.5,0.5,0.5,0.5,0.5"


@dataclass
class SegConfig:
    img_size: int
    patch_size: Optional[Tuple[int, int]]
    normalize: str
    mean: Optional[Tuple[float, float, float]]
    std: Optional[Tuple[float, float, float]]
    num_classes: int
    in_channels: int
    base_channels: int
    bilinear: bool
    nnunet_plan: Optional[Path]
    nnunet_plan_config: str
    plan_override: bool
    use_plan_arch: bool


def torch_load_ckpt(path: Path, map_location: str | torch.device):
    """Load a checkpoint compatibly across torch versions (PyTorch 2.6 defaults weights_only=True)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _maybe_set_perf_flags(enable_tf32: bool = True):
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(enable_tf32)
            torch.backends.cudnn.allow_tf32 = bool(enable_tf32)
            torch.backends.cudnn.benchmark = True
            try:
                torch.set_float32_matmul_precision("high" if enable_tf32 else "highest")
            except Exception:
                pass
        except Exception:
            pass


def _set_torch_thread_limits(num_threads: int = 1):
    # Prevent CPU oversubscription when using DataLoader workers.
    try:
        torch.set_num_threads(int(num_threads))
        torch.set_num_interop_threads(int(num_threads))
    except Exception:
        pass


def _enforce_official_constraints(args):
    """Official requirement: workers=2, batch_size=1. Keep persistent workers enabled."""
    enforced = []
    if int(args.seg_batch_size) != 1:
        args.seg_batch_size = 1
        enforced.append("seg_batch_size=1")
    if int(args.cls_batch_size) != 1:
        args.cls_batch_size = 1
        enforced.append("cls_batch_size=1")
    if int(args.seg_num_workers) != 2:
        args.seg_num_workers = 2
        enforced.append("seg_num_workers=2")
    if int(args.cls_num_workers) != 2:
        args.cls_num_workers = 2
        enforced.append("cls_num_workers=2")
    if int(args.seg_num_workers) > 0 and bool(args.no_persistent_workers):
        args.no_persistent_workers = False
        enforced.append("persistent_workers=on")
    if int(args.cls_num_workers) > 0 and not bool(args.cls_persistent_workers):
        args.cls_persistent_workers = True
        enforced.append("cls_persistent_workers=on")
    if enforced:
        logger.info("Enforced official constraints: %s", ", ".join(enforced))


def _amp_context(args, device: torch.device):
    if not bool(getattr(args, "amp", False)) or device.type != "cuda":
        return nullcontext()
    dtype = str(getattr(args, "amp_dtype", "fp16")).lower()
    amp_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    try:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    except Exception:
        return torch.cuda.amp.autocast(dtype=amp_dtype)


def _h5_kwargs(args) -> dict:
    mode = str(args.h5_compression).lower()
    if mode == "none":
        return {}
    if mode == "lzf":
        return {"compression": "lzf"}
    if mode == "gzip":
        return {"compression": "gzip", "compression_opts": int(args.h5_gzip_level)}
    raise ValueError(f"Unknown h5 compression: {args.h5_compression}")


def _safe_h5_open(path: Path, mode: str):
    return h5py.File(path, mode)


def _maybe_compile(model: torch.nn.Module, enable: bool):
    if not enable:
        return model
    try:
        return torch.compile(model)
    except Exception as e:  # pragma: no cover
        logger.warning("torch.compile failed (%s); falling back to eager.", e)
        return model


def parse_args():
    p = argparse.ArgumentParser(description="Run CHD UNet + DINOv3 FiLM on a H5 set.")
    p.add_argument("--images", type=Path, default=None, help="Directory with {case_id}.h5")
    p.add_argument("--val-images", type=Path, default=None, help="Alias for --images")
    p.add_argument("--json", type=Path, default=None, help="Optional JSON list of case ids")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for combined predictions")
    p.add_argument("--tmp-dir", type=Path, default=Path("/tmp/val_infer_unet_fast"))
    p.add_argument("--keep-temp", action="store_true")
    p.add_argument("--stage-out", action="store_true", help="Write outputs to tmp then copy once to --out-dir.")

    # global speed knobs
    p.add_argument("--enable-tf32", dest="enable_tf32", action="store_true", help="Enable TF32 (recommended on RTX 4090D)")
    p.add_argument("--disable-tf32", dest="enable_tf32", action="store_false", help="Disable TF32")
    p.add_argument("--amp", dest="amp", action="store_true", help="Enable AMP autocast on CUDA")
    p.add_argument("--no-amp", dest="amp", action="store_false", help="Disable AMP autocast")
    p.add_argument("--amp-dtype", type=str, default="fp16", choices=["fp16", "bf16"], help="AMP dtype for CUDA")
    p.add_argument("--no-persistent-workers", action="store_true", help="Disable DataLoader persistent workers")

    # H5 compression
    p.add_argument("--h5-compression", type=str, default="lzf", choices=["lzf", "gzip", "none"], help="H5 compression (lzf is fastest)")
    p.add_argument("--h5-gzip-level", type=int, default=1, help="gzip level if h5-compression=gzip (1 is fastest)")
    p.add_argument("--preview-num", type=int, default=0, help="Run a small preview on N cases before full inference.")
    p.add_argument("--preview-out", type=Path, default=Path("preview_vis"), help="Preview visualization output dir.")
    p.add_argument("--preview-seed", type=int, default=42)
    p.add_argument("--profile-ms", action="store_true", help="Record per-case timing (ms). Best with batch_size=1.")
    p.add_argument("--profile-out", type=Path, default=None, help="Optional JSON output path for timing results.")

    # segmentation (UNet)
    p.add_argument("--seg-ckpt", type=Path, default=DEFAULT_SEG_CKPT)
    p.add_argument("--seg-device", type=str, default=None)
    p.add_argument("--seg-batch-size", type=int, default=1)
    p.add_argument("--seg-num-workers", type=int, default=2)
    p.add_argument("--seg-prefetch-factor", type=int, default=4)
    p.add_argument("--write-seg-labels", action="store_true", help="Write seg labels to disk (optional)")
    p.add_argument("--ram-labels", dest="ram_labels", action="store_true", help="Use in-memory seg masks for classification")
    p.add_argument("--no-ram-labels", dest="ram_labels", action="store_false", help="Force seg labels on disk for classification")
    p.set_defaults(ram_labels=True)

    # classifier (DINOv3 FiLM)
    p.add_argument("--cls-script", type=Path, default=DEFAULT_CLS_SCRIPT)
    p.add_argument("--cls-ckpt", type=Path, default=DEFAULT_CLS_CKPT)
    p.add_argument(
        "--cls-weights",
        type=Path,
        default=DEFAULT_CLS_WEIGHTS,
        help="Deprecated compatibility option; the inference checkpoint contains the full backbone.",
    )
    p.add_argument("--cls-disease-json", type=Path, default=DEFAULT_CLS_DISEASE_JSON)
    p.add_argument("--cls-img-size", type=int, default=224)
    p.add_argument("--cls-patch-size", type=int, default=224)
    p.add_argument("--cls-locals-total", type=int, default=8)
    p.add_argument("--cls-locals-greedy", type=int, default=8)
    p.add_argument("--cls-min-dist-ratio", type=float, default=0.5)
    p.add_argument("--cls-min-overlap-ratio", type=float, default=0.1)
    p.add_argument("--cls-bbox-margin", type=float, default=0.15)
    p.add_argument("--cls-erode-kernel", type=int, default=5)
    p.add_argument("--cls-erode-iters", type=int, default=1)
    p.add_argument("--cls-film-hidden", type=int, default=64)
    p.add_argument("--cls-film-scale", type=float, default=0.02)
    p.add_argument("--cls-film-scale-pos", type=float, default=0.02)
    p.add_argument("--cls-film-scale-mask", type=float, default=0.005)
    p.add_argument("--cls-mask-cond", type=str, default="hist")
    p.add_argument("--cls-mask-cond-dropout", type=float, default=0.5)
    p.add_argument("--cls-mask-hist-ids", type=str, default="1,2,3,4,5,6,7,8,9,12,13")
    p.add_argument("--cls-mask-hist-patch-size", type=int, default=64)
    p.add_argument("--cls-local-total-weight", type=float, default=0.8)
    p.add_argument("--cls-agg-mode", type=str, default="topk", choices=["sum", "topk"])
    p.add_argument("--cls-topk", type=int, default=6)
    p.add_argument("--cls-local-scale", type=float, default=-1.0)
    p.add_argument("--cls-global-scale", type=float, default=0.2)
    p.add_argument(
        "--cls-vote",
        type=str,
        default="attn_class",
        choices=["sum", "max", "topk", "lse", "attn_class"],
    )
    p.add_argument("--cls-lse-temp", type=float, default=1.0)
    p.add_argument("--cls-attn-hidden", type=int, default=128)
    p.add_argument("--cls-attn-dropout", type=float, default=0.1)
    p.add_argument("--cls-vote-clip", type=float, default=4.0)
    p.add_argument("--cls-vote-lam", type=float, default=0.35)
    p.add_argument("--cls-mix-bias-max", type=float, default=0.3)
    p.add_argument("--cls-threshold", type=float, default=0.5)
    p.add_argument("--cls-thresholds", type=str, default=DEFAULT_CLS_THRESHOLDS)
    p.add_argument("--cls-batch-size", type=int, default=1)
    p.add_argument("--cls-num-workers", type=int, default=2)
    p.add_argument("--cls-prefetch-factor", type=int, default=4, help="Classifier DataLoader prefetch factor")
    p.add_argument(
        "--cls-persistent-workers",
        dest="cls_persistent_workers",
        action="store_true",
        help="Enable classifier DataLoader persistent workers",
    )
    p.add_argument(
        "--no-cls-persistent-workers",
        dest="cls_persistent_workers",
        action="store_false",
        help="Disable classifier DataLoader persistent workers",
    )
    p.add_argument("--cls-device", type=str, default=None)
    p.add_argument("--cls-allowed", type=str, default=None, help="Optional JSON for view->allowed classes mapping")
    p.add_argument("--cls-gate-logit", type=float, default=-20.0, help="Logit for disallowed classes before sigmoid")
    p.add_argument("--cls-seed", type=int, default=42)
    p.add_argument(
        "--cls-prob-plot-dir",
        type=Path,
        default=None,
        help="If set, save per-class probability distribution plots to this directory.",
    )
    p.add_argument("--cls-prob-plot-bins", type=int, default=50, help="Histogram bins for prob distribution plots.")
    p.add_argument("--compile", dest="compile", action="store_true", help="Enable torch.compile for models.")
    p.add_argument("--no-compile", dest="compile", action="store_false", help="Disable torch.compile.")
    p.add_argument(
        "--cls-reuse-images",
        dest="cls_reuse_images",
        action="store_true",
        help="Reuse images loaded during segmentation for classifier (avoid second H5 read).",
    )
    p.add_argument(
        "--no-cls-reuse-images",
        dest="cls_reuse_images",
        action="store_false",
        help="Do not reuse segmentation images for classifier.",
    )
    p.add_argument(
        "--cls-gpu-patches",
        dest="cls_gpu_patches",
        action="store_true",
        help="Extract classifier patches on GPU to avoid CPU roundtrip.",
    )
    p.add_argument(
        "--no-cls-gpu-patches",
        dest="cls_gpu_patches",
        action="store_false",
        help="Use CPU patch extraction for classifier.",
    )
    p.set_defaults(
        ram_labels=True,
        cls_persistent_workers=True,
        enable_tf32=True,
        amp=True,
        cls_gpu_patches=True,
        cls_reuse_images=False,
        compile=False,
    )
    return p.parse_args()


def ensure_dir(path: Path, clean: bool = False):
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _safe_clean_dir(path: Path) -> None:
    """Remove contents of a directory without deleting the directory itself."""
    if not path.exists() or not path.is_dir():
        return
    for child in path.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except Exception:
            pass


def list_h5_case_ids(images_dir: Path) -> list[str]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{images_dir} is not a directory")
    files = sorted(images_dir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No .h5 files found under {images_dir}")
    return [f.stem for f in files]


def load_case_ids(json_path: Optional[Path], images_dir: Path) -> list[str]:
    if json_path is None:
        return list_h5_case_ids(images_dir)
    with json_path.open("r", encoding="utf-8-sig") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise ValueError("--json must be a list")
    ids: List[str] = []
    for e in entries:
        if isinstance(e, dict):
            cid = e.get("case_id") or e.get("id") or e.get("name")
            if cid is None:
                raise ValueError(f"Split entry missing case identifier: {e}")
            ids.append(str(cid))
        else:
            ids.append(str(e))
    return sorted(ids)


def write_case_json(case_ids: list[str], json_path: Path):
    data = [{"case_id": cid} for cid in case_ids]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _pick_preview_ids(case_ids: list[str], n: int, seed: int) -> list[str]:
    if n <= 0:
        return []
    if n >= len(case_ids):
        return list(case_ids)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(case_ids), size=n, replace=False)
    return [case_ids[i] for i in idx]


def _save_mask_overlay(img: np.ndarray, mask: np.ndarray, out_path: Path, alpha: float = 0.4) -> None:
    if plt is None:
        logger.warning("matplotlib not available; skipping visualization %s", out_path)
        return
    img_disp = img.astype(np.float32)
    if img_disp.max() > 1.5:
        img_disp = img_disp / 255.0
    img_disp = np.clip(img_disp, 0.0, 1.0)

    mask_int = mask.astype(np.int32)
    colors = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [255, 128, 0],
            [128, 0, 255],
            [0, 128, 255],
            [255, 0, 128],
            [0, 255, 128],
            [128, 255, 0],
            [128, 128, 255],
            [255, 128, 128],
            [128, 255, 128],
        ],
        dtype=np.float32,
    )
    color_map = colors[mask_int % len(colors)] / 255.0
    overlay = img_disp * (1.0 - alpha) + color_map * alpha

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_path, dpi=150)
    plt.close()


def to_tensor(img: np.ndarray) -> torch.Tensor:
    if img.ndim == 2:
        img = img[:, :, None]
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return torch.from_numpy(img).permute(2, 0, 1)


def _parse_thresholds(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    s = str(raw).strip()
    # tolerate quoted list strings like "[0.5,0.5,...]"
    if (s.startswith("\"") and s.endswith("\"")) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    if not s:
        return None
    if s.startswith("[") or s.startswith("{"):
        obj = json.loads(s)
        if isinstance(obj, dict) and "thresholds" in obj:
            obj = obj["thresholds"]
        if isinstance(obj, list):
            return [float(x) for x in obj]
        raise ValueError("Invalid thresholds JSON (expected list or {'thresholds': [...]})")
    return [float(x) for x in s.split(",") if x.strip()]


def load_seg_config(ckpt_path: Path) -> SegConfig:
    ckpt = torch_load_ckpt(ckpt_path, map_location="cpu")
    args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    img_size = int(args.get("img_size", 256))
    patch_size = args.get("patch_size", None)
    if isinstance(patch_size, (list, tuple)) and patch_size:
        patch_size = (int(patch_size[0]), int(patch_size[1] if len(patch_size) > 1 else patch_size[0]))
    elif isinstance(patch_size, str) and patch_size:
        parts = [int(x) for x in patch_size.replace("x", ",").split(",") if x.strip()]
        patch_size = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[0])
    elif patch_size is None:
        patch_size = None

    normalize = str(args.get("normalize", "per_image"))
    mean = tuple(float(x) for x in str(args.get("mean", "0.5,0.5,0.5")).split(",")) if normalize == "mean_std" else None
    std = tuple(float(x) for x in str(args.get("std", "0.5,0.5,0.5")).split(",")) if normalize == "mean_std" else None

    num_classes = int(args.get("num_classes", 2))
    in_channels = int(args.get("in_channels", 3))
    base_channels = int(args.get("base_channels", 32))
    bilinear = bool(args.get("bilinear", False))
    nnunet_plan = args.get("nnunet_plan", None)
    nnunet_plan = Path(nnunet_plan) if nnunet_plan else None
    if nnunet_plan is None or not nnunet_plan.exists():
        local_plan = Path(__file__).resolve().parent / "nnUNetPlans.json"
        if local_plan.exists():
            nnunet_plan = local_plan
    nnunet_plan_config = str(args.get("nnunet_plan_config", "2d"))
    plan_override = bool(args.get("plan_override", False))
    use_plan_arch = bool(args.get("use_plan_arch", False))
    if nnunet_plan is not None and nnunet_plan.exists():
        # Force PlanUNet when plan file is available to match trained checkpoints.
        use_plan_arch = True

    # Apply plan override (same as train_unet_chd.py)
    if nnunet_plan is not None and nnunet_plan.exists() and plan_override:
        plan_cfg = load_nnunet_plan(nnunet_plan, nnunet_plan_config)
        patch_size = tuple(plan_cfg["patch_size"])
        plan_norm = plan_cfg.get("normalization_schemes", [])
        if any("ZScore" in str(n) for n in plan_norm):
            normalize = "per_image"
            mean = None
            std = None

    return SegConfig(
        img_size=img_size,
        patch_size=patch_size,
        normalize=normalize,
        mean=mean,
        std=std,
        num_classes=num_classes,
        in_channels=in_channels,
        base_channels=base_channels,
        bilinear=bilinear,
        nnunet_plan=nnunet_plan,
        nnunet_plan_config=nnunet_plan_config,
        plan_override=plan_override,
        use_plan_arch=use_plan_arch,
    )


def load_nnunet_plan(plan_path: Path, config: str) -> Dict[str, object]:
    obj = json.loads(plan_path.read_text())
    if "configurations" not in obj:
        raise ValueError(f"Invalid plan file: {plan_path}")
    if config not in obj["configurations"]:
        raise ValueError(f"Config '{config}' not found in plan {plan_path}")
    return obj["configurations"][config]


def build_unet_model(cfg: SegConfig) -> torch.nn.Module:
    # Import UNet/PlanUNet from local train_unet_chd.py
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from train_unet_chd import PlanUNet, UNet  # type: ignore

    if cfg.use_plan_arch and cfg.nnunet_plan is not None and cfg.nnunet_plan.exists():
        plan_cfg = load_nnunet_plan(cfg.nnunet_plan, cfg.nnunet_plan_config)
        arch_kwargs = plan_cfg.get("architecture", {}).get("arch_kwargs")
        if not arch_kwargs:
            raise ValueError(f"Missing arch_kwargs in plan: {cfg.nnunet_plan}")
        return PlanUNet(cfg.in_channels, cfg.num_classes, arch_kwargs)
    return UNet(cfg.in_channels, cfg.num_classes, cfg.base_channels, cfg.bilinear)


def preprocess_image(img: np.ndarray, cfg: SegConfig) -> Tuple[torch.Tensor, Dict[str, int]]:
    img_t = to_tensor(img)
    _, h, w = img_t.shape
    meta: Dict[str, int] = {"orig_h": int(h), "orig_w": int(w), "mode": 0}

    if cfg.patch_size is not None:
        target_h, target_w = cfg.patch_size
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        if pad_h > 0 or pad_w > 0:
            img_t = F.pad(img_t, (0, pad_w, 0, pad_h), value=0.0)
        _, h2, w2 = img_t.shape
        top = 0
        left = 0
        if h2 != target_h or w2 != target_w:
            top = max(0, (h2 - target_h) // 2)
            left = max(0, (w2 - target_w) // 2)
            img_t = img_t[:, top : top + target_h, left : left + target_w]
        meta.update(
            {
                "mode": 1,
                "pad_h": int(pad_h),
                "pad_w": int(pad_w),
                "top": int(top),
                "left": int(left),
                "target_h": int(target_h),
                "target_w": int(target_w),
            }
        )
    elif cfg.img_size > 0 and (h != cfg.img_size or w != cfg.img_size):
        img_t = F.interpolate(
            img_t.unsqueeze(0),
            size=(cfg.img_size, cfg.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        meta.update({"mode": 2, "target_h": int(cfg.img_size), "target_w": int(cfg.img_size)})

    if cfg.normalize == "per_image":
        mean = img_t.mean(dim=(1, 2), keepdim=True)
        std = img_t.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        img_t = (img_t - mean) / std
    elif cfg.normalize == "mean_std":
        if cfg.mean is None or cfg.std is None:
            raise ValueError("mean/std must be provided when normalize=mean_std")
        mean = torch.tensor(cfg.mean, dtype=img_t.dtype)[:, None, None]
        std = torch.tensor(cfg.std, dtype=img_t.dtype)[:, None, None]
        img_t = (img_t - mean) / std
    return img_t, meta


def restore_mask(pred: np.ndarray, meta: Dict[str, int]) -> np.ndarray:
    orig_h = int(meta["orig_h"])
    orig_w = int(meta["orig_w"])
    mode = int(meta.get("mode", 0))
    if mode == 1:
        target_h = int(meta["target_h"])
        target_w = int(meta["target_w"])
        top = int(meta["top"])
        left = int(meta["left"])
        pad_h = int(meta["pad_h"])
        pad_w = int(meta["pad_w"])
        if pad_h > 0 or pad_w > 0:
            return pred[:orig_h, :orig_w]
        out = np.zeros((orig_h, orig_w), dtype=pred.dtype)
        y1 = min(orig_h, top + target_h)
        x1 = min(orig_w, left + target_w)
        out[top:y1, left:x1] = pred[: y1 - top, : x1 - left]
        return out
    if mode == 2:
        if pred.shape[0] == orig_h and pred.shape[1] == orig_w:
            return pred
        t = torch.from_numpy(pred[None, None].astype(np.float32))
        t = F.interpolate(t, size=(orig_h, orig_w), mode="nearest")
        return t.squeeze(0).squeeze(0).to(torch.uint8).numpy()
    return pred


class SegInferDataset(Dataset):
    def __init__(self, case_ids: list[str], images_dir: Path, cfg: SegConfig, return_raw: bool = False):
        self.case_ids = case_ids
        self.images_dir = images_dir
        self.cfg = cfg
        self.return_raw = bool(return_raw)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, idx: int):
        cid = self.case_ids[idx]
        h5_path = self.images_dir / f"{cid}.h5"
        with _safe_h5_open(h5_path, "r") as hf:
            if "image" not in hf:
                raise ValueError(f"Missing 'image' dataset in {h5_path}")
            img = hf["image"][()]
        img_t, meta = preprocess_image(img, self.cfg)
        if self.return_raw:
            return cid, img_t, meta, img
        return cid, img_t, meta


def _seg_collate(batch: list[tuple]):
    cids = [b[0] for b in batch]
    imgs = torch.stack([b[1] for b in batch], dim=0)
    metas = [b[2] for b in batch]
    if len(batch[0]) >= 4:
        raws = [b[3] for b in batch]
        return cids, imgs, metas, raws
    return cids, imgs, metas


def run_segmentation(
    args,
    case_ids: list[str],
    images_dir: Path,
    label_dir: Path,
    ckpt_path: Path,
    device: torch.device,
    images_map: Optional[dict[str, np.ndarray]] = None,
    times_ms: Optional[dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    cfg = load_seg_config(ckpt_path)
    model = build_unet_model(cfg).to(device)
    ckpt = torch_load_ckpt(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model = _maybe_compile(model, bool(args.compile))
    model.eval()

    if args.write_seg_labels:
        ensure_dir(label_dir, clean=True)
    masks: Dict[str, np.ndarray] = {}

    ds = SegInferDataset(case_ids, images_dir, cfg, return_raw=images_map is not None)
    seg_workers = int(args.seg_num_workers)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(args.seg_batch_size)),
        shuffle=False,
        num_workers=seg_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(seg_workers > 0 and not args.no_persistent_workers),
        prefetch_factor=int(args.seg_prefetch_factor) if seg_workers > 0 else None,
        collate_fn=_seg_collate,
        drop_last=False,
    )

    kw = _h5_kwargs(args)

    with torch.inference_mode():
        if args.profile_ms:
            it = iter(loader)
            while True:
                t0 = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    break
                if len(batch) == 4:
                    cids, imgs, metas, raws = batch
                else:
                    cids, imgs, metas = batch
                    raws = None
                imgs = imgs.to(device, non_blocking=True)
                with _amp_context(args, device):
                    logits = model(imgs)
                if cfg.num_classes <= 1:
                    pred = (torch.sigmoid(logits) > 0.5).to(torch.uint8)
                else:
                    pred = torch.argmax(logits, dim=1).to(torch.uint8)
                pred_np = pred.detach().cpu().numpy()
                t1 = time.perf_counter()
                per_item = (t1 - t0) * 1000.0 / max(1, len(cids))
                for j, cid in enumerate(cids):
                    mask = restore_mask(pred_np[j], metas[j]).astype(np.uint8)
                    masks[str(cid)] = mask
                    if images_map is not None and raws is not None:
                        images_map[str(cid)] = raws[j]
                    if times_ms is not None:
                        times_ms[str(cid)] = float(per_item)
                    if args.write_seg_labels:
                        out_path = label_dir / f"{cid}_label.h5"
                        with _safe_h5_open(out_path, "w") as hf:
                            hf.create_dataset("mask", data=mask, dtype=np.uint8, **kw)
        else:
            for batch in loader:
                if len(batch) == 4:
                    cids, imgs, metas, raws = batch
                else:
                    cids, imgs, metas = batch
                    raws = None
                imgs = imgs.to(device, non_blocking=True)
                with _amp_context(args, device):
                    logits = model(imgs)
                if cfg.num_classes <= 1:
                    pred = (torch.sigmoid(logits) > 0.5).to(torch.uint8)
                else:
                    pred = torch.argmax(logits, dim=1).to(torch.uint8)
                pred_np = pred.detach().cpu().numpy()
                for j, cid in enumerate(cids):
                    mask = restore_mask(pred_np[j], metas[j]).astype(np.uint8)
                    masks[str(cid)] = mask
                    if images_map is not None and raws is not None:
                        images_map[str(cid)] = raws[j]
                    if args.write_seg_labels:
                        out_path = label_dir / f"{cid}_label.h5"
                        with _safe_h5_open(out_path, "w") as hf:
                            hf.create_dataset("mask", data=mask, dtype=np.uint8, **kw)
    return masks


def run_cls(args, json_path: Path, label_dir: Path, cls_out: Path):
    ensure_dir(cls_out, clean=True)
    if not args.cls_script.exists():
        raise FileNotFoundError(f"Classifier script not found: {args.cls_script}")
    json_path = json_path.resolve()
    label_dir = label_dir.resolve()
    cls_out = cls_out.resolve()
    images = args.images.resolve()
    use_ensemble = args.cls_script.name == "infer_p3_film_ensemble_3models.py"
    use_attnclass = args.cls_script.name == "infer_fc_patch_fullimg_film_attnclass.py"
    use_full_v2 = args.cls_script.name in {
        "infer_full_pos7_hist_rel_v2.py",
        "infer_full_pos7_hist_rel_v2_revise.py",
        "infer_full_pos7_hist_rel_v2_revise_vote.py",
        "infer_full_pos7_hist_rel_v2_revise_vote_v2.py",
        "infer_full_pos7_hist_rel_v3_viewmask_balanced_f1fix_hardneg_multiscale.py",
        "infer_full_pos7_hist_rel_v4_aug_topk_hardneg.py",
    }
    use_v4_topk = args.cls_script.name == "infer_full_pos7_hist_rel_v4_aug_topk_hardneg.py"
    use_vote = args.cls_script.name == "infer_full_pos7_hist_rel_v2_revise_vote.py"
    use_vote_v2 = args.cls_script.name == "infer_full_pos7_hist_rel_v2_revise_vote_v2.py"
    if use_ensemble:
        cmd = [
            sys.executable,
            str(args.cls_script),
            "--json", str(json_path),
            "--images", str(images),
            "--labels", str(label_dir),
            "--weights", str(args.cls_weights),
            "--ckpt-e", str(args.cls_ckpt),
            "--out-dir", str(cls_out),
            "--threshold", str(args.cls_threshold),
            "--batch-size", str(args.cls_batch_size),
            "--num-workers", str(args.cls_num_workers),
        ]
    else:
        local_scale = float(args.cls_local_scale)
        if (not use_attnclass) and local_scale < 0:
            denom = max(1, int(args.cls_locals_total))
            local_scale = float(args.cls_local_total_weight) / float(denom)
        cmd = [
            sys.executable,
            str(args.cls_script),
            "--json", str(json_path),
            "--images", str(images),
            "--labels", str(label_dir),
            "--weights", str(args.cls_weights),
            "--ckpt", str(args.cls_ckpt),
            "--out-dir", str(cls_out),
            "--img-size", str(args.cls_img_size),
            "--patch-size", str(args.cls_patch_size),
            "--locals-total", str(args.cls_locals_total),
            "--locals-greedy", str(args.cls_locals_greedy),
            "--min-dist-ratio", str(args.cls_min_dist_ratio),
            "--min-overlap-ratio", str(args.cls_min_overlap_ratio),
            "--bbox-margin", str(args.cls_bbox_margin),
            "--erode-kernel", str(args.cls_erode_kernel),
            "--erode-iters", str(args.cls_erode_iters),
            "--film-hidden", str(args.cls_film_hidden),
            "--film-scale", str(args.cls_film_scale),
            "--film-scale-pos", str(args.cls_film_scale_pos),
            "--film-scale-mask", str(args.cls_film_scale_mask),
            "--mask-cond", str(args.cls_mask_cond),
            "--mask-cond-dropout", str(args.cls_mask_cond_dropout),
            "--mask-hist-ids", str(args.cls_mask_hist_ids),
            "--mask-hist-patch-size", str(args.cls_mask_hist_patch_size),
            "--local-scale", str(local_scale),
            "--global-scale", str(args.cls_global_scale),
            "--threshold", str(args.cls_threshold),
            "--batch-size", str(args.cls_batch_size),
            "--num-workers", str(args.cls_num_workers),
        ]
        if use_v4_topk:
            cmd += [
                "--local-total-weight", str(args.cls_local_total_weight),
                "--agg-mode", str(args.cls_agg_mode),
                "--topk", str(args.cls_topk),
            ]
        if use_vote:
            cmd += [
                "--local-total-weight", str(args.cls_local_total_weight),
                "--vote-clip", str(args.cls_vote_clip),
                "--vote-lam", str(args.cls_vote_lam),
                "--mix-bias-scale", str(1.5),
            ]
        if use_vote_v2:
            cmd += [
                "--local-total-weight", str(args.cls_local_total_weight),
                "--vote-clip", str(args.cls_vote_clip),
                "--vote-lam", str(args.cls_vote_lam),
                "--mix-bias-max", str(args.cls_mix_bias_max),
            ]
        if use_full_v2:
            cmd += ["--disease-json", str(args.cls_disease_json)]
            if args.cls_allowed is not None:
                cmd += ["--cls-allowed", str(args.cls_allowed)]
            if args.cls_gate_logit is not None:
                cmd += ["--gate-logit", str(args.cls_gate_logit)]
        if use_attnclass:
            cmd += [
                "--disease-json", str(args.cls_disease_json),
                "--local-total-weight", str(args.cls_local_total_weight),
                "--vote", str(args.cls_vote),
                "--topk", str(args.cls_topk),
                "--lse-temp", str(args.cls_lse_temp),
                "--attn-hidden", str(args.cls_attn_hidden),
                "--attn-dropout", str(args.cls_attn_dropout),
            ]
    if args.cls_script.name == "infer_full_pos7_hist_rel_v2_revise_vote_v2.py":
        cmd += ["--amp" if bool(args.amp) else "--no-amp", "--amp-dtype", str(args.amp_dtype)]
    if args.cls_device:
        cmd += ["--device", str(args.cls_device)]
    env = os.environ.copy()
    py_path = env.get("PYTHONPATH", "")
    repo_root = Path(__file__).resolve().parent
    dinov3_root = repo_root / "dinov3"
    extra = str(dinov3_root) if dinov3_root.exists() else ""
    base = str(repo_root)
    parts = [base]
    if extra:
        parts.append(extra)
    if py_path:
        parts.append(py_path)
    env["PYTHONPATH"] = ":".join(parts)
    logger.info("Running classifier: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=repo_root)


def _load_infer_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Classifier script not found: {path}")
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    name = f"infer_mod_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _supports_inprocess_v2(args) -> bool:
    return args.cls_script.name == "infer_full_pos7_hist_rel_v2_revise_vote_v2.py"


def run_cls_inprocess_v2(
    args,
    case_ids: list[str],
    images_dir: Path,
    masks_map: dict[str, np.ndarray],
    device: torch.device,
    images_map: Optional[dict[str, np.ndarray]] = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    Optional[dict[str, float]],
    Optional[dict[str, float]],
    Optional[dict[str, float]],
]:
    infer_mod = _load_infer_module(args.cls_script)

    infer_mod.seed_all(int(args.cls_seed))
    disease_cases = infer_mod.load_disease_cases(args.cls_disease_json)
    num_classes = len(disease_cases)
    id_to_cls = infer_mod.build_pos_labels(disease_cases)
    thresholds = infer_mod.parse_cls_thresholds(args.cls_thresholds, num_classes=num_classes, fallback=float(args.cls_threshold))

    cls_device = torch.device(args.cls_device) if args.cls_device else device
    film_scale_pos = float(args.cls_film_scale_pos) if args.cls_film_scale_pos is not None else float(args.cls_film_scale)

    if args.cls_local_scale is not None and float(args.cls_local_scale) >= 0:
        local_scale = float(args.cls_local_scale)
    else:
        local_scale = float(args.cls_local_total_weight) / float(max(1, args.cls_locals_total))
    global_scale = float(args.cls_global_scale)
    local_eff = float(args.cls_locals_total) * local_scale
    global_eff = global_scale
    out_scale = local_eff + global_eff
    wL_init = local_eff / (local_eff + global_eff + 1e-6)

    cls_allowed = infer_mod.m_full.load_cls_allowed(args.cls_allowed, infer_mod.m_full.DEFAULT_CLS_ALLOWED)

    spec = infer_mod.ModelSpec(
        ckpt_path=Path(args.cls_ckpt),
        img_size=int(args.cls_img_size),
        patch_size=int(args.cls_patch_size),
        min_dist_ratio=float(args.cls_min_dist_ratio),
        min_overlap_ratio=float(args.cls_min_overlap_ratio),
        locals_total=int(args.cls_locals_total),
        locals_greedy=int(args.cls_locals_greedy),
        bbox_margin=float(args.cls_bbox_margin),
        erode_kernel=int(args.cls_erode_kernel),
        erode_iters=int(args.cls_erode_iters),
        film_hidden=int(args.cls_film_hidden),
        film_scale_pos=film_scale_pos,
        film_scale_mask=float(args.cls_film_scale_mask) if args.cls_mask_cond == "hist" else 0.0,
        mask_cond=str(args.cls_mask_cond),
        mask_hist_ids=[int(x) for x in str(args.cls_mask_hist_ids).split(",") if str(x).strip()],
        mask_hist_patch_size=int(args.cls_mask_hist_patch_size),
        mask_cond_dropout=float(args.cls_mask_cond_dropout),
        local_scale=local_scale,
        global_scale=global_scale,
        vote_clip=float(args.cls_vote_clip),
        vote_lam=float(args.cls_vote_lam),
        out_scale=out_scale,
        wL_init=wL_init,
        mix_bias_max=float(args.cls_mix_bias_max),
    )

    cls_times_ms: Optional[dict[str, float]] = {} if args.profile_ms else None
    cls_data_ms: Optional[dict[str, float]] = {} if args.profile_ms else None
    cls_infer_ms: Optional[dict[str, float]] = {} if args.profile_ms else None
    preds = infer_mod.run_infer(
        spec=spec,
        ids=case_ids,
        id_to_cls=id_to_cls,
        images_dir=images_dir,
        labels_dir=None,
        weights=Path(args.cls_weights),
        num_classes=num_classes,
        device=cls_device,
        batch_size=int(args.cls_batch_size),
        num_workers=int(args.cls_num_workers),
        cls_allowed=cls_allowed,
        gate_logit=float(args.cls_gate_logit),
        masks_map=masks_map,
        images_map=images_map,
        profile_ms=bool(args.profile_ms),
        times_ms=cls_times_ms,
        times_data_ms=cls_data_ms,
        times_infer_ms=cls_infer_ms,
        prefetch_factor=int(args.cls_prefetch_factor),
        persistent_workers=bool(args.cls_persistent_workers),
        amp=bool(args.amp),
        amp_dtype=str(args.amp_dtype),
        gpu_patches=False,
        compile_model=bool(args.compile),
    )

    labels_map: dict[str, np.ndarray] = {}
    probs_map: dict[str, np.ndarray] = {}
    thr = thresholds.astype(np.float32).reshape(1, -1)
    for cid, prob in preds.items():
        probs_map[str(cid)] = prob.astype(np.float32)
        labels_map[str(cid)] = (prob.reshape(1, -1) >= thr).astype(np.uint8).reshape(-1)
    return labels_map, probs_map, cls_times_ms, cls_data_ms, cls_infer_ms


def collect_cls_outputs(
    case_ids: list[str], cls_out: Path, thresholds: list[float] | None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    labels: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}
    th = np.asarray(thresholds, dtype=np.float32) if thresholds else None
    for cid in case_ids:
        path = cls_out / f"{cid}.h5"
        if not path.exists():
            raise FileNotFoundError(f"Classifier prediction missing: {path}")
        with _safe_h5_open(path, "r") as hf:
            prob = hf["prob"][()].astype(np.float32) if "prob" in hf else None
            if prob is not None:
                probs[cid] = prob
            if th is not None:
                if prob is None:
                    raise ValueError(f"No 'prob' dataset in {path} for thresholding")
                if prob.shape[-1] != th.shape[0]:
                    raise ValueError(f"{path} prob shape {prob.shape} != thresholds {th.shape}")
                labels[cid] = (prob >= th).astype(np.uint8)
            else:
                if "label" not in hf:
                    raise ValueError(f"No 'label' dataset in {path}")
                labels[cid] = hf["label"][()].astype(np.uint8)
    return labels, probs


def save_final_outputs(
    args,
    case_ids: list[str],
    masks: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    out_dir: Path,
    probs: dict[str, np.ndarray] | None = None,
):
    ensure_dir(out_dir)
    kw = _h5_kwargs(args)
    for cid in case_ids:
        mask = masks[cid].astype(np.uint8)
        label = labels[cid].astype(np.uint8)
        prob = probs.get(cid) if probs is not None else None
        out_path = out_dir / f"{cid}.h5"
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        with _safe_h5_open(tmp_path, "w") as hf:
            hf.create_dataset("mask", data=mask, dtype=np.uint8, **kw)
            hf.create_dataset("label", data=label, dtype=np.uint8, **kw)
            if prob is not None:
                hf.create_dataset("prob", data=prob, dtype=np.float32, **kw)
        os.replace(tmp_path, out_path)


def stage_out_copy(src_dir: Path, dst_dir: Path):
    ensure_dir(dst_dir)
    _safe_clean_dir(dst_dir)
    for p in src_dir.glob("*.h5"):
        shutil.copyfile(p, dst_dir / p.name)


def plot_cls_prob_distributions(
    probs: dict[str, np.ndarray],
    out_dir: Path,
    bins: int = 50,
):
    if plt is None:
        logger.warning("matplotlib not available; skip prob distribution plots")
        return
    if not probs:
        logger.warning("No prob predictions found; skip prob distribution plots")
        return
    keys = sorted(probs.keys())
    prob_stack = np.stack([probs[k] for k in keys], axis=0)  # (N, K)
    if prob_stack.ndim != 2:
        logger.warning("Unexpected prob shape %s; skip plots", prob_stack.shape)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    num_classes = prob_stack.shape[1]
    for k in range(num_classes):
        vals = prob_stack[:, k]
        plt.figure(figsize=(6, 4))
        plt.hist(vals, bins=int(bins), range=(0.0, 1.0), color="#4C78A8", alpha=0.85, edgecolor="black", linewidth=0.4)
        plt.title(f"Class {k} prob distribution (N={len(vals)})")
        plt.xlabel("Probability")
        plt.ylabel("Count")
        mean = float(np.mean(vals))
        median = float(np.median(vals))
        plt.axvline(mean, color="#F58518", linestyle="--", linewidth=1.2, label=f"mean={mean:.3f}")
        plt.axvline(median, color="#54A24B", linestyle=":", linewidth=1.2, label=f"median={median:.3f}")
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()
        out_path = out_dir / f"cls{k}_prob_dist.png"
        plt.savefig(out_path, dpi=150)
        plt.close()


def run_preview(args, case_ids: list[str]) -> None:
    preview_ids = _pick_preview_ids(case_ids, args.preview_num, args.preview_seed)
    if not preview_ids:
        return
    logger.info("Running preview on %d cases", len(preview_ids))

    temp_root = args.tmp_dir / "preview"
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    seg_labels = temp_root / "seg_labels"
    vis_dir = args.preview_out

    device = torch.device(args.seg_device) if args.seg_device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.ram_labels and not _supports_inprocess_v2(args):
        logger.warning("RAM labels require in-process v2 classifier; falling back to label files.")
        args.ram_labels = False
        args.write_seg_labels = True

    if args.ram_labels:
        args.write_seg_labels = False
    elif not args.write_seg_labels:
        args.write_seg_labels = True

    seg_times_ms: Optional[dict[str, float]] = {} if args.profile_ms else None
    masks = run_segmentation(
        args=args,
        case_ids=preview_ids,
        images_dir=args.images,
        label_dir=seg_labels,
        ckpt_path=args.seg_ckpt,
        device=device,
        times_ms=seg_times_ms,
    )

    if args.ram_labels:
        cls_labels_map, _cls_probs_map, cls_times_ms, cls_data_ms, cls_infer_ms = run_cls_inprocess_v2(
            args=args,
            case_ids=preview_ids,
            images_dir=args.images,
            masks_map=masks,
            device=device,
        )
    else:
        cls_cases_json = temp_root / "cls_case_list.json"
        cls_out = temp_root / "cls_preds"
        write_case_json(preview_ids, cls_cases_json)
        run_cls(args, cls_cases_json, seg_labels, cls_out)
        thresholds = _parse_thresholds(args.cls_thresholds)
        cls_labels_map, _cls_probs_map = collect_cls_outputs(preview_ids, cls_out, thresholds)
        cls_times_ms = None
        cls_data_ms = None
        cls_infer_ms = None

    for cid in preview_ids:
        h5_path = args.images / f"{cid}.h5"
        with h5py.File(h5_path, "r") as hf:
            img = hf["image"][()]
            view = int(hf["view"][0]) if "view" in hf else -1
        mask = masks[cid]
        _save_mask_overlay(img, mask, vis_dir / f"{cid}_overlay.png")
        msg = f"Preview case {cid} view={view} cls_label={cls_labels_map[cid].tolist()}"
        if args.profile_ms and seg_times_ms is not None:
            seg_ms = seg_times_ms.get(cid)
            cls_ms = cls_times_ms.get(cid) if cls_times_ms is not None else None
            cls_data = cls_data_ms.get(cid) if cls_data_ms is not None else None
            cls_infer = cls_infer_ms.get(cid) if cls_infer_ms is not None else None
            if seg_ms is not None:
                msg += f" seg_ms={seg_ms:.2f}"
            if cls_ms is not None:
                msg += f" cls_ms={cls_ms:.2f}"
            if cls_data is not None:
                msg += f" cls_data_ms={cls_data:.2f}"
            if cls_infer is not None:
                msg += f" cls_infer_ms={cls_infer:.2f}"
            if seg_ms is not None and cls_ms is not None:
                msg += f" total_ms={seg_ms + cls_ms:.2f}"
        logger.info(msg)
    logger.info("Preview visualizations saved to %s", vis_dir)


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    args = parse_args()
    _set_torch_thread_limits(1)
    # Defaults are aligned with official settings; allow overrides when explicitly provided.
    _maybe_set_perf_flags(enable_tf32=bool(args.enable_tf32))
    _enforce_official_constraints(args)
    if bool(args.cls_gpu_patches):
        args.cls_reuse_images = True
    device = torch.device(args.seg_device) if args.seg_device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.images is None and args.val_images is not None:
        args.images = args.val_images
    if args.images is None:
        raise ValueError("Missing --images (or --val-images) directory.")

    case_ids = load_case_ids(args.json, args.images)
    logger.info("Found %d cases", len(case_ids))

    temp_root = args.tmp_dir
    if args.keep_temp:
        ensure_dir(temp_root)
    else:
        if temp_root.exists():
            shutil.rmtree(temp_root)
        ensure_dir(temp_root)

    if args.preview_num and args.preview_num > 0:
        run_preview(args, case_ids)

    seg_labels = temp_root / "seg_labels"
    use_inprocess = bool(args.ram_labels)
    if args.ram_labels and not _supports_inprocess_v2(args):
        logger.warning("RAM labels require in-process v2 classifier; falling back to label files.")
        use_inprocess = False
        args.ram_labels = False

    if use_inprocess:
        args.write_seg_labels = False
    elif not args.write_seg_labels:
        args.write_seg_labels = True
    logger.info(
        "RAM labels=%s inprocess=%s write_seg_labels=%s",
        bool(args.ram_labels),
        bool(use_inprocess),
        bool(args.write_seg_labels),
    )
    logger.info(
        "Seg loader: batch=%d workers=%d prefetch=%s persistent=%s",
        int(args.seg_batch_size),
        int(args.seg_num_workers),
        str(args.seg_prefetch_factor) if int(args.seg_num_workers) > 0 else "NA",
        str(not args.no_persistent_workers) if int(args.seg_num_workers) > 0 else "NA",
    )
    logger.info(
        "Cls loader: batch=%d workers=%d prefetch=%s persistent=%s",
        int(args.cls_batch_size),
        int(args.cls_num_workers),
        str(args.cls_prefetch_factor) if int(args.cls_num_workers) > 0 else "NA",
        str(bool(args.cls_persistent_workers)) if int(args.cls_num_workers) > 0 else "NA",
    )
    logger.info(
        "AMP=%s AMP dtype=%s",
        bool(args.amp),
        str(args.amp_dtype),
    )

    seg_times_ms: Optional[dict[str, float]] = {} if args.profile_ms else None
    images_map: Optional[dict[str, np.ndarray]] = {} if args.cls_reuse_images else None
    masks = run_segmentation(
        args=args,
        case_ids=case_ids,
        images_dir=args.images,
        label_dir=seg_labels,
        ckpt_path=args.seg_ckpt,
        device=device,
        images_map=images_map,
        times_ms=seg_times_ms,
    )

    if use_inprocess:
        cls_labels_map, cls_probs_map, cls_times_ms, cls_data_ms, cls_infer_ms = run_cls_inprocess_v2(
            args=args,
            case_ids=case_ids,
            images_dir=args.images,
            masks_map=masks,
            device=device,
            images_map=images_map,
        )
    else:
        cls_cases_json = temp_root / "cls_case_list.json"
        cls_out = temp_root / "cls_preds"
        write_case_json(case_ids, cls_cases_json)
        run_cls(args, cls_cases_json, seg_labels, cls_out)
        thresholds = _parse_thresholds(args.cls_thresholds)
        cls_labels_map, cls_probs_map = collect_cls_outputs(case_ids, cls_out, thresholds)
        cls_times_ms = None
        cls_data_ms = None
        cls_infer_ms = None

    if args.stage_out:
        logger.info("stage-out enabled: using atomic replace in output directory (no extra copy).")
    save_final_outputs(args, case_ids, masks, cls_labels_map, args.out_dir, cls_probs_map)
    if args.cls_prob_plot_dir is not None:
        plot_cls_prob_distributions(cls_probs_map, args.cls_prob_plot_dir, bins=args.cls_prob_plot_bins)
    if args.profile_ms:
        profile_path = args.profile_out or (args.out_dir / "profile_ms.json")
        rows = []
        for cid in case_ids:
            seg_ms = seg_times_ms.get(cid) if seg_times_ms is not None else None
            cls_ms = cls_times_ms.get(cid) if cls_times_ms is not None else None
            cls_data = cls_data_ms.get(cid) if cls_data_ms is not None else None
            cls_infer = cls_infer_ms.get(cid) if cls_infer_ms is not None else None
            if seg_ms is None and cls_ms is None:
                continue
            total_ms = None
            if seg_ms is not None and cls_ms is not None:
                total_ms = float(seg_ms) + float(cls_ms)
            rows.append(
                {
                    "case_id": str(cid),
                    "seg_ms": seg_ms,
                    "cls_ms": cls_ms,
                    "cls_data_ms": cls_data,
                    "cls_infer_ms": cls_infer,
                    "total_ms": total_ms,
                }
            )
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        logger.info("Timing profile saved to %s", profile_path)
    logger.info("Combined predictions written to %s", args.out_dir)
    if not args.keep_temp:
        shutil.rmtree(temp_root)


if __name__ == "__main__":
    main()
