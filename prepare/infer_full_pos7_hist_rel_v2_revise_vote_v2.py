#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-model inference for the vote+FiLM model trained by:
  train_fc_patch_fullimg_film_v2_localweight_rarepatch_revise_vote_v2.py

Key NEW behavior requested:
(1) View-gating (hard suppress disallowed classes per view) before sigmoid
    - prevents "impossible classes" from contributing FP at deployment.
(2) Supports per-class thresholds via --cls-thresholds (optional).
    - If not provided, uses scalar --threshold.

Outputs one H5 per case_id with datasets:
  prob (float32,7), label (uint8,7)

NOTE:
- The official evaluation script can still apply its own thresholds; this script just produces
  probabilities and an optional binarized label.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
from contextlib import nullcontext

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import train_fc_patch_fullimg_film_v2_localweight_rarepatch_revise_vote_v2 as m_full

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser("Infer FULL_pos7_hist_rel_vote (single model) with view-gating")
    p.add_argument("--json", type=Path, required=True, help="JSON list of case_ids (or dicts with case_id).")
    p.add_argument("--images", type=Path, required=True, help="Directory with {case_id}.h5")
    p.add_argument("--labels", type=Path, required=True, help="Directory with {case_id}_label.h5")
    p.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Deprecated compatibility option; the inference checkpoint contains the full backbone.",
    )
    p.add_argument(
        "--disease-json",
        type=Path,
        default=PROJECT_ROOT / "cls_index_find/disease_cases.json",
        help="Used to infer num_classes (same as training).",
    )
    p.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Checkpoint path produced by the training script (best_fc_*.pt).",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for prediction h5 files")

    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=224)
    p.add_argument("--locals-total", type=int, default=8)
    p.add_argument("--locals-greedy", type=int, default=8)
    p.add_argument("--min-dist-ratio", type=float, default=0.5)
    p.add_argument("--min-overlap-ratio", type=float, default=0.1)

    # ROI + erosion
    p.add_argument("--bbox-margin", type=float, default=0.15)
    p.add_argument("--erode-kernel", type=int, default=5)
    p.add_argument("--erode-iters", type=int, default=1)

    # FiLM conditioning (mask variant)
    p.add_argument("--film-hidden", type=int, default=64)
    p.add_argument("--film-scale", type=float, default=0.02, help="[compat] used if --film-scale-pos not set")
    p.add_argument("--film-scale-pos", type=float, default=0.02)
    p.add_argument("--film-scale-mask", type=float, default=0.005)
    p.add_argument("--mask-cond", type=str, default="hist", choices=["none", "hist"])
    p.add_argument("--mask-cond-dropout", type=float, default=0.5)
    p.add_argument("--mask-hist-ids", type=str, default="1,2,3,4,5,6,7,8,9,12,13")
    p.add_argument("--mask-hist-patch-size", type=int, default=64)

    # aggregation weights (used to init vote mixing)
    p.add_argument("--local-total-weight", type=float, default=0.8)
    p.add_argument("--local-scale", type=float, default=-1.0)
    p.add_argument("--global-scale", type=float, default=0.2)

    # vote params
    p.add_argument("--vote-clip", type=float, default=4.0)
    p.add_argument("--vote-lam", type=float, default=0.35)

    # NEW: bounded mix_bias max must match training
    p.add_argument("--mix-bias-max", type=float, default=0.5)

    # NEW: view-gating mapping
    p.add_argument("--cls-allowed", type=str, default=None,
                   help="JSON string or .json path of {view_id:[cls_ids...]}; default uses training DEFAULT_CLS_ALLOWED.")
    p.add_argument("--gate-logit", type=float, default=-20.0,
                   help="Logit value assigned to disallowed classes before sigmoid (more negative -> stronger suppression).")

    # thresholds
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--cls-thresholds", type=str, default=None,
                   help="Optional per-class thresholds. Accepts JSON list or comma list, e.g. \"[0.5,0.3,...]\" or \"0.5,0.3,...\"")

    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--amp", dest="amp", action="store_true", help="Enable AMP autocast on CUDA")
    p.add_argument("--no-amp", dest="amp", action="store_false", help="Disable AMP autocast")
    p.add_argument("--amp-dtype", type=str, default="fp16", choices=["fp16", "bf16"], help="AMP dtype for CUDA")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(amp=True)
    return p.parse_args()


def _amp_context(amp: bool, amp_dtype: str, device: torch.device):
    if not bool(amp) or device.type != "cuda":
        return nullcontext()
    dtype = str(amp_dtype).lower()
    amp_dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    try:
        return torch.autocast(device_type="cuda", dtype=amp_dt)
    except Exception:
        return torch.cuda.amp.autocast(dtype=amp_dt)


def _normalize_ids(raw) -> List[str]:
    ids: List[str] = []
    for e in raw:
        if isinstance(e, dict):
            cid = e.get("case_id") or e.get("id") or e.get("name")
            if cid is None:
                raise ValueError(f"Entry missing case_id: {e}")
            ids.append(str(cid))
        else:
            ids.append(str(e))
    return ids


def load_disease_cases(json_path: Path) -> Dict[str, List[str]]:
    with json_path.open("r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict at root of {json_path}; got {type(data)}")
    cases: Dict[str, List[str]] = {}
    for disease, ids in data.items():
        if not isinstance(ids, list):
            raise ValueError(f"Expected list of IDs for {disease} in {json_path}")
        cases[disease] = [str(cid) for cid in ids]
    return cases


def build_pos_labels(disease_cases: Dict[str, List[str]]) -> Dict[str, List[int]]:
    id_to_classes: Dict[str, List[int]] = {}
    for cls_idx, ids in enumerate(disease_cases.values()):
        for cid in ids:
            id_to_classes.setdefault(str(cid), []).append(cls_idx)
    return id_to_classes


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


class IdWrapper(Dataset):
    def __init__(self, base: Dataset, ids: List[str]):
        self.base = base
        self.ids = ids

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        return self.ids[idx], *item


class ImageOnlyDataset(Dataset):
    def __init__(self, ids: Sequence[str], images_dir: Path):
        self.ids = list(ids)
        self.images_dir = images_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        cid = self.ids[idx]
        img_path = self.images_dir / f"{cid}.h5"
        with h5py.File(img_path, "r") as f:
            img = f["image"][()]
            view_id = int(f["view"][0]) if "view" in f else m_full.VIEW_4CH
        return img, int(view_id)


@dataclass
class ModelSpec:
    ckpt_path: Path
    img_size: int = 224
    patch_size: int = 224
    min_dist_ratio: float = 0.5
    min_overlap_ratio: float = 0.1
    locals_total: int = 8
    locals_greedy: int = 8
    bbox_margin: float = 0.15
    erode_kernel: int = 5
    erode_iters: int = 1
    film_hidden: int = 64
    film_scale_pos: float = 0.02
    film_scale_mask: float = 0.005
    mask_cond: str = "hist"
    mask_hist_ids: Optional[List[int]] = None
    mask_hist_patch_size: int = 64
    mask_cond_dropout: float = 0.5
    local_scale: float = -1.0
    global_scale: float = 0.2
    vote_clip: float = 4.0
    vote_lam: float = 0.35
    out_scale: float = 1.0
    wL_init: float = 0.8
    mix_bias_max: float = 0.5


def _load_ckpt(path: Path) -> Dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("state_dict", ckpt)


def build_model(
    spec: ModelSpec,
    num_classes: int,
    weights: Optional[Path],
    mask_dim: Optional[int],
) -> torch.nn.Module:
    del weights  # Kept in the API so existing inference commands remain valid.
    backbone = m_full.dinov3_vitb16(pretrained=False)
    model = m_full.DinoPatchFullimgFiLMClassifier(
        backbone=backbone,
        num_classes=num_classes,
        pos_dim=m_full.PatchPosFullimgDataset.POS_DIM,
        mask_dim=mask_dim or 0,
        film_hidden=spec.film_hidden,
        film_scale_pos=spec.film_scale_pos,
        film_scale_mask=spec.film_scale_mask,
        mask_cond_dropout=spec.mask_cond_dropout,
        local_scale=spec.local_scale,
        global_scale=spec.global_scale,
        head_hidden=256,
        head_dropout=0.1,
        head_layernorm=True,
        vote_clip=spec.vote_clip,
        vote_lam=spec.vote_lam,
        out_scale=spec.out_scale,
        wL_init=spec.wL_init,
        mix_bias_max=spec.mix_bias_max,
    )
    return model


class PatchPosFullimgDatasetRAM(Dataset):
    POS_DIM = 7

    def __init__(
        self,
        ids: Sequence[str],
        images_dir: Path,
        masks_map: Dict[str, np.ndarray],
        id_to_cls: Dict[str, List[int]],
        transform,
        patch_size: int,
        min_dist_ratio: float,
        min_overlap_ratio: float,
        locals_total: int,
        locals_greedy: int,
        bbox_margin: float,
        erode_kernel: int,
        erode_iters: int,
        mask_cond: str,
        mask_hist_ids: List[int],
        mask_hist_patch_size: int,
        num_classes: int,
        images_map: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.ids = list(ids)
        self.images_dir = images_dir
        self.masks_map = masks_map
        self.id_to_cls = id_to_cls
        self.transform = transform
        self.patch_size = int(patch_size)
        self.min_dist_ratio = float(min_dist_ratio)
        self.min_overlap_ratio = float(min_overlap_ratio)
        self.locals_total = int(locals_total)
        self.locals_greedy = int(locals_greedy)
        self.bbox_margin = float(bbox_margin)
        self.erode_kernel = int(erode_kernel)
        self.erode_iters = int(erode_iters)
        self.num_classes = int(num_classes)

        self.mask_cond = str(mask_cond)
        self.mask_hist_ids = list(mask_hist_ids)
        self.mask_hist_patch_size = int(mask_hist_patch_size)

        self.extra_dim = 10
        self.mask_dim = (
            (1 + len(self.mask_hist_ids) + self.extra_dim)
            if (self.mask_cond == "hist" and len(self.mask_hist_ids) > 0)
            else 0
        )
        self.images_map = images_map

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        cid = self.ids[idx]
        if self.images_map is not None and str(cid) in self.images_map:
            img = self.images_map[str(cid)]
            view_id = m_full.VIEW_4CH
        else:
            img_path = self.images_dir / f"{cid}.h5"
            with h5py.File(img_path, "r") as f:
                img = f["image"][()]
                view_id = int(f["view"][0]) if "view" in f else m_full.VIEW_4CH

        mask = self.masks_map.get(str(cid))
        if mask is None:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)

        patches, pos, mhist = m_full.extract_patches_with_pos_fullimg(
            img=img,
            mask=mask,
            patch_size=self.patch_size,
            view_id=view_id,
            min_dist_ratio=self.min_dist_ratio,
            min_overlap_ratio=self.min_overlap_ratio,
            locals_total=self.locals_total,
            locals_greedy=self.locals_greedy,
            bbox_margin=self.bbox_margin,
            erode_kernel=self.erode_kernel,
            erode_iters=self.erode_iters,
            mask_hist_ids=self.mask_hist_ids if self.mask_cond == "hist" else None,
            mask_hist_patch_size=self.mask_hist_patch_size,
        )

        patch_tensors: List[torch.Tensor] = []
        for pimg in patches:
            t = torch.from_numpy(pimg).permute(2, 0, 1).float() / 255.0
            t = self.transform(t)
            patch_tensors.append(t)
        patches_tensor = torch.stack(patch_tensors, dim=0)

        pos_tensor = torch.from_numpy(pos).float()
        mhist_tensor = torch.from_numpy(mhist).float()

        label = torch.zeros(self.num_classes, dtype=torch.float32)
        for c in self.id_to_cls.get(cid, []):
            label[int(c)] = 1.0

        return patches_tensor, pos_tensor, mhist_tensor, label, int(view_id)


def _collate_image_only(batch):
    cids, imgs, views = zip(*batch)
    return list(cids), list(imgs), list(views)


def _compute_patch_layout(
    mask: np.ndarray,
    view_id: int,
    patch_size: int,
    min_dist_ratio: float,
    min_overlap_ratio: float,
    locals_total: int,
    locals_greedy: int,
    bbox_margin: float,
    erode_kernel: int,
    erode_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    x1, y1, x2, y2 = m_full.mask_bbox(mask, margin=float(bbox_margin))
    bw, bh = max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)

    S = max(bw, bh)
    base_local_size = int(np.clip(round(0.35 * S), 96, 192))
    min_dist = base_local_size * float(min_dist_ratio)

    locals_greedy = max(0, min(int(locals_greedy), int(locals_total)))
    locals_total = max(locals_greedy, int(locals_total))

    mask01 = (mask > 0).astype(np.uint8)
    proposals: List[Tuple[float, float, int]] = []
    extra = m_full.compute_extra_mask_features(mask, view_id=view_id)

    if int(view_id) == m_full.VIEW_4CH:
        junction_size = int(np.clip(round(0.22 * S), 96, 160))
        pts_l = m_full._adjacency_points(mask, 1, 2)
        pts_r = m_full._adjacency_points(mask, 3, 4)

        def _pick_center(pts: np.ndarray) -> Optional[Tuple[float, float]]:
            if pts.size == 0:
                return None
            i = int(len(pts) // 2)
            p = pts[i]
            return float(p[0]), float(p[1])

        c1 = _pick_center(pts_l)
        c2 = _pick_center(pts_r)
        if c1 is not None:
            proposals.append((c1[0], c1[1], junction_size))
        if c2 is not None:
            proposals.append((c2[0], c2[1], junction_size))

    if int(view_id) == m_full.VIEW_LVOT:
        vessel_size = int(np.clip(round(0.22 * S), 96, 160))
        context_size = int(np.clip(round(0.30 * S), 128, 192))
        c_aao = m_full._centroid(mask, 8)
        if c_aao is not None:
            proposals.append((c_aao[0], c_aao[1], vessel_size))

        pts_lv_aao = m_full._adjacency_points(mask, 2, 8)
        if pts_lv_aao.size > 0:
            cy = float(pts_lv_aao[:, 0].mean())
            cx = float(pts_lv_aao[:, 1].mean())
            proposals.append((cy, cx, vessel_size))

            c_lv = m_full._centroid(mask, 2)
            if c_lv is not None and c_aao is not None:
                cy2 = float(0.5 * (c_lv[0] + c_aao[0]))
                cx2 = float(0.5 * (c_lv[1] + c_aao[1]))
                proposals.append((cy2, cx2, context_size))

    if int(view_id) == m_full.VIEW_3VT:
        vessel_size = int(np.clip(round(0.22 * S), 96, 160))
        context_size = int(np.clip(round(0.30 * S), 128, 192))
        cents = []
        for lab in (13, 9, 12):
            c = m_full._centroid(mask, lab)
            if c is not None:
                cents.append(c)
                proposals.append((c[0], c[1], vessel_size))
        if len(cents) >= 2:
            cy = float(np.mean([c[0] for c in cents]))
            cx = float(np.mean([c[1] for c in cents]))
            proposals.append((cy, cx, context_size))
        elif len(cents) == 0:
            pts = np.argwhere(mask01 > 0)
            if pts.size > 0:
                y_mid = int(h * 0.55)
                pts_up = pts[pts[:, 0] < y_mid]
                src = pts_up if pts_up.size > 0 else pts
                for _ in range(2):
                    p = src[random.randrange(len(src))]
                    proposals.append((float(p[0]), float(p[1]), vessel_size))

    centers: List[Tuple[float, float, int]] = []
    for cy, cx, sz in proposals:
        if len(centers) >= locals_total:
            break
        if not all((cx - ox) ** 2 + (cy - oy) ** 2 >= (min_dist * 0.7) ** 2 for oy, ox, _ in centers):
            continue
        centers.append((cy, cx, int(sz)))

    if locals_greedy > 0:
        ek = int(erode_kernel)
        if ek % 2 == 0:
            ek += 1
        ek = max(3, ek)
        ek = min(ek, int(min(h, w) // 2 * 2 + 1))
        mask_core = m_full.binary_erode(mask01, k=ek, iters=int(erode_iters))
        coords = np.argwhere(mask_core > 0)
        if coords.size == 0:
            coords = np.argwhere(mask01 > 0)

        coords_list = coords.tolist()
        random.shuffle(coords_list)
        for cy, cx in coords_list:
            if len(centers) >= locals_greedy:
                break
            if not all((cx - ox) ** 2 + (cy - oy) ** 2 >= min_dist ** 2 for oy, ox, _ in centers):
                continue

            local_size = base_local_size
            half = local_size // 2
            sx = int(np.floor(cx - half))
            sy = int(np.floor(cy - half))
            ex = sx + local_size
            ey = sy + local_size

            sx_clamped = max(0, sx)
            sy_clamped = max(0, sy)
            ex_clamped = min(w, ex)
            ey_clamped = min(h, ey)
            overlap = mask01[sy_clamped:ey_clamped, sx_clamped:ex_clamped]
            overlap_area = float((overlap > 0).sum())
            patch_area = float(local_size * local_size)
            if patch_area > 0 and (overlap_area / patch_area) < float(min_overlap_ratio):
                continue

            centers.append((float(cy), float(cx), 0))

    while len(centers) < locals_total:
        cx = random.uniform(x1, x2)
        cy = random.uniform(y1, y2)
        centers.append((cy, cx, 0))

    denom_x = float(max(w - 1, 1))
    denom_y = float(max(h - 1, 1))
    view_norm = float(int(view_id) - 1) / 4.0

    boxes: List[List[float]] = []
    pos_list: List[List[float]] = []
    for cy, cx, sz_override in centers[:locals_total]:
        local_size = int(sz_override) if int(sz_override) > 0 else base_local_size
        half = local_size // 2
        sx = int(np.floor(cx - half))
        sy = int(np.floor(cy - half))
        ex = sx + local_size
        ey = sy + local_size
        boxes.append([float(sx), float(sy), float(ex), float(ey)])

        cx_img = float(cx) / denom_x
        cy_img = float(cy) / denom_y
        cx_roi = float(cx - x1) / float(bw)
        cy_roi = float(cy - y1) / float(bh)
        s_rel = float(local_size) / float(max(h, w, 1))
        pos_list.append([cx_img, cy_img, cx_roi, cy_roi, s_rel, 0.0, view_norm])

    boxes.append([0.0, 0.0, float(w), float(h)])
    pos_list.append([0.5, 0.5, 0.5, 0.5, 1.0, 1.0, view_norm])

    return np.asarray(boxes, dtype=np.float32), np.asarray(pos_list, dtype=np.float32), extra.astype(np.float32)


def _boxes_to_grid(
    boxes: torch.Tensor,
    out_size: int,
    h: int,
    w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    boxes = boxes.to(device=device, dtype=dtype)
    n = boxes.shape[0]
    sx, sy, ex, ey = boxes.unbind(dim=1)
    xs = torch.linspace(0.0, 1.0, int(out_size), device=device, dtype=dtype).view(1, 1, int(out_size))
    ys = torch.linspace(0.0, 1.0, int(out_size), device=device, dtype=dtype).view(1, int(out_size), 1)
    x = sx.view(n, 1, 1) + xs * (ex - 1.0 - sx).view(n, 1, 1)
    y = sy.view(n, 1, 1) + ys * (ey - 1.0 - sy).view(n, 1, 1)
    denom_x = float(max(w - 1, 1))
    denom_y = float(max(h - 1, 1))
    x_norm = 2.0 * (x / denom_x) - 1.0
    y_norm = 2.0 * (y / denom_y) - 1.0
    grid = torch.stack(
        (x_norm.expand(n, int(out_size), int(out_size)), y_norm.expand(n, int(out_size), int(out_size))),
        dim=-1,
    )
    return grid


def _extract_patches_gpu(
    img_t: torch.Tensor,
    boxes_t: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    _, h, w = img_t.shape
    grid = _boxes_to_grid(boxes_t, int(patch_size), h, w, img_t.device, img_t.dtype)
    img_b = img_t.unsqueeze(0).expand(boxes_t.shape[0], -1, -1, -1)
    patches = F.grid_sample(img_b, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return patches


def _compute_mhist_gpu(
    mask_t: torch.Tensor,
    boxes_t: torch.Tensor,
    mask_hist_ids: List[int],
    mask_hist_patch_size: int,
    extra_t: torch.Tensor,
) -> torch.Tensor:
    h, w = mask_t.shape
    grid = _boxes_to_grid(boxes_t, int(mask_hist_patch_size), h, w, mask_t.device, torch.float32)
    mask_b = mask_t.unsqueeze(0).unsqueeze(0).float().expand(boxes_t.shape[0], 1, h, w)
    patches = F.grid_sample(mask_b, grid, mode="nearest", padding_mode="zeros", align_corners=True).squeeze(1)
    patches = patches.round().to(torch.int64)

    area = float(mask_hist_patch_size * mask_hist_patch_size)
    fg_ratio = (patches > 0).float().mean(dim=(1, 2))
    ratios = [fg_ratio]
    for mid in mask_hist_ids:
        ratios.append((patches == int(mid)).float().mean(dim=(1, 2)))
    mh_base = torch.stack(ratios, dim=1)

    if extra_t.ndim == 1:
        extra_t = extra_t.view(1, -1)
    extra_rep = extra_t.to(device=mask_t.device, dtype=torch.float32).repeat(mh_base.shape[0], 1)
    return torch.cat([mh_base, extra_rep], dim=1)


def _normalize_patches(patches: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(m_full.IMAGENET_MEAN, device=patches.device, dtype=patches.dtype).view(1, 3, 1, 1)
    std = torch.tensor(m_full.IMAGENET_STD, device=patches.device, dtype=patches.dtype).view(1, 3, 1, 1)
    return (patches - mean) / std


def _shift_pad(t: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    h, w = t.shape
    out = torch.zeros_like(t)
    ys = max(0, dy)
    xs = max(0, dx)
    ye = h + min(0, dy)
    xe = w + min(0, dx)
    out[ys:ye, xs:xe] = t[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def _binary_erode_torch(mask01: torch.Tensor, k: int, iters: int) -> torch.Tensor:
    if k <= 1:
        return mask01
    if k % 2 == 0:
        k += 1
    iters = max(int(iters), 1)
    m = mask01.float().unsqueeze(0).unsqueeze(0)
    inv = 1.0 - m
    pad = k // 2
    for _ in range(iters):
        inv = F.max_pool2d(inv, kernel_size=k, stride=1, padding=pad)
    eroded = (1.0 - inv).squeeze(0).squeeze(0)
    return (eroded > 0.5).to(mask01.dtype)


def _mask_bbox_torch(mask01: torch.Tensor) -> Tuple[int, int, int, int]:
    if not bool(mask01.any()):
        h, w = mask01.shape
        return w // 4, h // 4, 3 * w // 4, 3 * h // 4
    ys, xs = torch.nonzero(mask01, as_tuple=True)
    x1 = int(xs.min().item())
    x2 = int(xs.max().item())
    y1 = int(ys.min().item())
    y2 = int(ys.max().item())
    return x1, y1, x2, y2


def _centroid_torch(mask: torch.Tensor, label: int) -> Optional[Tuple[float, float]]:
    pts = torch.nonzero(mask == int(label), as_tuple=False)
    if pts.numel() == 0:
        return None
    y = float(pts[:, 0].float().mean().item())
    x = float(pts[:, 1].float().mean().item())
    return (y, x)


def _adjacency_points_torch(mask: torch.Tensor, a: int, b: int) -> torch.Tensor:
    A = (mask == int(a))
    if not bool(A.any()):
        return torch.zeros((0, 2), device=mask.device, dtype=torch.int64)
    B = (mask == int(b))
    if not bool(B.any()):
        return torch.zeros((0, 2), device=mask.device, dtype=torch.int64)
    Bu = _shift_pad(B, -1, 0)
    Bd = _shift_pad(B, 1, 0)
    Bl = _shift_pad(B, 0, -1)
    Br = _shift_pad(B, 0, 1)
    touch = A & (Bu | Bd | Bl | Br)
    pts = torch.nonzero(touch, as_tuple=False)
    return pts


def _boundary_pixels_torch(mask01: torch.Tensor) -> torch.Tensor:
    if not bool(mask01.any()):
        return mask01
    up = _shift_pad(mask01, -1, 0)
    down = _shift_pad(mask01, 1, 0)
    left = _shift_pad(mask01, 0, -1)
    right = _shift_pad(mask01, 0, 1)
    eroded = mask01 & up & down & left & right
    return mask01 & (~eroded)


def _compute_extra_mask_features_torch(mask: torch.Tensor, view_id: int) -> torch.Tensor:
    h, w = mask.shape
    mn = float(min(h, w))
    feats = torch.zeros((10,), device=mask.device, dtype=torch.float32)

    area_la = float((mask == 1).sum().item())
    area_lv = float((mask == 2).sum().item())
    area_ra = float((mask == 3).sum().item())
    area_rv = float((mask == 4).sum().item())
    area_aao = float((mask == 8).sum().item())
    area_mpa = float((mask == 9).sum().item())
    area_arch = float((mask == 13).sum().item())

    def _safe_ratio(a: float, b: float, eps: float = 1e-6) -> float:
        return float(a) / float(b + eps)

    feats[0] = _safe_ratio(area_lv, area_rv)
    feats[1] = _safe_ratio(area_la, area_lv)
    feats[2] = _safe_ratio(area_ra, area_rv)

    if int(view_id) == m_full.VIEW_4CH:
        pts_l = _adjacency_points_torch(mask, 1, 2)
        pts_r = _adjacency_points_torch(mask, 3, 4)
        if pts_l.numel() > 0 and pts_r.numel() > 0:
            yl = float(pts_l[:, 0].float().mean().item())
            yr = float(pts_r[:, 0].float().mean().item())
            feats[3] = float(abs(yl - yr) / float(max(h, 1)))

    if int(view_id) == m_full.VIEW_LVOT:
        feats[4] = _safe_ratio(area_aao, area_lv)
        LV = (mask == 2)
        area = float(LV.sum().item())
        if area > 0:
            perim = float(_boundary_pixels_torch(LV).sum().item())
            if perim > 0:
                feats[6] = float(4.0 * math.pi * area / (perim * perim + 1e-6))
        if area_aao > 0:
            diam = math.sqrt(4.0 * area_aao / math.pi)
            feats[7] = float(diam / (mn + 1e-6))
            bb = _mask_bbox_torch((mask == 8))
            x1, y1, x2, y2 = bb
            bw = float(max(1, x2 - x1 + 1))
            bh = float(max(1, y2 - y1 + 1))
            feats[8] = float(bw / bh)

    if int(view_id) == m_full.VIEW_3VT:
        if area_arch > 0 and area_mpa > 0:
            feats[5] = _safe_ratio(area_arch, area_mpa)
            diam_arch = math.sqrt(4.0 * area_arch / math.pi)
            feats[9] = float(diam_arch / (mn + 1e-6))

    return feats


def _run_infer_gpu_patches(
    spec: ModelSpec,
    ids: List[str],
    id_to_cls: Dict[str, List[int]],
    images_dir: Path,
    masks_map: Dict[str, np.ndarray],
    weights: Optional[Path],
    num_classes: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    cls_allowed: Dict[int, List[int]],
    gate_logit: float,
    profile_ms: bool = False,
    times_ms: Optional[Dict[str, float]] = None,
    times_data_ms: Optional[Dict[str, float]] = None,
    times_infer_ms: Optional[Dict[str, float]] = None,
    prefetch_factor: Optional[int] = None,
    persistent_workers: Optional[bool] = None,
    amp: bool = False,
    amp_dtype: str = "fp16",
    compile_model: bool = False,
) -> Dict[str, np.ndarray]:
    ds = ImageOnlyDataset(ids, images_dir)
    wrapped = IdWrapper(ds, ids)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
        "worker_init_fn": _seed_worker,
        "collate_fn": _collate_image_only,
    }
    if num_workers > 0:
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)
        if persistent_workers is not None:
            loader_kwargs["persistent_workers"] = bool(persistent_workers)
    loader = DataLoader(wrapped, **loader_kwargs)

    mask_dim = (1 + len(spec.mask_hist_ids or []) + 10) if (spec.mask_cond == "hist" and spec.mask_hist_ids) else 0
    model = build_model(spec, num_classes=num_classes, weights=weights, mask_dim=mask_dim)
    state_dict = _load_ckpt(spec.ckpt_path)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    if compile_model:
        try:
            model = torch.compile(model)
        except Exception as e:  # pragma: no cover
            print(f"[infer] WARN torch.compile failed ({e}); using eager.")
    model.eval()

    out: Dict[str, np.ndarray] = {}
    gate_logit = float(gate_logit)
    use_hist = spec.mask_cond == "hist" and bool(spec.mask_hist_ids)
    mask_hist_ids = [int(x) for x in (spec.mask_hist_ids or [])]

    with torch.no_grad():
        for cids, imgs, views in loader:
            batch_patches: List[torch.Tensor] = []
            batch_pos: List[torch.Tensor] = []
            batch_mhist: List[torch.Tensor] = []
            t0 = time.perf_counter()

            for i, cid in enumerate(cids):
                img = imgs[i]
                view_id = int(views[i])
                mask = masks_map.get(str(cid))
                if mask is None:
                    mask = np.zeros(img.shape[:2], dtype=np.uint8)

                img_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).to(device, non_blocking=True)
                mask_t = torch.from_numpy(mask).to(device, non_blocking=True)

                # GPU layout computation
                mask01 = (mask_t > 0)
                x1, y1, x2, y2 = _mask_bbox_torch(mask01)
                h, w = mask_t.shape
                bw = max(1, x2 - x1 + 1)
                bh = max(1, y2 - y1 + 1)
                S = max(bw, bh)
                base_local_size = int(np.clip(round(0.35 * S), 96, 192))
                min_dist = base_local_size * float(spec.min_dist_ratio)

                locals_greedy = max(0, min(int(spec.locals_greedy), int(spec.locals_total)))
                locals_total = max(locals_greedy, int(spec.locals_total))

                proposals: List[Tuple[float, float, int]] = []
                extra_t = _compute_extra_mask_features_torch(mask_t, view_id=view_id)

                if int(view_id) == m_full.VIEW_4CH:
                    junction_size = int(np.clip(round(0.22 * S), 96, 160))
                    pts_l = _adjacency_points_torch(mask_t, 1, 2)
                    pts_r = _adjacency_points_torch(mask_t, 3, 4)
                    if pts_l.numel() > 0:
                        i_mid = int(pts_l.shape[0] // 2)
                        p = pts_l[i_mid]
                        proposals.append((float(p[0].item()), float(p[1].item()), junction_size))
                    if pts_r.numel() > 0:
                        i_mid = int(pts_r.shape[0] // 2)
                        p = pts_r[i_mid]
                        proposals.append((float(p[0].item()), float(p[1].item()), junction_size))

                if int(view_id) == m_full.VIEW_LVOT:
                    vessel_size = int(np.clip(round(0.22 * S), 96, 160))
                    context_size = int(np.clip(round(0.30 * S), 128, 192))
                    c_aao = _centroid_torch(mask_t, 8)
                    if c_aao is not None:
                        proposals.append((c_aao[0], c_aao[1], vessel_size))

                    pts_lv_aao = _adjacency_points_torch(mask_t, 2, 8)
                    if pts_lv_aao.numel() > 0:
                        cy = float(pts_lv_aao[:, 0].float().mean().item())
                        cx = float(pts_lv_aao[:, 1].float().mean().item())
                        proposals.append((cy, cx, vessel_size))

                        c_lv = _centroid_torch(mask_t, 2)
                        if c_lv is not None and c_aao is not None:
                            cy2 = float(0.5 * (c_lv[0] + c_aao[0]))
                            cx2 = float(0.5 * (c_lv[1] + c_aao[1]))
                            proposals.append((cy2, cx2, context_size))

                if int(view_id) == m_full.VIEW_3VT:
                    vessel_size = int(np.clip(round(0.22 * S), 96, 160))
                    context_size = int(np.clip(round(0.30 * S), 128, 192))
                    cents = []
                    for lab in (13, 9, 12):
                        c = _centroid_torch(mask_t, lab)
                        if c is not None:
                            cents.append(c)
                            proposals.append((c[0], c[1], vessel_size))
                    if len(cents) >= 2:
                        cy = float(np.mean([c[0] for c in cents]))
                        cx = float(np.mean([c[1] for c in cents]))
                        proposals.append((cy, cx, context_size))
                    elif len(cents) == 0 and bool(mask01.any()):
                        pts = torch.nonzero(mask01, as_tuple=False)
                        if pts.numel() > 0:
                            y_mid = int(h * 0.55)
                            pts_up = pts[pts[:, 0] < y_mid]
                            src = pts_up if pts_up.numel() > 0 else pts
                            for _ in range(2):
                                p = src[random.randrange(len(src))]
                                proposals.append((float(p[0].item()), float(p[1].item()), vessel_size))

                centers: List[Tuple[float, float, int]] = []
                for cy, cx, sz in proposals:
                    if len(centers) >= locals_total:
                        break
                    if not all((cx - ox) ** 2 + (cy - oy) ** 2 >= (min_dist * 0.7) ** 2 for oy, ox, _ in centers):
                        continue
                    centers.append((cy, cx, int(sz)))

                if locals_greedy > 0:
                    mask_core = _binary_erode_torch(mask01, k=int(spec.erode_kernel), iters=int(spec.erode_iters))
                    coords = torch.nonzero(mask_core, as_tuple=False)
                    if coords.numel() == 0:
                        coords = torch.nonzero(mask01, as_tuple=False)
                    coords_list = coords.tolist()
                    random.shuffle(coords_list)
                    for cy, cx in coords_list:
                        if len(centers) >= locals_greedy:
                            break
                        if not all((cx - ox) ** 2 + (cy - oy) ** 2 >= min_dist ** 2 for oy, ox, _ in centers):
                            continue
                        local_size = base_local_size
                        half = local_size // 2
                        sx = int(np.floor(cx - half))
                        sy = int(np.floor(cy - half))
                        ex = sx + local_size
                        ey = sy + local_size
                        sx_clamped = max(0, sx)
                        sy_clamped = max(0, sy)
                        ex_clamped = min(w, ex)
                        ey_clamped = min(h, ey)
                        overlap = mask01[sy_clamped:ey_clamped, sx_clamped:ex_clamped]
                        overlap_area = float(overlap.sum().item())
                        patch_area = float(local_size * local_size)
                        if patch_area > 0 and (overlap_area / patch_area) < float(spec.min_overlap_ratio):
                            continue
                        centers.append((float(cy), float(cx), 0))

                while len(centers) < locals_total:
                    cx = random.uniform(x1, x2)
                    cy = random.uniform(y1, y2)
                    centers.append((cy, cx, 0))

                denom_x = float(max(w - 1, 1))
                denom_y = float(max(h - 1, 1))
                view_norm = float(int(view_id) - 1) / 4.0

                boxes = []
                pos_list = []
                for cy, cx, sz_override in centers[:locals_total]:
                    local_size = int(sz_override) if int(sz_override) > 0 else base_local_size
                    half = local_size // 2
                    sx = int(np.floor(cx - half))
                    sy = int(np.floor(cy - half))
                    ex = sx + local_size
                    ey = sy + local_size
                    boxes.append([float(sx), float(sy), float(ex), float(ey)])

                    cx_img = float(cx) / denom_x
                    cy_img = float(cy) / denom_y
                    cx_roi = float(cx - x1) / float(bw)
                    cy_roi = float(cy - y1) / float(bh)
                    s_rel = float(local_size) / float(max(h, w, 1))
                    pos_list.append([cx_img, cy_img, cx_roi, cy_roi, s_rel, 0.0, view_norm])

                boxes.append([0.0, 0.0, float(w), float(h)])
                pos_list.append([0.5, 0.5, 0.5, 0.5, 1.0, 1.0, view_norm])

                boxes_t = torch.tensor(boxes, device=device, dtype=torch.float32)
                pos_t = torch.tensor(pos_list, device=device, dtype=torch.float32)

                patches = _extract_patches_gpu(img_t, boxes_t, int(spec.patch_size))
                if int(spec.img_size) != int(spec.patch_size):
                    patches = F.interpolate(
                        patches,
                        size=(int(spec.img_size), int(spec.img_size)),
                        mode="bilinear",
                        align_corners=True,
                    )
                patches = _normalize_patches(patches)

                mhist_t = None
                if use_hist:
                    mhist_t = _compute_mhist_gpu(
                        mask_t=mask_t,
                        boxes_t=boxes_t,
                        mask_hist_ids=mask_hist_ids,
                        mask_hist_patch_size=int(spec.mask_hist_patch_size),
                        extra_t=extra_t,
                    )

                batch_patches.append(patches)
                batch_pos.append(pos_t)
                if use_hist:
                    batch_mhist.append(mhist_t)

            patches_b = torch.stack(batch_patches, dim=0)
            pos_b = torch.stack(batch_pos, dim=0)
            mhist_b = torch.stack(batch_mhist, dim=0) if use_hist else None
            views_t = torch.as_tensor(views, dtype=torch.int64, device=device)

            infer_start = None
            infer_end = None
            if profile_ms and device.type == "cuda":
                infer_start = torch.cuda.Event(enable_timing=True)
                infer_end = torch.cuda.Event(enable_timing=True)
                infer_start.record()

            with _amp_context(amp, amp_dtype, device):
                logits = model(patches_b, pos_b, mhist_b)

            allowed = m_full.build_allowed_mask_torch(views_t, cls_allowed, num_classes, device=device)
            logits = logits * allowed + gate_logit * (1.0 - allowed)
            prob = torch.sigmoid(logits).float().cpu().numpy()

            infer_ms_val = None
            if profile_ms and device.type == "cuda" and infer_start is not None and infer_end is not None:
                infer_end.record()
                infer_end.synchronize()
                infer_ms_val = float(infer_start.elapsed_time(infer_end))

            t2 = time.perf_counter()

            for j, cid in enumerate(cids):
                out[str(cid)] = prob[j]

            if profile_ms:
                per_item_total = (t2 - t0) * 1000.0 / max(1, len(cids))
                if infer_ms_val is None:
                    per_item_infer = None
                    per_item_data = None
                else:
                    per_item_infer = infer_ms_val / max(1, len(cids))
                    per_item_data = max(0.0, per_item_total - per_item_infer)
                for cid in cids:
                    if times_ms is not None:
                        times_ms[str(cid)] = float(per_item_total)
                    if times_data_ms is not None and per_item_data is not None:
                        times_data_ms[str(cid)] = float(per_item_data)
                    if times_infer_ms is not None and per_item_infer is not None:
                        times_infer_ms[str(cid)] = float(per_item_infer)

    return out


def build_dataset(
    spec: ModelSpec,
    ids: List[str],
    id_to_cls: Dict[str, List[int]],
    images_dir: Path,
    labels_dir: Optional[Path],
    transform,
    num_classes: int,
    masks_map: Optional[Dict[str, np.ndarray]] = None,
    images_map: Optional[Dict[str, np.ndarray]] = None,
) -> Dataset:
    if masks_map is not None:
        return PatchPosFullimgDatasetRAM(
            ids=ids,
            images_dir=images_dir,
            masks_map=masks_map,
            id_to_cls=id_to_cls,
            transform=transform,
            patch_size=spec.patch_size,
            min_dist_ratio=spec.min_dist_ratio,
            min_overlap_ratio=spec.min_overlap_ratio,
            locals_total=spec.locals_total,
            locals_greedy=spec.locals_greedy,
            bbox_margin=spec.bbox_margin,
            erode_kernel=spec.erode_kernel,
            erode_iters=spec.erode_iters,
            mask_cond=spec.mask_cond,
            mask_hist_ids=spec.mask_hist_ids or [],
            mask_hist_patch_size=spec.mask_hist_patch_size,
            num_classes=num_classes,
            images_map=images_map,
        )
    if labels_dir is None:
        raise ValueError("labels_dir is required when masks_map is not provided")
    return m_full.PatchPosFullimgDataset(
        ids=ids,
        images_dir=images_dir,
        labels_dir=labels_dir,
        id_to_cls=id_to_cls,
        transform=transform,
        patch_size=spec.patch_size,
        min_dist_ratio=spec.min_dist_ratio,
        min_overlap_ratio=spec.min_overlap_ratio,
        locals_total=spec.locals_total,
        locals_greedy=spec.locals_greedy,
        bbox_margin=spec.bbox_margin,
        erode_kernel=spec.erode_kernel,
        erode_iters=spec.erode_iters,
        mask_cond=spec.mask_cond,
        mask_hist_ids=spec.mask_hist_ids or [],
        mask_hist_patch_size=spec.mask_hist_patch_size,
        num_classes=num_classes,
    )


def parse_cls_thresholds(raw: Optional[str], num_classes: int, fallback: float) -> np.ndarray:
    if raw is None or str(raw).strip() == "":
        return np.full((num_classes,), float(fallback), dtype=np.float32)
    s = str(raw).strip()
    # tolerate quoted list strings like "\"[0.5,0.5,...]\""
    if (s.startswith("\"") and s.endswith("\"")) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    try:
        if s.startswith("[") or s.startswith("{"):
            arr = json.loads(s)
        else:
            arr = [float(x.strip()) for x in s.split(",") if x.strip() != ""]
        arr = list(arr)
        if len(arr) != num_classes:
            raise ValueError(f"--cls-thresholds length {len(arr)} != num_classes {num_classes}")
        return np.asarray(arr, dtype=np.float32)
    except Exception as e:
        raise ValueError(f"Failed to parse --cls-thresholds={raw}: {e}") from e


def run_infer(
    spec: ModelSpec,
    ids: List[str],
    id_to_cls: Dict[str, List[int]],
    images_dir: Path,
    labels_dir: Optional[Path],
    weights: Optional[Path],
    num_classes: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    cls_allowed: Dict[int, List[int]],
    gate_logit: float,
    masks_map: Optional[Dict[str, np.ndarray]] = None,
    images_map: Optional[Dict[str, np.ndarray]] = None,
    profile_ms: bool = False,
    times_ms: Optional[Dict[str, float]] = None,
    times_data_ms: Optional[Dict[str, float]] = None,
    times_infer_ms: Optional[Dict[str, float]] = None,
    prefetch_factor: Optional[int] = None,
    persistent_workers: Optional[bool] = None,
    amp: bool = False,
    amp_dtype: str = "fp16",
    gpu_patches: bool = False,
    compile_model: bool = False,
) -> Dict[str, np.ndarray]:
    if gpu_patches and masks_map is not None:
        return _run_infer_gpu_patches(
            spec=spec,
            ids=ids,
            id_to_cls=id_to_cls,
            images_dir=images_dir,
            masks_map=masks_map,
            weights=weights,
            num_classes=num_classes,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            cls_allowed=cls_allowed,
            gate_logit=gate_logit,
            profile_ms=profile_ms,
            times_ms=times_ms,
            times_data_ms=times_data_ms,
            times_infer_ms=times_infer_ms,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            amp=amp,
            amp_dtype=amp_dtype,
            compile_model=compile_model,
        )

    transform = m_full.build_transform(spec.img_size)
    ds = build_dataset(
        spec,
        ids,
        id_to_cls,
        images_dir,
        labels_dir,
        transform,
        num_classes,
        masks_map=masks_map,
        images_map=images_map,
    )
    wrapped = IdWrapper(ds, ids)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
        "worker_init_fn": _seed_worker,
    }
    if num_workers > 0:
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)
        if persistent_workers is not None:
            loader_kwargs["persistent_workers"] = bool(persistent_workers)
    loader = DataLoader(wrapped, **loader_kwargs)

    mask_dim = getattr(ds, "mask_dim", None)
    model = build_model(spec, num_classes=num_classes, weights=weights, mask_dim=mask_dim)
    state_dict = _load_ckpt(spec.ckpt_path)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    if compile_model:
        try:
            model = torch.compile(model)
        except Exception as e:  # pragma: no cover
            print(f"[infer] WARN torch.compile failed ({e}); using eager.")
    model.eval()

    out: Dict[str, np.ndarray] = {}
    gate_logit = float(gate_logit)

    with torch.no_grad():
        if profile_ms:
            it = iter(loader)
            while True:
                t0 = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    break
                t1 = time.perf_counter()
                # Dataset returns: patches, pos, mhist, label, view_id
                # IdWrapper adds cid at front -> (cid, patches, pos, mhist, label, view_id)
                cids, patches, pos, mhist, _label, view_id = batch
                t_infer0 = time.perf_counter()
                patches = patches.to(device, non_blocking=True)
                pos = pos.to(device, non_blocking=True)
                mhist = mhist.to(device, non_blocking=True) if model.mask_mlp is not None else None
                with _amp_context(amp, amp_dtype, device):
                    logits = model(patches, pos, mhist)  # (B,K)

                # ===== NEW: hard view-gating =====
                views = torch.as_tensor(view_id, dtype=torch.int64, device=device)
                allowed = m_full.build_allowed_mask_torch(views, cls_allowed, num_classes, device=device)  # (B,K)
                logits = logits * allowed + gate_logit * (1.0 - allowed)

                prob = torch.sigmoid(logits).float().cpu().numpy()
                t_infer1 = time.perf_counter()
                per_item_total = (t_infer1 - t0) * 1000.0 / max(1, len(cids))
                per_item_data = (t1 - t0) * 1000.0 / max(1, len(cids))
                per_item_infer = (t_infer1 - t_infer0) * 1000.0 / max(1, len(cids))
                for i, cid in enumerate(cids):
                    out[str(cid)] = prob[i]
                    if times_ms is not None:
                        times_ms[str(cid)] = float(per_item_total)
                    if times_data_ms is not None:
                        times_data_ms[str(cid)] = float(per_item_data)
                    if times_infer_ms is not None:
                        times_infer_ms[str(cid)] = float(per_item_infer)
        else:
            for batch in loader:
                # Dataset returns: patches, pos, mhist, label, view_id
                # IdWrapper adds cid at front -> (cid, patches, pos, mhist, label, view_id)
                cids, patches, pos, mhist, _label, view_id = batch
                patches = patches.to(device, non_blocking=True)
                pos = pos.to(device, non_blocking=True)
                mhist = mhist.to(device, non_blocking=True) if model.mask_mlp is not None else None
                with _amp_context(amp, amp_dtype, device):
                    logits = model(patches, pos, mhist)  # (B,K)

                # ===== NEW: hard view-gating =====
                views = torch.as_tensor(view_id, dtype=torch.int64, device=device)
                allowed = m_full.build_allowed_mask_torch(views, cls_allowed, num_classes, device=device)  # (B,K)
                logits = logits * allowed + gate_logit * (1.0 - allowed)

                prob = torch.sigmoid(logits).float().cpu().numpy()
                for i, cid in enumerate(cids):
                    out[str(cid)] = prob[i]
    return out


def save_predictions(preds: Dict[str, np.ndarray], out_dir: Path, thresholds: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = thresholds.astype(np.float32).reshape(1, -1)
    for cid, prob in preds.items():
        pred = (prob.reshape(1, -1) >= thr).astype(np.uint8).reshape(-1)
        out_path = out_dir / f"{cid}.h5"
        with h5py.File(out_path, "w") as f:
            f.create_dataset("prob", data=prob.astype(np.float32))
            f.create_dataset("label", data=pred.astype(np.uint8))


def main():
    args = parse_args()
    seed_all(args.seed)

    for pth in [args.json, args.images, args.labels, args.weights, args.disease_json, args.ckpt]:
        if not Path(pth).exists():
            raise FileNotFoundError(f"Path not found: {pth}")

    with args.json.open("r") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise ValueError("--json must be a list")
    ids = _normalize_ids(entries)

    disease_cases = load_disease_cases(args.disease_json)
    num_classes = len(disease_cases)
    id_to_cls = build_pos_labels(disease_cases)

    thresholds = parse_cls_thresholds(args.cls_thresholds, num_classes=num_classes, fallback=float(args.threshold))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Num cases: {len(ids)}, num_classes: {num_classes}")
    print(f"thresholds: {thresholds.tolist()}")

    film_scale_pos = float(args.film_scale_pos) if args.film_scale_pos is not None else float(args.film_scale)

    if args.local_scale is not None and float(args.local_scale) >= 0:
        local_scale = float(args.local_scale)
    else:
        local_scale = float(args.local_total_weight) / float(max(1, args.locals_total))
    global_scale = float(args.global_scale)
    local_eff = float(args.locals_total) * local_scale
    global_eff = global_scale
    out_scale = local_eff + global_eff
    wL_init = local_eff / (local_eff + global_eff + 1e-6)

    cls_allowed = m_full.load_cls_allowed(args.cls_allowed, m_full.DEFAULT_CLS_ALLOWED)
    print(f"cls_allowed (view_id=1..4): {cls_allowed}")
    print(f"gate_logit: {float(args.gate_logit)}")

    spec = ModelSpec(
        ckpt_path=args.ckpt,
        img_size=args.img_size,
        patch_size=args.patch_size,
        min_dist_ratio=args.min_dist_ratio,
        min_overlap_ratio=args.min_overlap_ratio,
        locals_total=args.locals_total,
        locals_greedy=args.locals_greedy,
        bbox_margin=args.bbox_margin,
        erode_kernel=args.erode_kernel,
        erode_iters=args.erode_iters,
        film_hidden=args.film_hidden,
        film_scale_pos=film_scale_pos,
        film_scale_mask=args.film_scale_mask if args.mask_cond == "hist" else 0.0,
        mask_cond=args.mask_cond,
        mask_hist_ids=[int(x) for x in str(args.mask_hist_ids).split(",") if str(x).strip()],
        mask_hist_patch_size=args.mask_hist_patch_size,
        mask_cond_dropout=args.mask_cond_dropout,
        local_scale=local_scale,
        global_scale=global_scale,
        vote_clip=float(args.vote_clip),
        vote_lam=float(args.vote_lam),
        out_scale=out_scale,
        wL_init=wL_init,
        mix_bias_max=float(args.mix_bias_max),
    )

    preds = run_infer(
        spec=spec,
        ids=ids,
        id_to_cls=id_to_cls,
        images_dir=args.images,
        labels_dir=args.labels,
        weights=args.weights,
        num_classes=num_classes,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cls_allowed=cls_allowed,
        gate_logit=float(args.gate_logit),
        amp=bool(args.amp),
        amp_dtype=str(args.amp_dtype),
    )

    save_predictions(preds, args.out_dir, thresholds)
    print(f"Saved predictions to: {args.out_dir}")


if __name__ == "__main__":
    main()
