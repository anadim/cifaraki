#!/usr/bin/env python3
"""
Wave-3 Arm 2 (wave3_35k_polish) — Full Tiniest (97,530 params)
High-Margin FP32 + Layer-Sensitivity-Weighted Entropy-Constrained QAT + Frozen-Code Polish
+ Multi-Strategy Context rANS Coding + Optimal Reflect-Pad TTA.

100% leak-free, pure CIFAR-10 (zero external data, zero pretrained weights, zero test_batch):
  - Strictly trains on train_idx_45k.npy from cifar10_train_only.tar.gz.
  - Distills from clean 45k-only teacher(s) in teachers_dir (e.g. PreActResNet-34 97.22% 10v
    + any additional clean pure-CIFAR-10 *_train_10v_fp16.npy logits).
  - Evaluates honestly on disjoint dev_idx_5k.npy via fresh canonical archive extraction.

Subcommands:
  python -u train_and_export.py stage1  [args...]
  python -u train_and_export.py stage2  [args...]
  python -u train_and_export.py polish  [args...]
  python -u train_and_export.py export  [args...]
  python -u train_and_export.py verify  [args...]
"""
import argparse
from bisect import bisect_right
import copy
import glob
import hashlib
import importlib.util
import io
from itertools import accumulate
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CL = torch.channels_last
NORM_MEAN = (125.0, 123.0, 114.0)
NORM_STD = (63.0, 62.0, 67.0)

PW_QMAX = 5
PW_K = 2 * PW_QMAX + 1  # 11 levels: {-5..+5}
DW_QMAX = 7
DW_K = 2 * DW_QMAX + 1  # 15 levels: {-7..+7}
AUX_K_DEFAULT = 64      # 6-bit min-max: {0..63}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path):
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ============================================================================
# Strict Leak-Free 45k/5k Data Loading
# ============================================================================
def load_data(data_dir="."):
    data_dir = Path(data_dir)
    tr_idx = np.load(data_dir / "train_idx_45k.npy")
    dv_idx = np.load(data_dir / "dev_idx_5k.npy")
    assert tr_idx.shape == (45000,) and dv_idx.shape == (5000,)
    assert len(set(tr_idx.tolist()) & set(dv_idx.tolist())) == 0, "LEAK: overlap!"
    assert np.array_equal(np.sort(np.concatenate([tr_idx, dv_idx])), np.arange(50000))

    batches = {}
    with tarfile.open(data_dir / "cifar10_train_only.tar.gz", "r:gz") as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            assert "test_batch" not in base.lower(), f"FORBIDDEN: {m.name}"
            if base.startswith("data_batch_") and m.isfile():
                idx = int(base.split("_")[-1])
                with tar.extractfile(m) as f:
                    d = pickle.load(f, encoding="bytes")
                batches[idx] = (
                    d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(),  # NHWC uint8
                    np.array(d[b"labels"], dtype=np.int64),
                )
    assert sorted(batches.keys()) == [1, 2, 3, 4, 5]
    x_all = np.concatenate([batches[i][0] for i in range(1, 6)], axis=0)
    y_all = np.concatenate([batches[i][1] for i in range(1, 6)], axis=0)
    assert x_all.shape == (50000, 32, 32, 3) and y_all.shape == (50000,)
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_dv, y_dv = x_all[dv_idx], y_all[dv_idx]
    assert np.all(np.bincount(y_tr, minlength=10) == 4500)
    assert np.all(np.bincount(y_dv, minlength=10) == 500)
    return x_tr, y_tr, x_dv, y_dv


def norm_nchw_from_u8_nhwc(x_np, device="cuda"):
    t = torch.from_numpy(x_np).to(device, non_blocking=True).float()
    mean = torch.tensor(NORM_MEAN, device=device).view(1, 1, 1, 3)
    std = torch.tensor(NORM_STD, device=device).view(1, 1, 1, 3)
    return ((t - mean) / std).permute(0, 3, 1, 2).contiguous()


# ============================================================================
# Clean 45k PreActResNet-34 Live Teacher + Cached Pure-CIFAR-10 10v Logits
# ============================================================================
class PreActBlock(nn.Module):
    def __init__(self, in_p, out_p, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_p)
        self.conv1 = nn.Conv2d(in_p, out_p, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_p)
        self.conv2 = nn.Conv2d(out_p, out_p, 3, stride=1, padding=1, bias=False)
        self.sc = nn.Conv2d(in_p, out_p, 1, stride=stride, bias=False) if (stride != 1 or in_p != out_p) else None

    def forward(self, x):
        o = F.relu(self.bn1(x), inplace=True)
        sc = self.sc(o) if self.sc is not None else x
        o = self.conv1(o)
        o = self.conv2(F.relu(self.bn2(o), inplace=True))
        return o + sc


class PreActResNet34(nn.Module):
    def __init__(self, blocks=(3, 4, 6, 3), ch=(64, 128, 256, 512), num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, ch[0], 3, stride=1, padding=1, bias=False)
        self.l1 = self._mk(ch[0], ch[0], blocks[0], 1)
        self.l2 = self._mk(ch[0], ch[1], blocks[1], 2)
        self.l3 = self._mk(ch[1], ch[2], blocks[2], 2)
        self.l4 = self._mk(ch[2], ch[3], blocks[3], 2)
        self.bn = nn.BatchNorm2d(ch[3])
        self.fc = nn.Linear(ch[3], num_classes)

    @staticmethod
    def _mk(i, o, n, s):
        return nn.Sequential(*([PreActBlock(i, o, s)] + [PreActBlock(o, o, 1) for _ in range(n - 1)]))

    def forward(self, x):
        x = self.conv1(x)
        x = self.l4(self.l3(self.l2(self.l1(x))))
        x = F.adaptive_avg_pool2d(F.relu(self.bn(x), inplace=True), 1).flatten(1)
        return self.fc(x)


class TeacherBundle:
    """Loads clean 45k cached *_train_10v_fp16.npy logits + optional live prn34_best.pt."""
    def __init__(self, teachers_dir, y_tr_np, x_dv_np=None, y_dv_np=None, use_live=True, device="cuda"):
        teachers_dir = Path(teachers_dir)
        assert "pretrained" not in str(teachers_dir).lower(), "FORBIDDEN pretrained path!"
        npy_files = sorted(glob.glob(str(teachers_dir / "*_train_10v_fp16.npy")))
        npy_files = [p for p in npy_files if "pretrained" not in p.lower()]
        assert len(npy_files) >= 1, f"No *_train_10v_fp16.npy found in {teachers_dir}"

        logits_list = []
        weights = []
        self.cached_names = []
        for p in npy_files:
            arr = np.load(p).astype(np.float32)
            assert arr.shape == (45000, 10), f"Bad shape {arr.shape} for {p}"
            tr_acc = float((arr.argmax(1) == y_tr_np).mean())
            name = Path(p).name
            self.cached_names.append(name)
            # Weight clean 45k teachers: strong ResNet/WRN teachers higher than smaller Wide-Tiniest
            low = name.lower()
            w = 0.20 if "wtiniest" in low else (0.45 if "wrn2810" in low else 0.40)
            weights.append(w)
            print(f"[TeacherCache] Loaded {name}: shape={arr.shape}, std={arr.std():.3f}, train_acc={tr_acc*100:.3f}%, rel_w={w}", flush=True)
            logits_list.append(arr)
        w_sum = sum(weights)
        norm_w = [w / w_sum for w in weights]
        ens_logits = sum(w * a for w, a in zip(norm_w, logits_list)).astype(np.float32)
        ens_tr_acc = float((ens_logits.argmax(1) == y_tr_np).mean())
        print(f"[TeacherCache] Ensemble of {len(logits_list)} teacher(s) ({self.cached_names}, w={[round(w,3) for w in norm_w]}): std={ens_logits.std():.3f}, train_acc={ens_tr_acc*100:.3f}%", flush=True)
        self.cached_logits = torch.from_numpy(ens_logits).to(device)

        self.live_model = None
        self.renorm_scale = None
        self.renorm_shift = None
        self.live_name = None
        prn_pt = teachers_dir / "prn34_best.pt"
        if use_live and prn_pt.exists():
            ck = torch.load(prn_pt, map_location="cpu", weights_only=False)
            assert ck.get("pretrained", True) is False, "FORBIDDEN pretrained checkpoint!"
            m = PreActResNet34().to(device, memory_format=CL)
            sd = {k: v.to(device).float() if v.dtype.is_floating_point else v.to(device) for k, v in ck["state_dict"].items()}
            m.load_state_dict(sd)
            m.eval().requires_grad_(False).half()
            self.live_model = m
            self.live_name = f"prn34_best.pt(ep{ck.get('best_epoch')},1v={ck.get('dev_1v')},10v={ck.get('dev_10v')})"
            t_mean = torch.tensor(ck["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            t_std = torch.tensor(ck["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            s_mean = torch.tensor([v / 255.0 for v in NORM_MEAN], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            s_std = torch.tensor([v / 255.0 for v in NORM_STD], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            # x_01 = x_stu * s_std + s_mean  =>  x_tch = (x_01 - t_mean) / t_std = x_stu * (s_std/t_std) + (s_mean - t_mean)/t_std
            self.renorm_scale = (s_std / t_std).half()
            self.renorm_shift = ((s_mean - t_mean) / t_std).half()
            if x_dv_np is not None and y_dv_np is not None:
                x_dv = norm_nchw_from_u8_nhwc(x_dv_np, device).half()
                y_dv = torch.from_numpy(y_dv_np).to(device)
                with torch.inference_mode():
                    outs = []
                    for xb in x_dv.split(256):
                        xt = (xb * self.renorm_scale + self.renorm_shift).to(memory_format=CL)
                        outs.append(self.live_model(xt).float())
                    acc1 = float((torch.cat(outs).argmax(1) == y_dv).float().mean().item())
                print(f"[TeacherLive] Verified {self.live_name}: renorm dev_1v={acc1*100:.2f}%", flush=True)

    @torch.no_grad()
    def get_target_probs(self, x_stu_fp16, cached_probs_mixed, T, w_live):
        if self.live_model is None or w_live <= 0.0:
            return cached_probs_mixed
        xt = (x_stu_fp16 * self.renorm_scale + self.renorm_shift).to(memory_format=CL)
        z_live = self.live_model(xt).float()
        p_live = F.softmax(z_live / T, dim=1)
        if w_live >= 1.0:
            return p_live
        return w_live * p_live + (1.0 - w_live) * cached_probs_mixed


# ============================================================================
# Full Tiniest (97,530 params) Layout & Exact Forward Pass
# ============================================================================
def shapes():
    L = []
    def c(a, b, k):
        L.extend([(b, a, k, k), (b,)])
    def n(b):
        L.extend([(b,), (b,)])
    c(3, 48, 3)
    n(48)
    for d in (48, 80):
        if d == 80:
            c(3, 80, 4)
            n(80)
        for _ in range(3):
            for k in (3, 7, 7):
                c(1, d // 4, k)
            n(d)
            c(d, 2 * d, 1)
            c(d, d, 1)
            L.append((d,))
    L.extend([(10, 80), (10,)])
    return L


LAYOUT = shapes()
PARAMS = sum(map(math.prod, LAYOUT))
assert PARAMS == 97530


def bank(shape):
    return 2 if len(shape) == 1 else int(shape[-1] != 1)


# Sensitivity weights:
# Bank 0 (12 PW layers): l1..l3 protected (~0.5x), l4..l6 compressed harder (~1.2x)
PW_SENS_ALPHA = [
    0.45, 0.45,  # l1.fc1, l1.fc2 (32x32, 48ch)
    0.50, 0.50,  # l2.fc1, l2.fc2
    0.55, 0.55,  # l3.fc1, l3.fc2
    1.15, 1.10,  # l4.fc1, l4.fc2 (16x16, 80ch)
    1.25, 1.20,  # l5.fc1, l5.fc2
    1.30, 1.20,  # l6.fc1, l6.fc2
]
# Bank 1 (21 DW + stem + ds + head layers): stem & head protected; 7x7 DW & ds gently compressed
DW_SENS_ALPHA = [
    0.04,                    # conv1 stem (48,3,3,3) = 1296
    0.18, 0.28, 0.30,        # l1 dw1(3x3), dw2(7x7), dw3(7x7)
    0.18, 0.28, 0.30,        # l2 dw
    0.20, 0.30, 0.32,        # l3 dw
    0.45,                    # dsconv (80,3,4,4) = 3840
    0.30, 0.55, 0.60,        # l4 dw
    0.35, 0.60, 0.65,        # l5 dw
    0.35, 0.60, 0.65,        # l6 dw
    0.02,                    # fc head (10,80) = 800
]


def network(x, w):
    v = iter(w)
    def c(x, p=0, g=1, d=1, s=1):
        return F.conv2d(x, next(v), next(v), s, p, d, g)
    def n(x):
        return F.layer_norm(x.movedim(1, 3), (x.size(1),), next(v), next(v)).movedim(3, 1)
    x = n(c(x, 1))
    for k in (12, 20):
        if k == 20:
            x = n(c(x, 1, 16, 1, 2))
        for _ in range(3):
            a, b, e, h = x.chunk(4, 1)
            z = torch.cat((a, c(b, 1, k), c(e, 3, k), c(F.avg_pool2d(h, 3, 1, 1), 9, k, 3)), 1)
            a, b = c(n(z)).chunk(2, 1)
            x = c(a * a.clamp_max(4).exp().tanh() * b) + x * next(v)[None, :, None, None]
    return F.linear(x.mean((2, 3)), next(v), next(v))


# ============================================================================
# Fast Pure-GPU Augmentation + Exact CutMix/MixUp Label & Cached-Logit Mixing
# ============================================================================
class GPUAugBatches:
    """Zero-CPU-sync GPU augmentation supporting Flip, ReflectCrop, Mild Affine, ColorJitter, CutMix, MixUp, Cutout."""
    def __init__(self, x_u8_nhwc, y_np, cached_logits_gpu, batch, kd_T=1.6):
        self.b = batch
        self.N = len(y_np)
        self.steps = self.N // batch
        self.x_u8 = torch.from_numpy(x_u8_nhwc).cuda().permute(0, 3, 1, 2).contiguous()  # (N,3,32,32) uint8
        self.y = torch.from_numpy(y_np).cuda()
        self.cached_logits = cached_logits_gpu  # (N, 10) float32
        self.kd_T = kd_T
        self.cached_probs = F.softmax(self.cached_logits / kd_T, dim=1)

        self.mean = torch.tensor([v / 255.0 for v in NORM_MEAN], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([v / 255.0 for v in NORM_STD], device="cuda").view(1, 3, 1, 1)
        self.ar32 = torch.arange(32, device="cuda")
        self.ar3 = torch.arange(3, device="cuda").view(1, 3, 1, 1)
        self.yy = self.ar32.view(1, 32, 1)
        self.xx = self.ar32.view(1, 1, 32)
        self.arB = torch.arange(batch, device="cuda")[:, None, None, None]
        self.ar10 = torch.arange(10, device="cuda")[None, :]

        # Mutable schedule parameters
        self.affine_p = 0.20
        self.color_p = 0.50
        self.color_mag = 0.22
        self.cutout_p = 0.65
        self.cutout_half = 6
        self.cutmix_p = 0.30
        self.mixup_p = 0.15

    def set_temperature(self, T):
        self.kd_T = T
        self.cached_probs = F.softmax(self.cached_logits / T, dim=1)

    @torch.no_grad()
    def make_batch(self, idx):
        B = idx.size(0)
        dev = idx.device
        x = self.x_u8[idx].float().mul_(1.0 / 255.0)

        # Horizontal flip
        flip = torch.rand((B, 1, 1, 1), device=dev) < 0.5
        x = torch.where(flip, x.flip(-1), x)

        # ReflectPad(4) + RandomCrop(32)
        xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
        dy = torch.randint(0, 9, (B,), device=dev)
        dx = torch.randint(0, 9, (B,), device=dev)
        row = dy[:, None] + self.ar32[None, :]
        col = dx[:, None] + self.ar32[None, :]
        b_idx = self.arB if B == self.b else torch.arange(B, device=dev)[:, None, None, None]
        x = xp[b_idx, self.ar3, row[:, None, :, None], col[:, None, None, :]]

        # Mild vectorized affine (rotation + shear + slight scale)
        if self.affine_p > 0.0:
            do_aff = (torch.rand(B, device=dev) < self.affine_p).float()
            ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * (10.0 * math.pi / 180.0) * do_aff
            shx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10 * do_aff
            shy = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.10 * do_aff
            sc = 1.0 + ((torch.rand(B, device=dev) * 2.0 - 1.0) * 0.06) * do_aff
            ca, sa = torch.cos(ang) * sc, torch.sin(ang) * sc
            theta = torch.zeros((B, 2, 3), device=dev)
            theta[:, 0, 0] = ca + sa * shy
            theta[:, 0, 1] = -sa + ca * shx
            theta[:, 1, 0] = sa + ca * shy
            theta[:, 1, 1] = ca - sa * shx
            grid = F.affine_grid(theta, (B, 3, 32, 32), align_corners=False)
            x_aff = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            x = torch.where(do_aff.view(B, 1, 1, 1) > 0.5, x_aff, x)

        # Color jitter (brightness, contrast, saturation)
        if self.color_p > 0.0 and self.color_mag > 0.0:
            m = self.color_mag
            do_b = (torch.rand((B, 1, 1, 1), device=dev) < self.color_p).float()
            x = x * (1.0 + do_b * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * m))
            do_c = (torch.rand((B, 1, 1, 1), device=dev) < self.color_p).float()
            mu = x.mean(dim=(2, 3), keepdim=True)
            x = mu + (x - mu) * (1.0 + do_c * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * m))
            do_s = (torch.rand((B, 1, 1, 1), device=dev) < self.color_p).float()
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = gray + (x - gray) * (1.0 + do_s * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * m))
            x = x.clamp_(0.0, 1.0)

        # Normalize to student domain
        x = (x - self.mean) / self.std

        y_oh = (self.y[idx, None] == self.ar10).float()
        p_c = self.cached_probs[idx]

        # Sample-wise CutMix (rolls by 1)
        if self.cutmix_p > 0.0:
            do_cm = torch.rand((B, 1, 1), device=dev) < self.cutmix_p
            cy = torch.randint(0, 32, (B, 1, 1), device=dev)
            cx = torch.randint(0, 32, (B, 1, 1), device=dev)
            rad = torch.randint(6, 16, (B, 1, 1), device=dev)
            cm_mask = ((self.yy - cy).abs() < rad) & ((self.xx - cx).abs() < rad) & do_cm
            x = torch.where(cm_mask.unsqueeze(1), x.roll(1, 0), x)
            frac = cm_mask.float().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
            y_oh = torch.lerp(y_oh, y_oh.roll(1, 0), frac)
            p_c = torch.lerp(p_c, p_c.roll(1, 0), frac)
        else:
            cm_mask = None

        # Cutout (on non-cutmix pixels or all pixels)
        if self.cutout_p > 0.0 and self.cutout_half > 0:
            h = self.cutout_half
            cy = torch.randint(0, 32, (B, 1, 1), device=dev)
            cx = torch.randint(0, 32, (B, 1, 1), device=dev)
            co_mask = (self.yy >= cy - h) & (self.yy < cy + h) & (self.xx >= cx - h) & (self.xx < cx + h)
            apply_co = torch.rand((B, 1, 1), device=dev) < self.cutout_p
            co_mask = co_mask & apply_co
            if cm_mask is not None:
                co_mask = co_mask & (~cm_mask)
            x = x.masked_fill(co_mask.unsqueeze(1), 0.0)

        # Sample-wise MixUp (rolls by 2)
        if self.mixup_p > 0.0:
            do_mu = (torch.rand((B, 1), device=dev) < self.mixup_p).float()
            lam = (0.15 + 0.35 * torch.rand((B, 1), device=dev)) * do_mu
            x = torch.lerp(x, x.roll(2, 0), lam[:, :, None, None])
            y_oh = torch.lerp(y_oh, y_oh.roll(2, 0), lam)
            p_c = torch.lerp(p_c, p_c.roll(2, 0), lam)

        return x.half(), y_oh, p_c


# ============================================================================
# Student Model with Sensitivity-Weighted Per-Layer Entropy & Min-Max Side Quant
# ============================================================================
class Student(nn.Module):
    def __init__(self, aux_k=AUX_K_DEFAULT):
        super().__init__()
        self.aux_k = aux_k
        templates = [[], [], []]
        self.spec = [[], [], []]
        previous = None
        for shape in LAYOUT:
            g = bank(shape)
            if g < 2:
                bound = math.prod(shape[1:]) ** -0.5
                weight = torch.empty(shape).uniform_(-bound, bound)
                previous = "bias"
            else:
                if previous == "bias":
                    weight = torch.empty(shape).uniform_(-bound, bound)
                    previous = "gain"
                elif previous == "gain":
                    weight = torch.ones(shape)
                    previous = "offset"
                else:
                    weight = torch.zeros(shape)
                    previous = None
            templates[g].append(weight.flatten())
            self.spec[g].append(shape)
        self.values = nn.ParameterList(nn.Parameter(torch.cat(u)) for u in templates)
        self.logs = nn.ParameterList(
            nn.Parameter(torch.zeros(sum(s[0] for s in self.spec[g]))) for g in (0, 1)
        )
        assert len(self.spec[0]) == len(PW_SENS_ALPHA) == 12
        assert len(self.spec[1]) == len(DW_SENS_ALPHA) == 21
        assert [p.numel() for p in self.values] == [78336, 16208, 2986]

        for g in range(3):
            idx = torch.cat([torch.full((s[0],), i, dtype=torch.long) for i, s in enumerate(self.spec[g])])
            self.register_buffer("seg" + str(g), idx, persistent=False)
            if g < 2:
                counts = torch.cat([torch.full((s[0],), math.prod(s[1:]), dtype=torch.long) for s in self.spec[g]])
                rows = torch.arange(len(counts)).repeat_interleave(counts)
                self.register_buffer("rows" + str(g), rows, persistent=False)
                self.register_buffer("locked" + str(g), torch.zeros_like(self.values[g]))
                l_idx = torch.cat([torch.full((math.prod(s),), i, dtype=torch.long) for i, s in enumerate(self.spec[g])])
                self.register_buffer("lay" + str(g), l_idx, persistent=False)
                l_cnt = torch.tensor([float(math.prod(s)) for s in self.spec[g]])
                self.register_buffer("lcnt" + str(g), l_cnt, persistent=False)
                alphas = PW_SENS_ALPHA if g == 0 else DW_SENS_ALPHA
                l_wt = torch.tensor([a * (math.prod(s) / 78336.0) for a, s in zip(alphas, self.spec[g])])
                self.register_buffer("lwt" + str(g), l_wt, persistent=False)

        self.register_buffer("mix", torch.tensor(0.0))
        self.register_buffer("auxmix", torch.tensor(0.0))
        self.register_buffer("rd", torch.tensor(0.0))
        self.register_buffer("lam", torch.tensor(0.0))
        self.register_buffer("fixed", torch.tensor(0.0))
        self.fp32_only = False
        self.is_frozen = False
        self.counts = [tuple(map(math.prod, z)) for z in self.spec]
        self.pw_alpha = PW_SENS_ALPHA
        self.dw_alpha = DW_SENS_ALPHA
        self.recenter_mse()

    @torch.no_grad()
    def recenter_mse(self):
        """Exact per-row MSE-optimal LSQ scale initialization."""
        grid_cfg = [
            (0, PW_QMAX, torch.linspace(0.38, 1.05, 45, device=self.values[0].device)),
            (1, DW_QMAX, torch.linspace(0.18, 0.55, 45, device=self.values[1].device)),
        ]
        for g, qmax, mults in grid_cfg:
            chunks = self.values[g].split(self.counts[g])
            best_scales = []
            for u, shape in zip(chunks, self.spec[g]):
                w = u.view(shape[0], -1)  # (R, C)
                rms = w.square().mean(1).sqrt().clamp_min(1e-6)  # (R,)
                cand_s = rms[:, None] * mults[None, :]  # (R, M)
                v = w[:, None, :] / cand_s[:, :, None]  # (R, M, C)
                q = v.round().clamp(-qmax, qmax)
                err = (q * cand_s[:, :, None] - w[:, None, :]).square().mean(2)  # (R, M)
                best_idx = err.argmin(1)
                bs = cand_s[torch.arange(shape[0], device=w.device), best_idx]
                best_scales.append(bs.clamp(1e-5, 5.0))
            self.logs[g].copy_(torch.cat(best_scales).log())

    def _pw_thresholds(self):
        rd = self.rd
        return (
            0.5 + 0.55 * rd,
            1.5 + 0.95 * rd,
            2.5 + 1.25 * rd,
            3.5 + 1.45 * rd,
            4.5 + 1.60 * rd,
        )

    def codes(self, v, g):
        if g == 1:
            mag = v.abs()
            rd = 0.5 * self.rd
            # 15 levels: {-7..7} with mild deadzone when rd > 0
            q = v.sign() * (
                (mag > 0.5 + 0.50 * rd).float()
                + (mag > 1.5 + 0.70 * rd).float()
                + (mag > 2.5 + 0.85 * rd).float()
                + (mag > 3.5 + 0.95 * rd).float()
                + (mag > 4.5 + 1.00 * rd).float()
                + (mag > 5.5 + 1.05 * rd).float()
                + (mag > 6.5 + 1.10 * rd).float()
            )
        else:
            mag = v.abs()
            t1, t2, t3, t4, t5 = self._pw_thresholds()
            q = v.sign() * (
                (mag > t1).float()
                + (mag > t2).float()
                + (mag > t3).float()
                + (mag > t4).float()
                + (mag > t5).float()
            )
        return torch.lerp(q, getattr(self, "locked" + str(g)), self.fixed)

    @torch.no_grad()
    def freeze_codes(self):
        for g in (0, 1):
            scale = self.logs[g].clamp(-10.0, 3.0).exp()[getattr(self, "rows" + str(g))]
            getattr(self, "locked" + str(g)).copy_(self.codes(self.values[g] / scale, g))
        self.fixed.fill_(1.0)
        self.is_frozen = True

    @torch.no_grad()
    def active_scales(self, scale, q, g):
        rows = getattr(self, "rows" + str(g))
        seg = getattr(self, "seg" + str(g))
        n = len(self.spec[g])
        used = torch.zeros_like(scale).scatter_add_(0, rows, q.abs()) > 0
        count = scale.new_zeros(n).scatter_add_(0, seg, used.float())
        total = scale.new_zeros(n).scatter_add_(0, seg, scale * used)
        return torch.where(used, scale, (total / count.clamp_min(1.0))[seg])

    def side_quant(self, x, idx, n, clean=None, aux_k=None):
        """Min-Max asymmetric uniform quantization (uses 100% of all aux_k levels, exact fp16 metadata)."""
        K = self.aux_k if aux_k is None else aux_k
        z = x.detach() if clean is None else clean
        lo = z.new_zeros(n).scatter_reduce_(0, idx, z, "amin", include_self=False).half().float()
        hi = z.new_zeros(n).scatter_reduce_(0, idx, z, "amax", include_self=False).half().float()
        step = ((hi - lo) / float(K - 1)).clamp_min_(1e-6).half().float()
        # Guard against fp16 underflow
        step = step.clamp_min_(1e-5)
        lo_i = lo[idx]
        d_i = step[idx]
        value = ((z - lo_i) / d_i).round().clamp(0, K - 1) * d_i + lo_i
        return x + self.auxmix * (value - x.detach())

    def _smooth_bank_entropy(self, mag, thresholds, g):
        """Fully vectorized per-layer sensitivity-weighted smooth entropy (2 GPU ops total, zero Python loop)."""
        t_vec = torch.stack(thresholds).to(mag.device, mag.dtype).unsqueeze(0)  # (1, Q)
        sig = torch.sigmoid((mag.unsqueeze(1) - t_vec) * 8.0)  # (N, Q)
        lay = getattr(self, "lay" + str(g))
        lcnt = getattr(self, "lcnt" + str(g)).unsqueeze(1)  # (L, 1)
        lwt = getattr(self, "lwt" + str(g))                 # (L,)
        L, Q = lcnt.size(0), t_vec.size(1)
        ss = sig.new_zeros((L, Q)).index_add_(0, lay, sig) / lcnt  # (L, Q)
        p0 = 1.0 - ss[:, :1]
        pmid = ss[:, :-1] - ss[:, 1:]
        plast = ss[:, -1:]
        p = torch.cat((p0, pmid, plast), dim=1).clamp_min(1e-8)  # (L, Q+1)
        hl = ss[:, 0] - (p * p.log2()).sum(dim=1)                # (L,)
        return (hl * lwt).sum()

    def assembled(self, need_rate=False):
        arrays = []
        rate = self.values[0].new_zeros(())
        if self.fp32_only and not need_rate:
            return self.to_list([self.values[0], self.values[1], self.values[2]]), rate

        pw_thresh = self._pw_thresholds()
        rd_dw = 0.5 * self.rd
        dw_thresh = (
            0.5 + 0.50 * rd_dw,
            1.5 + 0.70 * rd_dw,
            2.5 + 0.85 * rd_dw,
            3.5 + 0.95 * rd_dw,
            4.5 + 1.00 * rd_dw,
            5.5 + 1.05 * rd_dw,
            6.5 + 1.10 * rd_dw,
        )

        for g, lim in enumerate((PW_QMAX, DW_QMAX)):
            u = self.values[g]
            scales = self.logs[g].clamp(-10.0, 3.0).exp()
            idx = getattr(self, "rows" + str(g))
            row_scale = scales[idx]
            v = u / row_scale
            q = self.codes(v.detach(), g)

            if need_rate and not self.is_frozen:
                thresh = pw_thresh if g == 0 else dw_thresh
                rate = rate + self._smooth_bank_entropy(v.abs(), thresh, g)

            clamped = v.clamp(-lim, lim)
            straight = q + (1.0 - self.fixed) * (clamped - clamped.detach())
            clean = self.active_scales(scales, q, g)
            sq = self.side_quant(scales, getattr(self, "seg" + str(g)), len(self.spec[g]), clean)
            out = torch.lerp(u, straight * sq[idx], self.mix)
            arrays.append(out)

        arrays.append(self.side_quant(self.values[2], self.seg2, len(self.spec[2])))
        return self.to_list(arrays), rate

    def to_list(self, values):
        streams = [iter(x.split(s)) for x, s in zip(values, self.counts)]
        return [next(streams[bank(shape)]).view(shape) for shape in LAYOUT]

    def forward(self, x, with_rate=False, net_fn=None):
        with torch.autocast("cuda", enabled=False):
            w, rate = self.assembled(need_rate=with_rate)
            fn = network if net_fn is None else net_fn
            y = fn(x, [p.to(x.dtype) for p in w])
        return (y, rate) if with_rate else y

    @torch.no_grad()
    def measure_layer_entropies(self):
        """Returns exact discrete entropies (Stage1 PW, Stage2 PW, All PW, All DW, est_unclustered_bytes)."""
        res = {}
        total_bits = 0.0
        for g, center in enumerate((PW_QMAX, DW_QMAX)):
            s = self.logs[g].clamp(-10.0, 3.0).exp()
            q = self.codes(self.values[g] / s[getattr(self, "rows" + str(g))], g)
            syms = (q + center).long().cpu().numpy()
            chunks = np.split(syms, np.cumsum(self.counts[g])[:-1])
            ent_layers = [entropy(c) for c in chunks]
            if g == 0:
                s1 = np.concatenate(chunks[:6])
                s2 = np.concatenate(chunks[6:])
                res["pw_s1_H"] = entropy(s1)
                res["pw_s2_H"] = entropy(s2)
                res["pw_all_H"] = entropy(syms)
                res["pw_layer_H"] = [round(e, 3) for e in ent_layers]
                total_bits += sum(e * c for e, c in zip(ent_layers, self.counts[0]))
            else:
                res["dw_all_H"] = entropy(syms)
                res["dw_stem_head_H"] = entropy(np.concatenate([chunks[0], chunks[-1]]))
                res["dw_body_H"] = entropy(np.concatenate(chunks[1:-1]))
                total_bits += sum(e * c for e, c in zip(ent_layers, self.counts[1]))
        # Estimate total clustered archive bytes:
        # per-layer sum bits / 8 + ~3100 AUX + ~404 meta + ~1250 overhead - ~600 extra row-cluster savings
        res["est_bytes"] = int(round(total_bits / 8.0 + 3100 + 404 + 1250 - 600))
        return res

    @torch.no_grad()
    def extract_raw_symbols(self, aux_k=None):
        """Extracts exact lossless integer arrays (pw_syms, dw_syms, aux_syms, metadata_f16) & per-tensor aux splits."""
        K = self.aux_k if aux_k is None else aux_k
        codes = []
        scales = []
        for g, center in enumerate((PW_QMAX, DW_QMAX)):
            s = self.logs[g].clamp(-10.0, 3.0).exp()
            q = self.codes(self.values[g] / s[getattr(self, "rows" + str(g))], g)
            codes.append((q + center).long().cpu().numpy())
            s = self.active_scales(s, q, g)
            ends = np.cumsum([z[0] for z in self.spec[g]])[:-1]
            scales.append(iter(np.split(s.cpu().numpy(), ends)))
        vectors = iter(np.split(self.values[2].cpu().numpy(), np.cumsum(self.counts[2])[:-1]))
        metadata, aux_vecs = [], []
        for shape in LAYOUT:
            g = bank(shape)
            u = next(vectors) if g == 2 else next(scales[g])
            lo = float(np.float16(u.min()))
            hi = float(np.float16(u.max()))
            step = float(np.float16(max((hi - lo) / float(K - 1), 1e-6)))
            if step <= 0.0:
                step = float(np.float16(1e-5))
            metadata.extend([lo, step])
            qv = np.clip(np.rint((u - lo) / step), 0, K - 1).astype(np.int64)
            aux_vecs.append(qv)
        assert sum(len(v) for v in aux_vecs) == 4564
        return codes[0], codes[1], aux_vecs, np.array(metadata, dtype="<f2"), K


# ============================================================================
# Optimal rANS Encoder/Decoder + Multi-Strategy Context Clustering
# ============================================================================
def entropy(x):
    if len(x) == 0:
        return 0.0
    p = np.bincount(x) / len(x)
    p = p[p > 0]
    return -float((p * np.log2(p)).sum())


def optimal_freqs(hist, M=4096):
    """KL-optimal integer frequency table summing to M, allowing freq[j]=0 when hist[j]=0."""
    hist = np.asarray(hist, dtype=np.float64)
    k = len(hist)
    nz = np.where(hist > 0)[0]
    assert len(nz) > 0, "Empty symbol stream!"
    if len(nz) == 1:
        freq = np.zeros(k, dtype=np.int64)
        freq[nz[0]] = M
        return freq
    total = hist[nz].sum()
    # Initial proportional floor >= 1 for nonzero symbols
    f_nz = np.maximum(1, np.floor(hist[nz] * (M / total)).astype(np.int64))
    rem = M - int(f_nz.sum())
    while rem < 0:
        # Remove from symbol with smallest cost increase: h * log((f)/(f-1))
        cands = np.where(f_nz > 1)[0]
        pen = hist[nz[cands]] * np.log(f_nz[cands] / (f_nz[cands] - 1.0))
        f_nz[cands[int(np.argmin(pen))]] -= 1
        rem += 1
    while rem > 0:
        # Add to symbol with largest cost reduction: h * log((f+1)/f)
        gain = hist[nz] * np.log((f_nz + 1.0) / f_nz)
        f_nz[int(np.argmax(gain))] += 1
        rem -= 1
    freq = np.zeros(k, dtype=np.int64)
    freq[nz] = f_nz
    assert int(freq.sum()) == M and np.all(freq[nz] >= 1)
    return freq


def encode_stream_parts(symbols, k):
    """Returns (freq_u16_1d_array, rans_payload_bytes)."""
    symbols = np.asarray(symbols, dtype=np.int64)
    hist = np.bincount(symbols, minlength=k)
    freq = optimal_freqs(hist, 4096)
    start = (freq.cumsum() - freq).tolist()
    widths = freq.tolist()
    x = 1 << 23
    out = bytearray()
    for a in reversed(symbols.tolist()):
        w = widths[a]
        while x >= (w << 19):
            out.append(x & 255)
            x >>= 8
        x = (x // w << 12) + x % w + start[a]
    return freq.astype("<u2"), x.to_bytes(4, "big") + bytes(out[::-1])


def encode_stream(symbols, k):
    freq_u2, pay = encode_stream_parts(symbols, k)
    return freq_u2.tobytes() + pay


def pack_streams_contiguous(stream_parts_list, metadata_f16):
    """Contiguous byte-plane-split header ([freq_hi][freq_lo][meta_hi][meta_lo]) + concatenated rANS payloads."""
    all_f = np.concatenate([f for f, _ in stream_parts_list]).astype("<u2")
    m_u2 = np.asarray(metadata_f16, dtype="<f2").view("<u2")
    hdr = (
        (all_f >> 8).astype(np.uint8).tobytes()
        + (all_f & 255).astype(np.uint8).tobytes()
        + (m_u2 >> 8).astype(np.uint8).tobytes()
        + (m_u2 & 255).astype(np.uint8).tobytes()
    )
    return hdr + b"".join(p for _, p in stream_parts_list), len(all_f)


def decode_raw_stream(f, n, k, offset=0):
    p = list(map(int, np.frombuffer(f.read(2 * k), "<u2")))
    c = list(accumulate([0] + p))
    x = int.from_bytes(f.read(4), "big")
    a = []
    for _ in range(n):
        r = x & 4095
        j = bisect_right(c, r) - 1
        a.append(j - offset)
        x = (x >> 12) * p[j] + r - c[j]
        while x < 8388608:
            x = (x << 8) | f.read(1)[0]
    return torch.tensor(a, dtype=torch.float32)


def _cluster_vectors(vecs, k, group_range, seed=0):
    """Clusters list of 1D symbol arrays minimizing exact rANS bytes; returns (size, ctx_parts_list, pay_parts_list, desc, Gu)."""
    rng = np.random.RandomState(seed)
    hist = np.stack([np.bincount(v, minlength=k) for v in vecs]).astype(np.float64)
    n_vecs = len(vecs)
    lengths = hist.sum(1).clip(1.0)
    center = k // 2
    energy = (hist @ ((np.arange(k) - center) ** 2)) / lengths
    p_v = hist / lengths[:, None]
    ent_v = -(p_v * np.log2(np.clip(p_v, 1e-12, 1.0))).sum(1)

    all_cat = np.concatenate(vecs)
    f1, p1 = encode_stream_parts(all_cat, k)
    d1 = [(len(all_cat), k)]
    best = (len(f1) * 1.1 + len(p1) + len(repr(d1)), [], [(f1, p1)], d1, 1)

    for G in group_range:
        if G > n_vecs:
            continue
        inits = [
            np.searchsorted(np.quantile(energy, np.arange(1, G) / G), energy),
            np.searchsorted(np.quantile(ent_v, np.arange(1, G) / G), ent_v),
        ]
        for _ in range(2):
            noisy = ent_v + rng.normal(0, 0.15 * max(ent_v.std(), 1e-3), size=n_vecs)
            inits.append(np.searchsorted(np.quantile(noisy, np.arange(1, G) / G), noisy))

        for init_lbl in inits:
            for pen in (0.0, 0.5, 1.0):
                labels = init_lbl.copy()
                for _ in range(30):
                    freqs = np.stack([hist[labels == i].sum(0) + 0.5 for i in range(G)])
                    cnts = np.bincount(labels, minlength=G)
                    logp = -np.log2(freqs / freqs.sum(1, keepdims=True))
                    costs = hist @ logp.T
                    new = (costs - pen * np.log2(cnts + 1.0)).argmin(1)
                    if np.array_equal(new, labels):
                        break
                    labels = new
                uniq, inv = np.unique(labels, return_inverse=True)
                labels = inv.reshape(-1)
                Gu = len(uniq)
                if Gu == 1:
                    continue
                cf, cp = encode_stream_parts(labels, Gu)
                msgs = [np.concatenate([vecs[idx] for idx in range(n_vecs) if labels[idx] == i]) for i in range(Gu)]
                parts = [encode_stream_parts(m, k) for m in msgs]
                desc = [(len(m), k) for m in msgs]
                # Contiguous hi/lo freq header compresses ~45% under gzip (~1.1 B per freq entry)
                f_entries = len(cf) + sum(len(f) for f, _ in parts)
                pay_bytes = len(cp) + sum(len(p) for _, p in parts)
                size = f_entries * 1.1 + pay_bytes + len(repr(desc)) * 0.6
                if size < best[0]:
                    best = (size, [(cf, cp)], parts, desc, Gu)
    return best


def _cluster_2d_pw(pw_syms, k, pw_shapes, seed=0):
    """2D (row_cls, col_cls) context coding for PW matrices."""
    chunks = np.split(pw_syms, np.cumsum([math.prod(s) for s in pw_shapes])[:-1])
    mats = [z.reshape(s[0], s[1]) for z, s in zip(chunks, pw_shapes)]
    row_slices, col_slices = [], []
    r_off = c_off = 0
    for M in mats:
        R, C = M.shape
        row_slices.append((r_off, r_off + R))
        col_slices.append((c_off, c_off + C))
        r_off += R
        c_off += C
    row_vecs = [M[r] for M in mats for r in range(M.shape[0])]
    col_vecs = [M[:, c] for M in mats for c in range(M.shape[1])]
    r_hist = np.stack([np.bincount(v, minlength=k) for v in row_vecs]).astype(np.float64)
    c_hist = np.stack([np.bincount(v, minlength=k) for v in col_vecs]).astype(np.float64)
    r_ent = -((r_hist / r_hist.sum(1, keepdims=True)) * np.log2(np.clip(r_hist / r_hist.sum(1, keepdims=True), 1e-12, 1.0))).sum(1)
    c_ent = -((c_hist / c_hist.sum(1, keepdims=True)) * np.log2(np.clip(c_hist / c_hist.sum(1, keepdims=True), 1e-12, 1.0))).sum(1)

    best = None
    for Gr in (2, 3, 4, 5):
        for Gc in (2, 3):
            rl = np.searchsorted(np.quantile(r_ent, np.arange(1, Gr) / Gr), r_ent)
            cl = np.searchsorted(np.quantile(c_ent, np.arange(1, Gc) / Gc), c_ent)
            G = Gr * Gc
            for _ in range(18):
                tbl = np.full((G, k), 0.5, dtype=np.float64)
                for M, (rs, re), (cs, ce) in zip(mats, row_slices, col_slices):
                    gi = rl[rs:re, None] * Gc + cl[None, cs:ce]
                    np.add.at(tbl, (gi.ravel(), M.ravel()), 1.0)
                logp = -np.log2(tbl / tbl.sum(1, keepdims=True))

                new_rl = rl.copy()
                for M, (rs, re), (cs, ce) in zip(mats, row_slices, col_slices):
                    R, C = M.shape
                    c_sub = cl[cs:ce]
                    best_c = np.full(R, 1e18)
                    best_g = np.zeros(R, dtype=np.int64)
                    for gr in range(Gr):
                        cost = logp[gr * Gc + c_sub[None, :], M].sum(1)
                        upd = cost < best_c
                        best_c[upd] = cost[upd]
                        best_g[upd] = gr
                    new_rl[rs:re] = best_g

                new_cl = cl.copy()
                for M, (rs, re), (cs, ce) in zip(mats, row_slices, col_slices):
                    R, C = M.shape
                    r_sub = new_rl[rs:re]
                    best_c = np.full(C, 1e18)
                    best_g = np.zeros(C, dtype=np.int64)
                    for gc in range(Gc):
                        cost = logp[r_sub[:, None] * Gc + gc, M].sum(0)
                        upd = cost < best_c
                        best_c[upd] = cost[upd]
                        best_g[upd] = gc
                    new_cl[cs:ce] = best_g

                if np.array_equal(new_rl, rl) and np.array_equal(new_cl, cl):
                    break
                rl, cl = new_rl, new_cl

            u_r, rl = np.unique(rl, return_inverse=True)
            u_c, cl = np.unique(cl, return_inverse=True)
            Gu_r, Gu_c = len(u_r), len(u_c)
            if Gu_r < 2 or Gu_c < 2:
                continue
            buckets = [[] for _ in range(Gu_r * Gu_c)]
            for M, (rs, re), (cs, ce) in zip(mats, row_slices, col_slices):
                gi = rl[rs:re, None] * Gu_c + cl[None, cs:ce]
                for g_id in range(Gu_r * Gu_c):
                    sel = M[gi == g_id]
                    if len(sel):
                        buckets[g_id].append(sel)
            if any(len(b) == 0 for b in buckets):
                continue
            msgs = [np.concatenate(b) for b in buckets]
            r_part = encode_stream_parts(rl, Gu_r)
            c_part = encode_stream_parts(cl, Gu_c)
            parts = [encode_stream_parts(m, k) for m in msgs]
            desc = [(len(m), k) for m in msgs]
            f_entries = len(r_part[0]) + len(c_part[0]) + sum(len(f) for f, _ in parts)
            pay_bytes = len(r_part[1]) + len(c_part[1]) + sum(len(p) for _, p in parts)
            size = f_entries * 1.1 + pay_bytes + len(repr(desc)) * 0.6 + 80
            if best is None or size < best[0]:
                best = (size, r_part, c_part, parts, desc, Gu_r, Gu_c)
    return best


def encode_best_archive(pw_syms, dw_syms, aux_vecs, metadata_f16, aux_k, tta_name, out_tar_path):
    """Tries Row-Context (1D) and RowxCol-Context (2D) + Clustered AUX with contiguous byte-plane-split header."""
    pw_shapes = [s for s in LAYOUT if bank(s) == 0]
    dw_shapes = [s for s in LAYOUT if bank(s) == 1]

    pw_chunks = np.split(pw_syms, np.cumsum([math.prod(s) for s in pw_shapes])[:-1])
    pw_rows = [r for z, s in zip(pw_chunks, pw_shapes) for r in z.reshape(s[0], -1)]
    dw_chunks = np.split(dw_syms, np.cumsum([math.prod(s) for s in dw_shapes])[:-1])
    dw_rows = [r for z, s in zip(dw_chunks, dw_shapes) for r in z.reshape(s[0], -1)]

    _, dw_ctx, dw_parts, dw_desc, dw_G = _cluster_vectors(dw_rows, DW_K, range(2, 11), seed=11)
    _, aux_ctx, aux_parts, aux_desc, aux_G = _cluster_vectors(aux_vecs, aux_k, range(2, 6), seed=22)
    _, pw1_ctx, pw1_parts, pw1_desc, pw1_G = _cluster_vectors(pw_rows, PW_K, range(2, 15), seed=33)
    pw2_res = _cluster_2d_pw(pw_syms, PW_K, pw_shapes, seed=44)

    candidates = []

    for use_aux_cluster in ([False, True] if aux_G > 1 else [False]):
        if use_aux_cluster:
            a_ctx, a_parts, a_desc, a_G = aux_ctx, aux_parts, aux_desc, aux_G
        else:
            all_a = np.concatenate(aux_vecs)
            a_ctx, a_parts, a_desc, a_G = [], [encode_stream_parts(all_a, aux_k)], [(len(all_a), aux_k)], 1

        ctxs = []
        base_idx = 0
        ctxs.append((len(pw_rows), pw1_G, base_idx) if pw1_G > 1 else (0, 1, base_idx))
        base_idx += len(pw1_desc)
        ctxs.append((len(dw_rows), dw_G, base_idx) if dw_G > 1 else (0, 1, base_idx))
        base_idx += len(dw_desc)
        ctxs.append((len(aux_vecs), a_G, base_idx) if a_G > 1 else (0, 1, base_idx))

        stream_parts = pw1_ctx + dw_ctx + a_ctx + pw1_parts + dw_parts + a_parts
        blob, n_freq = pack_streams_contiguous(stream_parts, metadata_f16)
        code = build_solver_code_1d(n_freq, ctxs, pw1_desc, dw_desc, a_desc, aux_k, tta_name)
        tag = f"1d_pw{pw1_G}_dw{dw_G}_aux{a_G}"
        candidates.append((tag, blob, code))

    if pw2_res is not None:
        _, pw2_r, pw2_c, pw2_parts, pw2_desc, Gr, Gc = pw2_res
        for use_aux_cluster in ([False, True] if aux_G > 1 else [False]):
            if use_aux_cluster:
                a_ctx, a_parts, a_desc, a_G = aux_ctx, aux_parts, aux_desc, aux_G
            else:
                all_a = np.concatenate(aux_vecs)
                a_ctx, a_parts, a_desc, a_G = [], [encode_stream_parts(all_a, aux_k)], [(len(all_a), aux_k)], 1
            n_cols_total = sum(s[1] for s in pw_shapes)
            stream_parts = [pw2_r, pw2_c] + dw_ctx + a_ctx + pw2_parts + dw_parts + a_parts
            blob, n_freq = pack_streams_contiguous(stream_parts, metadata_f16)
            code = build_solver_code_2d(
                n_freq, len(pw_rows), Gr, n_cols_total, Gc,
                len(dw_rows), dw_G, len(aux_vecs), a_G,
                pw2_desc, dw_desc, a_desc, aux_k, tta_name
            )
            tag = f"2d_pw{Gr}x{Gc}_dw{dw_G}_aux{a_G}"
            candidates.append((tag, blob, code))

    best_sz = None
    best_info = None
    tmp_tar = Path(f"{out_tar_path}.cand.tar.gz")
    for tag, blob, code in candidates:
        sz = pack_canonical_tar(tmp_tar, blob, code)
        if best_sz is None or sz < best_sz:
            best_sz = sz
            best_info = (tag, sz, len(blob), len(code), blob, code)
    if tmp_tar.exists():
        tmp_tar.unlink()

    tag, sz, blob_len, code_len, blob, code = best_info
    final_sz = pack_canonical_tar(out_tar_path, blob, code)
    assert final_sz == sz
    return dict(strategy=tag, archive_bytes=final_sz, blob_bytes=blob_len, code_bytes=code_len, aux_k=aux_k)


# ============================================================================
# Compact, Clean, Verified Solver Code Generation
# ============================================================================
TTA_CONFIGS = {
    "diag1_10": ([(2, 2), (1, 1), (1, 3), (3, 1), (3, 3)], [2, 1, 1, 1, 1]),
    "axis1_10": ([(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)], [2, 1, 1, 1, 1]),
    "axis2_10": ([(2, 2), (0, 2), (4, 2), (2, 0), (2, 4)], [2, 1, 1, 1, 1]),
    "grid18": (
        [(2, 2), (1, 2), (3, 2), (2, 1), (2, 3), (1, 1), (1, 3), (3, 1), (3, 3)],
        [4, 2, 2, 2, 2, 1, 1, 1, 1],
    ),
    "grid18_w6": (
        [(2, 2), (1, 2), (3, 2), (2, 1), (2, 3), (1, 1), (1, 3), (3, 1), (3, 3)],
        [6, 2, 2, 2, 2, 1, 1, 1, 1],
    ),
    "combo26": (
        [(2, 2), (1, 2), (3, 2), (2, 1), (2, 3), (1, 1), (1, 3), (3, 1), (3, 3), (0, 2), (4, 2), (2, 0), (2, 4)],
        [6, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1],
    ),
}


SOLVER_COMMON = '''import math,numpy as np,torch
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from torch.nn import functional as F
def _u2(f,m):
 h=np.frombuffer(f.read(m),np.uint8).astype(np.uint16)
 return (h<<8)|np.frombuffer(f.read(m),np.uint8)
def _d(f,n,p,o=0):
 c=list(accumulate([0]+p));x=int.from_bytes(f.read(4),'big');a=[]
 for _ in range(n):
  r=x&4095;j=bisect_right(c,r)-1;a.append(j-o)
  x=(x>>12)*p[j]+r-c[j]
  while x<8388608:x=(x<<8)|f.read(1)[0]
 return torch.tensor(a,dtype=torch.float32)
def _sh():
 L=[]
 def c(a,b,k):L.extend([(b,a,k,k),(b,)])
 def n(b):L.extend([(b,),(b,)])
 c(3,48,3);n(48)
 for d in(48,80):
  if d==80:c(3,80,4);n(80)
  for _ in range(3):
   for k in(3,7,7):c(1,d//4,k)
   n(d);c(d,2*d,1);c(d,d,1);L.append((d,))
 return L+[(10,80),(10,)]
def _net(x,w):
 v=iter(w)
 def c(x,p=0,g=1,d=1,s=1):return F.conv2d(x,next(v),next(v),s,p,d,g)
 def n(x):return F.layer_norm(x.movedim(1,3),(x.size(1),),next(v),next(v)).movedim(3,1)
 x=n(c(x,1))
 for k in(12,20):
  if k==20:x=n(c(x,1,16,1,2))
  for _ in range(3):
   a,b,e,h=x.chunk(4,1)
   z=torch.cat((a,c(b,1,k),c(e,3,k),c(F.avg_pool2d(h,3,1,1),9,k,3)),1)
   a,b=c(n(z)).chunk(2,1)
   x=torch.addcmul(c(a*a.clamp_max(4).exp().tanh()*b),x,next(v)[None,:,None,None])
 return F.linear(x.mean((2,3)),next(v),next(v))
'''


SOLVER_PREDICT = ''' @torch.inference_mode()
 def predict_batch(self,x):
  x=torch.as_tensor(x,device=self.d).float()
  if x.ndim==3:x=x[None]
  if not len(x):return np.empty(0,np.int64)
  x=((x-x.new_tensor([125,123,114]))/x.new_tensor([63,62,67])).to(self.t).movedim(3,1)
  vw=torch.tensor(VWEIGHTS,device=self.d).float()[:self.views,None,None]
  out=[]
  for a in x.split(128):
   b=F.pad(a,(2,)*4,'reflect');v=[]
   for i,j in OFFSETS:z=b[:,:,i:i+32,j:j+32];v.extend((z,z.flip(3)))
   y=_net(torch.cat(v[:self.views]),self.w).float().view(self.views,len(a),10)
   out.append((y*vw).sum(0).argmax(1))
  return torch.cat(out).cpu().numpy().astype(np.int64)
'''


def _format_tta_part(tta_name):
    offsets, pair_w = TTA_CONFIGS[tta_name]
    vweights = [w for pw in pair_w for w in (pw, pw)]
    return (
        SOLVER_PREDICT
        .replace("OFFSETS", repr(offsets).replace(" ", ""))
        .replace("VWEIGHTS", repr(vweights).replace(" ", ""))
    ), len(vweights)


def build_solver_code_1d(n_freq, ctxs, pw_desc, dw_desc, aux_desc, aux_k, tta_name):
    pred_code, n_views = _format_tta_part(tta_name)
    pw_ns = [n for n, _ in pw_desc]
    dw_ns = [n for n, _ in dw_desc]
    aux_ns = [n for n, _ in aux_desc]
    n_meta = 2 * len(LAYOUT)
    init_code = f'''class Solver:
 def __init__(self):
  f=Path(__file__).with_name('solver').open('rb')
  H=_u2(f,{n_freq}).tolist();M=_u2(f,{n_meta}).view('<f2');fi=mi=0
  def rd(n,k,o=0):
   nonlocal fi;p=H[fi:fi+k];fi+=k;return _d(f,n,p,o)
  C={repr(ctxs).replace(" ", "")}
  j=[iter((rd(n,k).int()+i).tolist()) if n else None for n,k,i in C]
  b=[i for _,_,i in C]
  q=[rd(n,{PW_K},{PW_QMAX}) for n in {repr(pw_ns).replace(" ", "")}]+[rd(n,{DW_K},{DW_QMAX}) for n in {repr(dw_ns).replace(" ", "")}]+[rd(n,{aux_k},0) for n in {repr(aux_ns).replace(" ", "")}]
  def tk(i,n):a,q[i]=q[i][:n],q[i][n:];return a
  self.d='cuda' if torch.cuda.is_available() else 'cpu'
  self.t=torch.half if self.d=='cuda' else torch.float
  self.w=[]
  for s in _sh():
   lo,st=float(M[mi]),float(M[mi+1]);mi+=2
   z=tk(next(j[2]) if j[2] else b[2],s[0])*st+lo
   if len(s)>1:
    bi=int(s[-1]!=1);g=j[bi]
    if g:z=(torch.stack([tk(next(g),math.prod(s[1:])) for _ in z])*z[:,None]).view(s)
    else:z=(tk(b[bi],math.prod(s)).view(s[0],-1)*z[:,None]).view(s)
   self.w.append(z.to(self.d,self.t))
  f.close()
  self.views={n_views}
'''
    return SOLVER_COMMON + init_code + pred_code


def build_solver_code_2d(n_freq, n_pw_r, Gr, n_pw_c, Gc, n_dw_r, dw_G, n_aux, a_G, pw_desc, dw_desc, aux_desc, aux_k, tta_name):
    pred_code, n_views = _format_tta_part(tta_name)
    pw_ns = [n for n, _ in pw_desc]
    dw_ns = [n for n, _ in dw_desc]
    aux_ns = [n for n, _ in aux_desc]
    dw_base = len(pw_desc)
    aux_base = dw_base + len(dw_desc)
    n_meta = 2 * len(LAYOUT)
    init_code = f'''class Solver:
 def __init__(self):
  f=Path(__file__).with_name('solver').open('rb')
  H=_u2(f,{n_freq}).tolist();M=_u2(f,{n_meta}).view('<f2');fi=mi=0
  def rd(n,k,o=0):
   nonlocal fi;p=H[fi:fi+k];fi+=k;return _d(f,n,p,o)
  rl=rd({n_pw_r},{Gr}).int().tolist();cl=rd({n_pw_c},{Gc}).int().tolist()
  dj=iter((rd({n_dw_r},{dw_G}).int()+{dw_base}).tolist()) if {dw_G}>1 else None
  aj=iter((rd({n_aux},{a_G}).int()+{aux_base}).tolist()) if {a_G}>1 else None
  q=[rd(n,{PW_K},{PW_QMAX}) for n in {repr(pw_ns).replace(" ", "")}]+[rd(n,{DW_K},{DW_QMAX}) for n in {repr(dw_ns).replace(" ", "")}]+[rd(n,{aux_k},0) for n in {repr(aux_ns).replace(" ", "")}]
  def tk(i,n):a,q[i]=q[i][:n],q[i][n:];return a
  self.d='cuda' if torch.cuda.is_available() else 'cpu'
  self.t=torch.half if self.d=='cuda' else torch.float
  self.w=[];ri=ci=0
  for s in _sh():
   lo,st=float(M[mi]),float(M[mi+1]);mi+=2
   z=tk(next(aj) if aj else {aux_base},s[0])*st+lo
   if len(s)>1:
    if s[-1]==1:
     R,C=s[0],s[1];rb=rl[ri:ri+R];cb=cl[ci:ci+C];ri+=R;ci+=C
     g=torch.tensor([[r*{Gc}+c for c in cb] for r in rb]);m=torch.empty(R,C)
     for k in range({Gr*Gc}):
      u=g==k;cnt=int(u.sum())
      if cnt:m[u]=tk(k,cnt)
     z=(m*z[:,None]).view(s)
    else:
     if dj:z=(torch.stack([tk(next(dj),math.prod(s[1:])) for _ in z])*z[:,None]).view(s)
     else:z=(tk({dw_base},math.prod(s)).view(s[0],-1)*z[:,None]).view(s)
   self.w.append(z.to(self.d,self.t))
  f.close()
  self.views={n_views}
'''
    return SOLVER_COMMON + init_code + pred_code


def pack_canonical_tar(filename, data, code, work_subdir="pack_tmp"):
    work = Path(f"{work_subdir}_{os.getpid()}")
    if work.exists():
        shutil.rmtree(work)
    root = work / "solver"
    root.mkdir(parents=True)
    root.chmod(0o755)
    for name, content in [
        ("__init__.py", b"from .solver import Solver\n"),
        ("solver", data),
        ("solver.py", code.encode("utf-8")),
    ]:
        p = root / name
        p.write_bytes(content)
        p.chmod(0o644)
    archive = subprocess.check_output(
        ["tar", "--sort=name", "--mtime=UTC 1970-01-01", "--owner=0", "--group=0", "--numeric-owner", "-cf", "-", "solver"],
        cwd=str(work),
    )
    blob = subprocess.check_output(["gzip", "-9", "-n"], input=archive)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    Path(filename).write_bytes(blob)
    shutil.rmtree(work)
    return len(blob)


def evaluate_archive(path, x_dv_np, y_dv_np):
    folder = Path(f"fresh_eval_{os.getpid()}_{time.time_ns()}")
    folder.mkdir(parents=True)
    try:
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(folder)
        spec = importlib.util.spec_from_file_location("extracted_w3", folder / "solver/solver.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        solver = mod.Solver()
        shipped_views = solver.views
        def score():
            p = solver.predict_batch(x_dv_np)
            assert isinstance(p, np.ndarray) and p.shape == y_dv_np.shape and p.dtype == np.int64
            assert (p >= 0).all() and (p < 10).all()
            return int((p == y_dv_np).sum()) / len(y_dv_np), int((p == y_dv_np).sum())
        a_tta, c_tta = score()
        solver.views = 1
        a1, c1 = score()
        return a_tta, c_tta, a1, c1, shipped_views
    finally:
        shutil.rmtree(folder)


# ============================================================================
# Fast Evaluation & EMA Helpers
# ============================================================================
@torch.inference_mode()
def eval_student_tta(net, x_dv_fp16, y_dv, tta_name="diag1_10"):
    net.eval()
    offsets, pair_w = TTA_CONFIGS[tta_name]
    vweights = [w for pw in pair_w for w in (pw, pw)]
    V = len(vweights)
    vw = torch.tensor(vweights, device=x_dv_fp16.device, dtype=torch.float32).view(V, 1, 1)

    with torch.autocast("cuda", enabled=False):
        w, _ = net.assembled(need_rate=False)
        w_h = [p.half() for p in w]

    c1 = c2 = ctta = 0
    for i in range(0, len(y_dv), 128):
        xb = x_dv_fp16[i:i + 128]
        yb = y_dv[i:i + 128]
        b = F.pad(xb, (2, 2, 2, 2), "reflect")
        vs = []
        for dy, dx in offsets:
            z = b[:, :, dy:dy + 32, dx:dx + 32]
            vs.extend((z, z.flip(3)))
        out = network(torch.cat(vs, dim=0), w_h).float().view(V, len(yb), 10)
        c1 += int((out[0].argmax(1) == yb).sum().item())
        c2 += int(((out[0] + out[1]).argmax(1) == yb).sum().item())
        ctta += int(((out * vw).sum(0).argmax(1) == yb).sum().item())
    n = len(y_dv)
    return round(c1 / n, 6), round(c2 / n, 6), round(ctta / n, 6)


class SmoothEMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.steps = 0
        self.ep = list(self.ema.parameters())
        self.sp = list(model.parameters())
        self.eb = list(self.ema.buffers())
        self.sb = list(model.buffers())

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.ep, self.sp, 1.0 - d)
        for a, b in zip(self.eb, self.sb):
            a.copy_(b)

    @torch.no_grad()
    def sync_from(self, model):
        self.ema.load_state_dict(model.state_dict())


def cosine_lr(step, total_steps, warmup_steps, base_lr, min_lr):
    if step < warmup_steps:
        return base_lr * (0.04 + 0.96 * (step + 1) / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ============================================================================
# STAGE 1: High-Margin FP32 Full Tiniest (320+ epochs)
# ============================================================================
def run_stage1(args):
    t0 = time.time()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    x_tr, y_tr, x_dv_np, y_dv_np = load_data(args.data_dir)
    x_dv = norm_nchw_from_u8_nhwc(x_dv_np, "cuda").half()
    y_dv = torch.from_numpy(y_dv_np).cuda()

    teacher = TeacherBundle(args.teachers_dir, y_tr, x_dv_np, y_dv_np, use_live=not args.no_live, device="cuda")
    w_live = 0.0 if (args.no_live or teacher.live_model is None) else (0.50 if len(teacher.cached_names) > 1 else args.w_live)
    print(f"[Stage1] epochs={args.epochs}, bs={args.batch}, lr={args.lr}, kd_T={args.kd_T}, kd_alpha={args.kd_alpha}, w_live={w_live}", flush=True)

    aug = GPUAugBatches(x_tr, y_tr, teacher.cached_logits, args.batch, kd_T=args.kd_T)
    net = Student().cuda()
    net.mix.fill_(0.0)
    net.auxmix.fill_(0.0)
    net.fixed.fill_(0.0)
    net.fp32_only = True
    net.is_frozen = False
    ema = SmoothEMA(net, decay=args.ema_decay)
    ema.ema.fp32_only = True
    c_net = torch.compile(network)

    groups = [
        {"params": list(net.values[:2]), "weight_decay": args.wd},
        {"params": [net.values[2]], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-8, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=1000)

    start_ep = 1
    best_tta = 0.0
    best_1v = 0.0
    best_ep = 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest = out_dir / "stage1_latest.pt"
    ckpt_best = out_dir / "stage1_best.pt"

    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck0 = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
        net.load_state_dict(ck0["ema"])
        net.mix.fill_(0.0); net.auxmix.fill_(0.0); net.fixed.fill_(0.0)
        net.fp32_only = True; net.is_frozen = False
        ema = SmoothEMA(net, decay=args.ema_decay)
        ema.ema.fp32_only = True
        a1_0, a2_0, a10_0 = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
        best_tta, best_1v, best_ep = a10_0, a1_0, 0
        atomic_torch_save({"ema": ema.ema.state_dict(), "net": net.state_dict(), "epoch": 0, "dev_1v": a1_0, "dev_2v": a2_0, "dev_diag10": a10_0, "teachers": teacher.cached_names, "live_teacher": teacher.live_name}, ckpt_best)
        print(f"[Stage1] Warm-started from {args.init_ckpt}: 1v={a1_0*100:.2f}%, 2v={a2_0*100:.2f}%, 10v={a10_0*100:.2f}%", flush=True)
    elif args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cuda", weights_only=False)
        net.load_state_dict(ck["net"])
        ema.ema.load_state_dict(ck["ema"])
        ema.steps = int(ck.get("ema_steps", 0))
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_tta = float(ck.get("best_tta", 0.0))
        best_1v = float(ck.get("best_1v", 0.0))
        best_ep = int(ck.get("best_ep", 0))
        print(f"[Stage1] Resumed from {args.resume} at ep {start_ep}/{args.epochs} (best_tta={best_tta*100:.2f}%)", flush=True)

    N = len(y_tr)
    steps = aug.steps
    total_steps = args.epochs * steps
    warm_steps = int(args.warmup_epochs * steps)
    T = args.kd_T
    T2 = T * T

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        net.train()
        perm = torch.randperm(N, device="cuda")[:steps * args.batch].view(steps, args.batch)
        frac = ep / args.epochs

        # Augmentation curriculum: keep strong regularization throughout (ep240->300 proved clean-only overfits!)
        if frac <= 0.85:
            aug.affine_p, aug.color_p, aug.color_mag = 0.20, 0.50, 0.22
            aug.cutmix_p, aug.mixup_p = 0.30, 0.15
            aug.cutout_p, aug.cutout_half = 0.65, 6
        else:
            aug.affine_p, aug.color_p, aug.color_mag = 0.10, 0.40, 0.16
            aug.cutmix_p, aug.mixup_p = 0.22, 0.08
            aug.cutout_p, aug.cutout_half = 0.50, 5

        loss_sum = torch.zeros((), device="cuda")
        for s in range(steps):
            gstep = (ep - 1) * steps + s
            lr = cosine_lr(gstep, total_steps, warm_steps, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            xb, y_oh, p_c = aug.make_batch(perm[s])
            p_t = teacher.get_target_probs(xb, p_c, T, w_live)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = net(xb, with_rate=False, net_fn=c_net)
                of = out.float()
                y_ls = y_oh * 0.97 + 0.003  # ls=0.03
                loss_ce = -(y_ls * F.log_softmax(of, dim=1)).sum(dim=1).mean()
                loss_kd = F.kl_div(F.log_softmax(of / T, dim=1), p_t, reduction="batchmean") * T2
                loss = (1.0 - args.kd_alpha) * loss_ce + args.kd_alpha * loss_kd

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            scaler.step(opt)
            scaler.update()
            ema.update()
            loss_sum += loss.detach()

        torch.cuda.synchronize()
        ep_s = time.time() - t_ep
        elapsed = time.time() - t0

        if ep <= 3:
            print(f"[Stage1] ep {ep:3d}/{args.epochs} | {ep_s:.2f}s/ep | est={ep_s*args.epochs/60:.1f}m | loss={loss_sum.item()/steps:.4f}", flush=True)

        if ep in (1, 10, 20, 40, 50, 100) or ep % 10 == 0 or ep >= args.epochs - 5:
            a1, a2, atta = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
            improved = (atta, a1) > (best_tta, best_1v)
            if improved:
                best_tta, best_1v, best_ep = atta, a1, ep
                atomic_torch_save(
                    {
                        "ema": ema.ema.state_dict(),
                        "net": net.state_dict(),
                        "epoch": ep,
                        "dev_1v": a1,
                        "dev_2v": a2,
                        "dev_diag10": atta,
                        "teachers": teacher.cached_names,
                        "live_teacher": teacher.live_name,
                    },
                    ckpt_best,
                )
            print(
                f"[Stage1] ep {ep:3d}/{args.epochs} ({elapsed/60:.1f}m, {ep_s:.2f}s/ep) "
                f"lr={opt.param_groups[0]['lr']:.2e} loss={loss_sum.item()/steps:.4f} | "
                f"ema=(1v:{a1*100:.2f}%, 2v:{a2*100:.2f}%, 10v:{atta*100:.2f}%) | "
                f"BEST=(10v:{best_tta*100:.2f}%, 1v:{best_1v*100:.2f}% @ep{best_ep})",
                flush=True,
            )

        if ep % 40 == 0 or ep == args.epochs:
            atomic_torch_save(
                {
                    "net": net.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "ema_steps": ema.steps,
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": ep,
                    "best_tta": best_tta,
                    "best_1v": best_1v,
                    "best_ep": best_ep,
                },
                ckpt_latest,
            )

    # Final TTA evaluation of best Stage 1 FP32 model
    ck = torch.load(ckpt_best, map_location="cuda", weights_only=False)
    ema.ema.load_state_dict(ck["ema"])
    a1, a2, ag18 = eval_student_tta(ema.ema, x_dv, y_dv, "grid18")
    _, _, ad10 = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
    summary = dict(
        stage="stage1_fp32",
        epochs=args.epochs,
        best_epoch=best_ep,
        dev_1v=a1,
        dev_2v=a2,
        dev_diag10=ad10,
        dev_grid18=ag18,
        seconds=round(time.time() - t0, 1),
        teachers=teacher.cached_names,
        live_teacher=teacher.live_name,
    )
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== STAGE 1 DONE === {json.dumps(summary)}", flush=True)


# ============================================================================
# STAGE 2: Layer-Sensitivity-Weighted Entropy-Constrained QAT (+ Stage 3 Polish)
# ============================================================================
def run_stage2(args):
    t0 = time.time()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    x_tr, y_tr, x_dv_np, y_dv_np = load_data(args.data_dir)
    x_dv = norm_nchw_from_u8_nhwc(x_dv_np, "cuda").half()
    y_dv = torch.from_numpy(y_dv_np).cuda()

    teacher = TeacherBundle(args.teachers_dir, y_tr, x_dv_np, y_dv_np, use_live=not args.no_live, device="cuda")
    w_live = 0.0 if (args.no_live or teacher.live_model is None) else args.w_live

    aug = GPUAugBatches(x_tr, y_tr, teacher.cached_logits, args.batch, kd_T=args.kd_T)
    net = Student(aux_k=args.aux_k).cuda()
    if args.dw_scale != 1.0:
        net.lwt1.mul_(args.dw_scale)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load FP32 Stage 1 checkpoint OR branch from unfrozen Stage 2 checkpoint
    ck_init = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
    net.load_state_dict(ck_init["ema"])
    from_fp32 = not args.from_qat
    if from_fp32:
        net.recenter_mse()
        net.mix.fill_(1.0)
        net.auxmix.fill_(1.0)
        net.fixed.fill_(0.0)
        a1_0, a2_0, a10_0 = eval_student_tta(net, x_dv, y_dv, "diag1_10")
        m0 = net.measure_layer_entropies()
        print(f"[Stage2:{args.tag}] Post-MSE-recenter epoch-0 quantized acc: 1v={a1_0*100:.2f}%, 10v={a10_0*100:.2f}%, est_bytes={m0['est_bytes']}, pw_s1={m0['pw_s1_H']:.3f}, pw_s2={m0['pw_s2_H']:.3f}, dw={m0['dw_all_H']:.3f}", flush=True)
        # Start blend cleanly at 0.25 -> 1.0 over first 18 epochs for smooth QAT entry
        net.mix.fill_(0.25)
        net.auxmix.fill_(0.25)
    else:
        net.mix.fill_(1.0)
        net.auxmix.fill_(1.0)
        net.fixed.fill_(0.0)
        a1_0, a2_0, a10_0 = eval_student_tta(net, x_dv, y_dv, "diag1_10")
        m0 = net.measure_layer_entropies()
        print(f"[Stage2:{args.tag}] Branched from QAT ckpt {args.init_ckpt}: 1v={a1_0*100:.2f}%, 10v={a10_0*100:.2f}%, est_bytes={m0['est_bytes']}, pw_s1={m0['pw_s1_H']:.3f}, pw_s2={m0['pw_s2_H']:.3f}, dw={m0['dw_all_H']:.3f}", flush=True)

    ema = SmoothEMA(net, decay=args.ema_decay)
    c_net = torch.compile(network)

    groups = [
        {"params": list(net.values[:2]), "factor": 1.0, "weight_decay": args.wd},
        {"params": [net.values[2]], "factor": 1.0, "weight_decay": 0.0},
        {"params": list(net.logs), "factor": 1.15, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-8, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=1000)

    N = len(y_tr)
    steps = aug.steps
    qat_epochs = args.qat_epochs
    polish_epochs = args.polish_epochs
    total_epochs = qat_epochs + polish_epochs
    T = args.kd_T
    T2 = T * T

    lam = args.init_lam
    byte_offset = 0
    est_bytes = m0["est_bytes"] + byte_offset
    target_bytes = args.target_bytes
    saved_branch = False
    best_cand = None
    history = []

    print(
        f"[Stage2:{args.tag}] qat_ep={qat_epochs}, polish_ep={polish_epochs}, target_bytes={target_bytes}, "
        f"lr={args.lr}, init_lam={lam}, w_live={w_live}",
        flush=True,
    )

    for ep in range(1, total_epochs + 1):
        t_ep = time.time()
        in_polish = ep > qat_epochs

        # Transition to Frozen-Code Polish (Stage 3)!
        if ep == qat_epochs + 1:
            # Load best unfrozen EMA (or current EMA) and freeze exact integer codes!
            net.load_state_dict(ema.ema.state_dict())
            net.mix.fill_(1.0)
            net.auxmix.fill_(1.0)
            net.freeze_codes()
            ema.sync_from(net)
            # Re-init optimizer cleanly for polish (scales + biases + LN + rs ONLY!)
            polish_groups = [
                {"params": [net.values[2]], "factor": 1.0, "weight_decay": 0.0},
                {"params": list(net.logs), "factor": 1.0, "weight_decay": 0.0},
            ]
            opt = torch.optim.AdamW(polish_groups, lr=args.polish_lr, betas=(0.9, 0.98), eps=1e-8, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=1000)
            ema = SmoothEMA(net, decay=0.996)
            m_f = net.measure_layer_entropies()
            a1_f, a2_f, a10_f = eval_student_tta(net, x_dv, y_dv, "diag1_10")
            atomic_torch_save({"ema": ema.ema.state_dict(), "epoch": ep - 1, "metrics": m_f}, out_dir / f"{args.tag}_prefreeze.pt")
            print(
                f"[Stage3:{args.tag}] FROZE CODES at ep {ep-1}! pre-polish 1v={a1_f*100:.2f}%, 10v={a10_f*100:.2f}%, "
                f"pw_s1={m_f['pw_s1_H']:.3f}, pw_s2={m_f['pw_s2_H']:.3f}, dw={m_f['dw_all_H']:.3f}, est_B={m_f['est_bytes']}",
                flush=True,
            )

        # Schedule mix, auxmix, rd, lam during QAT
        if not in_polish:
            q_frac = ep / qat_epochs
            if from_fp32:
                blend = min(1.0, 0.25 + 0.75 * (ep / 18.0))
                aux_b = min(1.0, 0.25 + 0.75 * (ep / 24.0))
            else:
                blend = 1.0
                aux_b = 1.0
            net.mix.fill_(blend)
            net.auxmix.fill_(aux_b)

            # Smooth target schedule: glide down toward target_bytes smoothly so weights adapt without shock
            if from_fp32 and q_frac < 0.12:
                cur_goal = target_bytes + 2200
            elif q_frac < 0.35:
                cur_goal = target_bytes + 1200
            elif q_frac < 0.65:
                cur_goal = target_bytes + 400
            else:
                cur_goal = target_bytes

            # Smooth PI controller on actual estimated archive bytes (gentle gain so weights never collapse!)
            if ep >= (10 if from_fp32 else 2):
                err_kb = (est_bytes - cur_goal) / 1000.0
                lam = min(args.max_lam, max(0.0005, lam + args.lam_gain * err_kb))

            net.lam.fill_(blend * lam)
            net.rd.fill_(min(0.06, lam * 0.45) * blend)

            # Save branch checkpoint mid-QAT for sub35 sweep
            if args.save_branch_ep > 0 and not saved_branch and ep >= args.save_branch_ep:
                saved_branch = True
                atomic_torch_save(
                    {"ema": ema.ema.state_dict(), "net": net.state_dict(), "epoch": ep, "lam": lam, "est_bytes": est_bytes},
                    out_dir / f"{args.tag}_branch_ep{ep}.pt",
                )
                print(f"[Stage2:{args.tag}] Saved unfrozen branch ckpt at ep {ep} (est_B={est_bytes}, lam={lam:.5f})", flush=True)

            # Augmentation during QAT: keep strong regularization (ep240->300 proved clean-only overfits!)
            if q_frac < 0.88:
                aug.affine_p, aug.color_p, aug.color_mag = 0.18, 0.45, 0.20
                aug.cutmix_p, aug.mixup_p = 0.28, 0.12
                aug.cutout_p, aug.cutout_half = 0.60, 6
            else:
                aug.affine_p, aug.color_p, aug.color_mag = 0.06, 0.35, 0.14
                aug.cutmix_p, aug.mixup_p = 0.18, 0.05
                aug.cutout_p, aug.cutout_half = 0.45, 5
        else:
            # Stage 3 Frozen-Code Polish: moderate-strong regularization so scales stay calibrated without overfitting
            net.mix.fill_(1.0)
            net.auxmix.fill_(1.0)
            net.lam.fill_(0.0)
            aug.affine_p, aug.color_p, aug.color_mag = 0.0, 0.30, 0.12
            aug.cutmix_p, aug.mixup_p = 0.18, 0.0
            aug.cutout_p, aug.cutout_half = 0.45, 5

        net.train()
        perm = torch.randperm(N, device="cuda")[:steps * args.batch].view(steps, args.batch)
        loss_sum = torch.zeros((), device="cuda")

        cur_kd_alpha = args.polish_kd_alpha if in_polish else args.kd_alpha
        cur_w_live = (0.25 if (teacher.live_model is not None and not args.no_live) else 0.0) if in_polish else w_live

        for s in range(steps):
            if not in_polish:
                gstep = (ep - 1) * steps + s
                lr = cosine_lr(gstep, qat_epochs * steps, int(0.05 * qat_epochs * steps), args.lr, args.min_lr)
            else:
                pstep = (ep - qat_epochs - 1) * steps + s
                lr = cosine_lr(pstep, polish_epochs * steps, int(0.08 * polish_epochs * steps), args.polish_lr, args.polish_lr * 0.01)

            for pg in opt.param_groups:
                pg["lr"] = pg["factor"] * lr

            xb, y_oh, p_c = aug.make_batch(perm[s])
            p_t = teacher.get_target_probs(xb, p_c, T, cur_w_live)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if in_polish:
                    out = net(xb, with_rate=False, net_fn=c_net)
                    rate = None
                else:
                    out, rate = net(xb, with_rate=True, net_fn=c_net)
                of = out.float()
                y_ls = y_oh * 0.98 + 0.002  # ls=0.02
                loss_ce = -(y_ls * F.log_softmax(of, dim=1)).sum(dim=1).mean()
                loss_kd = F.kl_div(F.log_softmax(of / T, dim=1), p_t, reduction="batchmean") * T2
                loss = (1.0 - cur_kd_alpha) * loss_ce + cur_kd_alpha * loss_kd
                if not in_polish:
                    loss = loss + net.lam * rate

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            scaler.step(opt)
            scaler.update()
            ema.update()
            loss_sum += loss.detach()

        torch.cuda.synchronize()
        ep_s = time.time() - t_ep
        elapsed = time.time() - t0

        m_ep = ema.ema.measure_layer_entropies()
        est_bytes = m_ep["est_bytes"] + byte_offset

        # Calibrate byte estimator against exact real archive bytes periodically during QAT
        cal_eps = {25, 50, 75, 100, 125, 145, max(1, qat_epochs - 8)}
        if (not in_polish) and ep in cal_eps:
            cal_net = copy.deepcopy(ema.ema)
            cal_net.mix.fill_(1.0)
            cal_net.auxmix.fill_(1.0)
            pw_s, dw_s, aux_v, meta_f16, ak = cal_net.extract_raw_symbols()
            cal_tar = out_dir / f"{args.tag}_cal_tmp.tar.gz"
            cinfo = encode_best_archive(pw_s, dw_s, aux_v, meta_f16, ak, "diag1_10", cal_tar)
            real_cal = cinfo["archive_bytes"]
            if cal_tar.exists():
                cal_tar.unlink()
            byte_offset = real_cal - m_ep["est_bytes"]
            est_bytes = real_cal
            print(f"[Calib:{args.tag}] ep {ep}: real_bytes={real_cal} ({cinfo['strategy']}), updated byte_offset={byte_offset:+d}", flush=True)

        # Log progress
        do_log = (
            ep <= 3
            or ep % 10 == 0
            or ep == qat_epochs
            or ep == total_epochs
            or (in_polish and ep % 5 == 0)
        )
        if do_log:
            a1, a2, a10 = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
            phase_str = "Polish" if in_polish else "QAT"
            print(
                f"[{phase_str}:{args.tag}] ep {ep:3d}/{total_epochs} ({elapsed/60:.1f}m, {ep_s:.2f}s/ep) "
                f"loss={loss_sum.item()/steps:.4f} | 1v={a1*100:.2f}% 10v={a10*100:.2f}% | "
                f"pw(s1={m_ep['pw_s1_H']:.3f},s2={m_ep['pw_s2_H']:.3f},all={m_ep['pw_all_H']:.3f}) "
                f"dw={m_ep['dw_all_H']:.3f} estB={est_bytes} lam={lam:.5f}",
                flush=True,
            )

        # Periodic preemption-proof checkpoint inside Stage 2/3
        if ep % 20 == 0 or ep == qat_epochs or ep == total_epochs:
            atomic_torch_save(
                {"ema": ema.ema.state_dict(), "net": net.state_dict(), "epoch": ep, "lam": lam, "est_bytes": est_bytes, "in_polish": in_polish},
                out_dir / f"{args.tag}_latest.pt",
            )

        # Save periodic & final checkpoints + exact archive export at key milestones
        do_export = (
            ep == qat_epochs
            or ep == total_epochs
            or (in_polish and (ep - qat_epochs) % 5 == 0)
            or (not in_polish and ep >= int(0.80 * qat_epochs) and ep % 20 == 0)
        )
        if do_export:
            eval_net = copy.deepcopy(ema.ema)
            eval_net.mix.fill_(1.0)
            eval_net.auxmix.fill_(1.0)
            pw_s, dw_s, aux_v, meta_f16, ak = eval_net.extract_raw_symbols()
            tar_p = out_dir / f"{args.tag}_ep{ep}_diag1_10.tar.gz"
            cinfo = encode_best_archive(pw_s, dw_s, aux_v, meta_f16, ak, "diag1_10", tar_p)
            a_tta, c_tta, a1_v, c1_v, nv = evaluate_archive(tar_p, x_dv_np, y_dv_np)
            real_b = cinfo["archive_bytes"]
            byte_offset = real_b - m_ep["est_bytes"]
            est_bytes = real_b
            rec = dict(
                tag=f"{args.tag}_ep{ep}",
                epoch=ep,
                in_polish=in_polish,
                archive_bytes=real_b,
                strategy=cinfo["strategy"],
                blob_bytes=cinfo["blob_bytes"],
                code_bytes=cinfo["code_bytes"],
                dev_acc_diag10=a_tta,
                dev_correct_diag10=c_tta,
                dev_acc_1view=a1_v,
                dev_correct_1view=c1_v,
                pw_s1_H=round(m_ep["pw_s1_H"], 4),
                pw_s2_H=round(m_ep["pw_s2_H"], 4),
                pw_all_H=round(m_ep["pw_all_H"], 4),
                dw_all_H=round(m_ep["dw_all_H"], 4),
                tar_path=str(tar_p),
            )
            history.append(rec)
            print(f"[EXPORT:{args.tag}] {json.dumps(rec)}", flush=True)
            # Keep best within byte cap (args.max_bytes)
            ok = real_b <= args.max_bytes
            if best_cand is None or (ok, rec["dev_acc_diag10"], -real_b) > (
                best_cand["archive_bytes"] <= args.max_bytes, best_cand["dev_acc_diag10"], -best_cand["archive_bytes"]
            ):
                best_cand = rec
                atomic_torch_save(
                    {"ema": eval_net.state_dict(), "rec": rec, "layer_metrics": m_ep},
                    out_dir / f"{args.tag}_best.pt",
                )

    # Load best checkpoint of this run and sweep all canonical TTAs!
    best_ck = torch.load(out_dir / f"{args.tag}_best.pt", map_location="cuda", weights_only=False)
    best_net = Student(aux_k=args.aux_k).cuda()
    best_net.load_state_dict(best_ck["ema"])
    best_net.mix.fill_(1.0)
    best_net.auxmix.fill_(1.0)
    pw_s, dw_s, aux_v, meta_f16, ak = best_net.extract_raw_symbols()

    tta_results = {}
    best_tta_rec = None
    for tta_name in ("diag1_10", "axis1_10", "axis2_10", "grid18", "grid18_w6", "combo26"):
        out_tar = out_dir / f"{args.tag}_best_{tta_name}.tar.gz"
        cinfo = encode_best_archive(pw_s, dw_s, aux_v, meta_f16, ak, tta_name, out_tar)
        a_tta, c_tta, a1_v, c1_v, nv = evaluate_archive(out_tar, x_dv_np, y_dv_np)
        trec = dict(
            tta=tta_name,
            views=nv,
            archive_bytes=cinfo["archive_bytes"],
            archive_sha256=sha256_file(out_tar),
            strategy=cinfo["strategy"],
            blob_bytes=cinfo["blob_bytes"],
            code_bytes=cinfo["code_bytes"],
            dev_acc_tta=a_tta,
            dev_correct_tta=c_tta,
            dev_acc_1view=a1_v,
            dev_correct_1view=c1_v,
            tar=str(out_tar),
        )
        tta_results[tta_name] = trec
        print(f"[TTA:{args.tag}] {tta_name:10s}: bytes={trec['archive_bytes']} ({trec['strategy']}) | tta={a_tta*100:.2f}% ({c_tta}/5000) | 1v={a1_v*100:.2f}%", flush=True)
        ok = trec["archive_bytes"] <= args.max_bytes
        if best_tta_rec is None or (ok, trec["dev_acc_tta"], -trec["archive_bytes"]) > (
            best_tta_rec["archive_bytes"] <= args.max_bytes, best_tta_rec["dev_acc_tta"], -best_tta_rec["archive_bytes"]
        ):
            best_tta_rec = trec

    summary = dict(
        tag=args.tag,
        target_bytes=target_bytes,
        max_bytes=args.max_bytes,
        best_checkpoint_rec=best_cand,
        layer_metrics=best_ck["layer_metrics"],
        best_tta_winner=best_tta_rec,
        tta_results=tta_results,
        history=history,
        teachers=teacher.cached_names,
        live_teacher=teacher.live_name,
        seconds=round(time.time() - t0, 1),
    )
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== STAGE 2/3 ({args.tag}) DONE in {summary['seconds']}s === WINNER: {json.dumps(best_tta_rec)}", flush=True)


# ============================================================================
# Standalone Polish (e.g. 7-bit AUX polish or extra frozen-code polish from saved ckpt)
# ============================================================================
def run_polish(args):
    t0 = time.time()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    x_tr, y_tr, x_dv_np, y_dv_np = load_data(args.data_dir)
    x_dv = norm_nchw_from_u8_nhwc(x_dv_np, "cuda").half()
    y_dv = torch.from_numpy(y_dv_np).cuda()

    teacher = TeacherBundle(args.teachers_dir, y_tr, x_dv_np, y_dv_np, use_live=not args.no_live, device="cuda")
    w_live = 0.0 if (args.no_live or teacher.live_model is None) else 0.25

    aug = GPUAugBatches(x_tr, y_tr, teacher.cached_logits, args.batch, kd_T=args.kd_T)
    aug.affine_p, aug.color_p, aug.color_mag = 0.0, 0.25, 0.08
    aug.cutmix_p, aug.mixup_p = 0.10, 0.0
    aug.cutout_p, aug.cutout_half = 0.35, 5

    ck = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
    net = Student(aux_k=args.aux_k).cuda()
    net.load_state_dict(ck["ema"])
    net.mix.fill_(1.0)
    net.auxmix.fill_(1.0)
    if net.fixed.item() < 0.5:
        net.freeze_codes()
    else:
        net.is_frozen = True
    ema = SmoothEMA(net, decay=0.996)
    c_net = torch.compile(network)

    opt = torch.optim.AdamW(
        [{"params": [net.values[2]], "weight_decay": 0.0}, {"params": list(net.logs), "weight_decay": 0.0}],
        lr=args.polish_lr, betas=(0.9, 0.98), eps=1e-8, fused=True
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=1000)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N = len(y_tr)
    steps = aug.steps
    T = args.kd_T
    T2 = T * T

    a1_0, a2_0, a10_0 = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
    best_acc, best_1v = a10_0, a1_0
    atomic_torch_save({"ema": ema.ema.state_dict(), "epoch": 0, "dev_10v": a10_0, "dev_1v": a1_0, "aux_k": args.aux_k}, out_dir / f"{args.tag}_best.pt")
    print(f"[Polish:{args.tag}] Init aux_k={args.aux_k}: 1v={a1_0*100:.2f}%, 2v={a2_0*100:.2f}%, 10v={a10_0*100:.2f}%", flush=True)
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(N, device="cuda")[:steps * args.batch].view(steps, args.batch)
        loss_sum = torch.zeros((), device="cuda")
        for s in range(steps):
            gstep = (ep - 1) * steps + s
            lr = cosine_lr(gstep, args.epochs * steps, int(0.08 * args.epochs * steps), args.polish_lr, args.polish_lr * 0.01)
            for pg in opt.param_groups:
                pg["lr"] = lr
            xb, y_oh, p_c = aug.make_batch(perm[s])
            p_t = teacher.get_target_probs(xb, p_c, T, w_live)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = net(xb, with_rate=False, net_fn=c_net)
                of = out.float()
                y_ls = y_oh * 0.98 + 0.002
                loss_ce = -(y_ls * F.log_softmax(of, dim=1)).sum(dim=1).mean()
                loss_kd = F.kl_div(F.log_softmax(of / T, dim=1), p_t, reduction="batchmean") * T2
                loss = (1.0 - args.kd_alpha) * loss_ce + args.kd_alpha * loss_kd
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            scaler.step(opt)
            scaler.update()
            ema.update()
            loss_sum += loss.detach()
        torch.cuda.synchronize()
        if ep % 2 == 0 or ep == args.epochs:
            a1, a2, a10 = eval_student_tta(ema.ema, x_dv, y_dv, "diag1_10")
            if (a10, a1) > (best_acc, best_1v):
                best_acc, best_1v = a10, a1
                atomic_torch_save({"ema": ema.ema.state_dict(), "epoch": ep, "dev_10v": a10, "dev_1v": a1, "aux_k": args.aux_k}, out_dir / f"{args.tag}_best.pt")
            print(f"[Polish:{args.tag}] ep {ep:3d}/{args.epochs} loss={loss_sum.item()/steps:.4f} | 1v={a1*100:.2f}% 10v={a10*100:.2f}% best=({best_acc*100:.2f}%/{best_1v*100:.2f}%)", flush=True)

    # Export and sweep TTA
    bck = torch.load(out_dir / f"{args.tag}_best.pt", map_location="cuda", weights_only=False)
    net.load_state_dict(bck["ema"])
    pw_s, dw_s, aux_v, meta_f16, ak = net.extract_raw_symbols(aux_k=args.aux_k)
    tta_results = {}
    for tta_name in ("diag1_10", "axis1_10", "axis2_10", "grid18", "grid18_w6", "combo26"):
        out_tar = out_dir / f"{args.tag}_{tta_name}.tar.gz"
        cinfo = encode_best_archive(pw_s, dw_s, aux_v, meta_f16, ak, tta_name, out_tar)
        a_tta, c_tta, a1_v, c1_v, nv = evaluate_archive(out_tar, x_dv_np, y_dv_np)
        trec = dict(
            tta=tta_name, views=nv, archive_bytes=cinfo["archive_bytes"],
            archive_sha256=sha256_file(out_tar), strategy=cinfo["strategy"],
            dev_acc_tta=a_tta, dev_correct_tta=c_tta, dev_acc_1view=a1_v, dev_correct_1view=c1_v, tar=str(out_tar),
        )
        tta_results[tta_name] = trec
        print(f"[PolishTTA:{args.tag}] {tta_name:10s}: bytes={trec['archive_bytes']} | tta={a_tta*100:.2f}% ({c_tta}/5000) | 1v={a1_v*100:.2f}%", flush=True)
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(dict(tag=args.tag, aux_k=args.aux_k, tta_results=tta_results, seconds=round(time.time()-t0, 1)), indent=2) + "\n")


# ============================================================================
# Independent Verification of Any Canonical Archive
# ============================================================================
def run_verify(args):
    t0 = time.time()
    _, _, x_dv_np, y_dv_np = load_data(args.data_dir)
    path = Path(args.archive)
    assert path.exists(), f"Missing archive: {path}"
    a_tta, c_tta, a1, c1, nv = evaluate_archive(path, x_dv_np, y_dv_np)
    res = dict(
        archive=str(path),
        archive_bytes=path.stat().st_size,
        archive_sha256=sha256_file(path),
        device="cuda" if torch.cuda.is_available() else "cpu",
        torch_version=torch.__version__,
        shipped_views=nv,
        dev_acc_shipped_tta=a_tta,
        dev_correct_shipped_tta=c_tta,
        dev_acc_1view=a1,
        dev_correct_1view=c1,
        dev_examples=len(y_dv_np),
        seconds=round(time.time() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--data-dir", type=str, default="/scratch/w3_35k")
    p1.add_argument("--teachers-dir", type=str, default="/scratch/w3_35k/teachers")
    p1.add_argument("--out-dir", type=str, default="/scratch/w3_35k/out")
    p1.add_argument("--epochs", type=int, default=320)
    p1.add_argument("--batch", type=int, default=256)
    p1.add_argument("--lr", type=float, default=4.0e-3)
    p1.add_argument("--min-lr", type=float, default=2.0e-5)
    p1.add_argument("--warmup-epochs", type=float, default=12.0)
    p1.add_argument("--wd", type=float, default=0.05)
    p1.add_argument("--ema-decay", type=float, default=0.999)
    p1.add_argument("--kd-T", type=float, default=1.6)
    p1.add_argument("--kd-alpha", type=float, default=0.85)
    p1.add_argument("--w-live", type=float, default=0.70)
    p1.add_argument("--no-live", action="store_true")
    p1.add_argument("--init-ckpt", type=str, default="")
    p1.add_argument("--resume", type=str, default="")
    p1.add_argument("--seed", type=int, default=2026301)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--tag", type=str, default="main36k")
    p2.add_argument("--data-dir", type=str, default="/scratch/w3_35k")
    p2.add_argument("--teachers-dir", type=str, default="/scratch/w3_35k/teachers")
    p2.add_argument("--out-dir", type=str, default="/scratch/w3_35k/out")
    p2.add_argument("--init-ckpt", type=str, required=True)
    p2.add_argument("--from-qat", action="store_true")
    p2.add_argument("--qat-epochs", type=int, default=200)
    p2.add_argument("--polish-epochs", type=int, default=45)
    p2.add_argument("--batch", type=int, default=256)
    p2.add_argument("--lr", type=float, default=2.4e-3)
    p2.add_argument("--min-lr", type=float, default=4.0e-5)
    p2.add_argument("--polish-lr", type=float, default=1.2e-3)
    p2.add_argument("--wd", type=float, default=0.04)
    p2.add_argument("--ema-decay", type=float, default=0.9985)
    p2.add_argument("--kd-T", type=float, default=1.6)
    p2.add_argument("--kd-alpha", type=float, default=0.90)
    p2.add_argument("--polish-kd-alpha", type=float, default=0.90)
    p2.add_argument("--w-live", type=float, default=0.65)
    p2.add_argument("--no-live", action="store_true")
    p2.add_argument("--aux-k", type=int, default=64)
    p2.add_argument("--target-bytes", type=int, default=36000)
    p2.add_argument("--max-bytes", type=int, default=36800)
    p2.add_argument("--init-lam", type=float, default=0.012)
    p2.add_argument("--max-lam", type=float, default=0.09)
    p2.add_argument("--lam-gain", type=float, default=0.004)
    p2.add_argument("--save-branch-ep", type=int, default=120)
    p2.add_argument("--dw-scale", type=float, default=1.0)
    p2.add_argument("--seed", type=int, default=2026302)

    p3 = sub.add_parser("polish")
    p3.add_argument("--tag", type=str, default="polish7b")
    p3.add_argument("--data-dir", type=str, default="/scratch/w3_35k")
    p3.add_argument("--teachers-dir", type=str, default="/scratch/w3_35k/teachers")
    p3.add_argument("--out-dir", type=str, default="/scratch/w3_35k/out")
    p3.add_argument("--init-ckpt", type=str, required=True)
    p3.add_argument("--epochs", type=int, default=40)
    p3.add_argument("--batch", type=int, default=256)
    p3.add_argument("--polish-lr", type=float, default=1.0e-3)
    p3.add_argument("--kd-T", type=float, default=1.5)
    p3.add_argument("--kd-alpha", type=float, default=0.90)
    p3.add_argument("--aux-k", type=int, default=128)
    p3.add_argument("--no-live", action="store_true")
    p3.add_argument("--seed", type=int, default=2026303)

    pv = sub.add_parser("verify")
    pv.add_argument("--data-dir", type=str, default="/scratch/w3_35k")
    pv.add_argument("--archive", type=str, required=True)

    args = p.parse_args()
    if args.cmd == "stage1":
        run_stage1(args)
    elif args.cmd == "stage2":
        run_stage2(args)
    elif args.cmd == "polish":
        run_polish(args)
    elif args.cmd == "verify":
        run_verify(args)


if __name__ == "__main__":
    main()
