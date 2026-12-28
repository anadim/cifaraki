#!/usr/bin/env python3
"""
100% Clean, Leak-Free 45k CIFAR-10 Teacher Trainer (WRN-28-10, PreActResNet-34, Wide-Tiniest).

Strictly leak-free guarantees:
  - Reads ONLY data_batch_1..5 from cifar10_train_only.tar.gz (asserts zero test_batch).
  - Trains ONLY on train_idx_45k.npy (45,000 images, 4,500/class).
  - Computes channel mean/std strictly on train_idx_45k.npy.
  - Evaluates honestly on disjoint dev_idx_5k.npy (5,000 images, 500/class).
  - Zero pretrained weights (pretrained=False everywhere).
  - Checkpoints atomically every --ckpt-every epochs for preemption resilience.
  - Exports FP16 clean 1-view, 2-view (clean+flip), and 10-view logits on all 45k train & 5k dev images.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import random
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def load_cifar10_45k_5k(tar_path, train_idx_path, dev_idx_path):
    tr_idx = np.load(train_idx_path)
    dv_idx = np.load(dev_idx_path)
    assert tr_idx.shape == (45000,) and dv_idx.shape == (5000,)
    assert len(set(tr_idx.tolist()) & set(dv_idx.tolist())) == 0, "LEAK: train/dev overlap!"
    assert np.array_equal(np.sort(np.concatenate([tr_idx, dv_idx])), np.arange(50000))

    batches = {}
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            assert "test_batch" not in base.lower(), f"FORBIDDEN test_batch found in archive: {m.name}"
            if base.startswith("data_batch_") and m.isfile():
                idx = int(base.split("_")[-1])
                with tar.extractfile(m) as f:
                    d = pickle.load(f, encoding="bytes")
                batches[idx] = (
                    d[b"data"].reshape(-1, 3, 32, 32).copy(),  # NCHW uint8
                    np.array(d[b"labels"], dtype=np.int64),
                )
    assert sorted(batches.keys()) == [1, 2, 3, 4, 5], f"Unexpected batches: {sorted(batches.keys())}"
    x_all = np.concatenate([batches[i][0] for i in range(1, 6)], axis=0)
    y_all = np.concatenate([batches[i][1] for i in range(1, 6)], axis=0)
    assert x_all.shape == (50000, 3, 32, 32) and y_all.shape == (50000,)

    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_dv, y_dv = x_all[dv_idx], y_all[dv_idx]
    assert np.all(np.bincount(y_tr, minlength=10) == 4500)
    assert np.all(np.bincount(y_dv, minlength=10) == 500)
    return x_tr, y_tr, x_dv, y_dv


# =============================================================================
# Fast GPU-Resident Augmentation (Zero CPU-GPU syncs)
# =============================================================================
class GPUAugment:
    def __init__(
        self,
        mean,
        std,
        device,
        cutout_len=16,
        cutout_prob=0.8,
        color_prob=0.5,
        affine_prob=0.30,
        ra_extra_prob=0.15,
    ):
        self.mean = mean.view(1, 3, 1, 1)
        self.std = std.view(1, 3, 1, 1)
        self.ar32 = torch.arange(32, device=device)
        self.ar3 = torch.arange(3, device=device).view(1, 3, 1, 1)
        self.yy = self.ar32.view(1, 32, 1)
        self.xx = self.ar32.view(1, 1, 32)
        self.cutout_len = cutout_len
        self.cutout_prob = cutout_prob
        self.color_prob = color_prob
        self.affine_prob = affine_prob
        self.ra_extra_prob = ra_extra_prob

    @torch.no_grad()
    def __call__(self, x_u8, mild=False):
        # x_u8: (B, 3, 32, 32) uint8 on GPU -> normalized float32 NCHW
        B = x_u8.size(0)
        dev = x_u8.device
        x = x_u8.float().mul_(1.0 / 255.0)

        # Horizontal flip
        flip = torch.rand((B, 1, 1, 1), device=dev) < 0.5
        x = torch.where(flip, x.flip(-1), x)

        # RandomCrop(32, pad=4, reflect)
        xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
        dy = torch.randint(0, 9, (B,), device=dev)
        dx = torch.randint(0, 9, (B,), device=dev)
        row = dy[:, None] + self.ar32[None, :]
        col = dx[:, None] + self.ar32[None, :]
        b_idx = torch.arange(B, device=dev)[:, None, None, None]
        x = xp[b_idx, self.ar3, row[:, None, :, None], col[:, None, None, :]]

        aff_p = self.affine_prob * (0.25 if mild else 1.0)
        col_p = self.color_prob * (0.35 if mild else 1.0)
        ext_p = self.ra_extra_prob * (0.0 if mild else 1.0)
        co_p = self.cutout_prob * (0.40 if mild else 1.0)

        # RandAugment-style geometric affine (rotation + shear + slight scale)
        if aff_p > 0:
            do_aff = (torch.rand(B, device=dev) < aff_p).float()
            ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * (15.0 * math.pi / 180.0) * do_aff
            shx = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.15 * do_aff
            shy = (torch.rand(B, device=dev) * 2.0 - 1.0) * 0.15 * do_aff
            sc = 1.0 + ((torch.rand(B, device=dev) * 2.0 - 1.0) * 0.08) * do_aff
            ca, sa = torch.cos(ang) * sc, torch.sin(ang) * sc
            theta = torch.zeros((B, 2, 3), device=dev)
            theta[:, 0, 0] = ca + sa * shy
            theta[:, 0, 1] = -sa + ca * shx
            theta[:, 1, 0] = sa + ca * shy
            theta[:, 1, 1] = ca - sa * shx
            grid = F.affine_grid(theta, (B, 3, 32, 32), align_corners=False)
            x_aff = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            x = torch.where(do_aff.view(B, 1, 1, 1) > 0.5, x_aff, x)

        # RandAugment-style color jitter (brightness, contrast, saturation)
        if col_p > 0:
            do_b = (torch.rand((B, 1, 1, 1), device=dev) < col_p).float()
            x = x * (1.0 + do_b * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.30))

            do_c = (torch.rand((B, 1, 1, 1), device=dev) < col_p).float()
            mu = x.mean(dim=(2, 3), keepdim=True)
            x = mu + (x - mu) * (1.0 + do_c * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.30))

            do_s = (torch.rand((B, 1, 1, 1), device=dev) < col_p).float()
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = gray + (x - gray) * (1.0 + do_s * ((torch.rand((B, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.30))

        # Light RandAugment solarize / posterize
        if ext_p > 0:
            do_sol = torch.rand((B, 1, 1, 1), device=dev) < (ext_p * 0.6)
            x = torch.where(do_sol & (x > 0.55), 1.0 - x, x)
            do_post = torch.rand((B, 1, 1, 1), device=dev) < ext_p
            x = torch.where(do_post, (x.clamp(0.0, 1.0) * 15.0).round() * (1.0 / 15.0), x)

        x = x.clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        # Cutout(cutout_len)
        if co_p > 0 and self.cutout_len > 0:
            h = self.cutout_len // 2
            cy = torch.randint(0, 32, (B, 1, 1), device=dev)
            cx = torch.randint(0, 32, (B, 1, 1), device=dev)
            mask = (
                (self.yy >= cy - h)
                & (self.yy < cy + h)
                & (self.xx >= cx - h)
                & (self.xx < cx + h)
            ).unsqueeze(1)
            apply_co = torch.rand((B, 1, 1, 1), device=dev) < co_p
            x = x.masked_fill(mask & apply_co, 0.0)

        return x


def apply_mixup_cutmix(x, y, prob=0.0, mixup_alpha=0.4, cutmix_alpha=1.0, label_smoothing=0.1):
    y_oh = F.one_hot(y, 10).float()
    if label_smoothing > 0.0:
        y_oh = y_oh * (1.0 - label_smoothing) + label_smoothing / 10.0
    if prob <= 0.0 or random.random() > prob:
        return x, y_oh
    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        return lam * x + (1.0 - lam) * x[perm], lam * y_oh + (1.0 - lam) * y_oh[perm]
    else:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_rat = math.sqrt(1.0 - lam)
        cw = max(1, int(W * cut_rat))
        ch = max(1, int(H * cut_rat))
        cx = random.randint(0, W - 1)
        cy = random.randint(0, H - 1)
        x1, x2 = max(0, cx - cw // 2), min(W, cx + cw // 2)
        y1, y2 = max(0, cy - ch // 2), min(H, cy + ch // 2)
        xm = x.clone()
        xm[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(H * W))
        return xm, lam * y_oh + (1.0 - lam) * y_oh[perm]


# =============================================================================
# 1. WideResNet-28-10 (pretrained=False)
# =============================================================================
class WRNBasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, stride=1, padding=1, bias=False)
        self.drop_rate = drop_rate
        self.equal_io = in_planes == out_planes and stride == 1
        self.shortcut = None if self.equal_io else nn.Conv2d(in_planes, out_planes, 1, stride=stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        sc = x if self.equal_io else self.shortcut(h)
        out = self.conv1(h)
        out = F.relu(self.bn2(out), inplace=True)
        if self.drop_rate > 0.0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        return out + sc


class WideResNet(nn.Module):
    def __init__(self, depth=28, widen_factor=10, drop_rate=0.0, num_classes=10, pretrained=False):
        super().__init__()
        assert not pretrained, "pretrained weights are strictly forbidden!"
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        ch = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.conv1 = nn.Conv2d(3, ch[0], 3, stride=1, padding=1, bias=False)
        self.block1 = self._make_layer(ch[0], ch[1], n, 1, drop_rate)
        self.block2 = self._make_layer(ch[1], ch[2], n, 2, drop_rate)
        self.block3 = self._make_layer(ch[2], ch[3], n, 2, drop_rate)
        self.bn = nn.BatchNorm2d(ch[3])
        self.fc = nn.Linear(ch[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(in_p, out_p, n, stride, drop_rate):
        layers = [WRNBasicBlock(in_p, out_p, stride, drop_rate)]
        for _ in range(1, n):
            layers.append(WRNBasicBlock(out_p, out_p, 1, drop_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = F.relu(self.bn(x), inplace=True)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# =============================================================================
# 2. PreActResNet-34 (pretrained=False)
# =============================================================================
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


class PreActResNet(nn.Module):
    def __init__(self, blocks=(3, 4, 6, 3), ch=(64, 128, 256, 512), num_classes=10, pretrained=False):
        super().__init__()
        assert not pretrained, "pretrained weights are strictly forbidden!"
        self.conv1 = nn.Conv2d(3, ch[0], 3, stride=1, padding=1, bias=False)
        self.l1 = self._mk(ch[0], ch[0], blocks[0], 1)
        self.l2 = self._mk(ch[0], ch[1], blocks[1], 2)
        self.l3 = self._mk(ch[1], ch[2], blocks[2], 2)
        self.l4 = self._mk(ch[2], ch[3], blocks[3], 2)
        self.bn = nn.BatchNorm2d(ch[3])
        self.fc = nn.Linear(ch[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    @staticmethod
    def _mk(i, o, n, s):
        return nn.Sequential(*([PreActBlock(i, o, s)] + [PreActBlock(o, o, 1) for _ in range(n - 1)]))

    def forward(self, x):
        x = self.conv1(x)
        x = self.l4(self.l3(self.l2(self.l1(x))))
        x = F.adaptive_avg_pool2d(F.relu(self.bn(x), inplace=True), 1).flatten(1)
        return self.fc(x)


# =============================================================================
# 3. Wide-Tiniest (Complementary Multi-Scale DW + LayerNorm2d + Mish/SwiGLU Gate)
# =============================================================================
class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class WideTiniestBlock(nn.Module):
    def __init__(self, dim, ffdim, drop_path=0.0, gate="mish"):
        super().__init__()
        assert dim % 4 == 0
        c = dim // 4
        self.dwconv1 = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c)
        self.dwconv2 = nn.Conv2d(c, c, kernel_size=7, padding=3, groups=c)
        self.dwconv3 = nn.Conv2d(c, c, kernel_size=7, dilation=3, padding=9, groups=c)
        self.ln = LayerNorm2d(dim)
        self.fc1 = nn.Conv2d(dim, ffdim * 2, kernel_size=1)
        self.fc2 = nn.Conv2d(ffdim, dim, kernel_size=1)
        self.rs = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.drop_path = drop_path
        self.gate = gate

    def forward(self, xx):
        x0, x1, x2, x3 = xx.chunk(4, dim=1)
        x1 = self.dwconv1(x1)
        x2 = self.dwconv2(x2)
        x3 = self.dwconv3(F.avg_pool2d(x3, 3, stride=1, padding=1))
        x = torch.cat((x0, x1, x2, x3), dim=1)
        x = self.ln(x)
        u, v = self.fc1(x).chunk(2, dim=1)
        if self.gate == "swiglu":
            x = F.silu(u) * v
        else:
            x = F.mish(u) * v
        x = self.fc2(x)
        if self.drop_path > 0.0 and self.training:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.size(0), 1, 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
            x = x * mask
        return x + xx * self.rs


class WideTiniest(nn.Module):
    def __init__(
        self,
        dims=(96, 160),
        ffs=(96, 160),
        depths=(3, 3),
        drop_path=0.08,
        gate="mish",
        num_classes=10,
        pretrained=False,
    ):
        super().__init__()
        assert not pretrained, "pretrained weights are strictly forbidden!"
        assert len(dims) == len(ffs) == len(depths) >= 2
        self.conv1 = nn.Conv2d(3, dims[0], kernel_size=3, padding=1)
        self.ln1 = LayerNorm2d(dims[0])
        total = sum(depths)
        dps = [drop_path * i / max(1, total - 1) for i in range(total)]

        stages = []
        downs = []
        lns = []
        bi = 0
        for si in range(len(dims)):
            stages.append(
                nn.Sequential(*[WideTiniestBlock(dims[si], ffs[si], dps[bi + j], gate=gate) for j in range(depths[si])])
            )
            bi += depths[si]
            if si + 1 < len(dims):
                g = math.gcd(dims[si], dims[si + 1])
                g = min(g, 16) if g >= 16 and (dims[si] % 16 == 0 and dims[si + 1] % 16 == 0) else math.gcd(dims[si], dims[si + 1])
                downs.append(nn.Conv2d(dims[si], dims[si + 1], kernel_size=4, stride=2, padding=1, groups=g))
                lns.append(LayerNorm2d(dims[si + 1]))

        self.stages = nn.ModuleList(stages)
        self.downs = nn.ModuleList(downs)
        self.lns = nn.ModuleList(lns)
        self.head_ln = nn.LayerNorm(dims[-1])
        self.fc = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.ln1(self.conv1(x))
        x = self.stages[0](x)
        for ds, ln, stg in zip(self.downs, self.lns, self.stages[1:]):
            x = stg(ln(ds(x)))
        x = x.mean(dim=(2, 3))
        return self.fc(self.head_ln(x))


# =============================================================================
# Fast EMA + Evaluation + Clean Logit Export
# =============================================================================
class FastEMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.steps = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ep = list(self.ema.parameters())
        self.sp = list(model.parameters())
        self.eb = [b for b in self.ema.buffers() if b.dtype.is_floating_point]
        self.sb = [b for b in model.buffers() if b.dtype.is_floating_point]

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.ep, self.sp, 1.0 - d)
        if self.eb:
            torch._foreach_copy_(self.eb, self.sb)


def has_batchnorm(model):
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


@torch.no_grad()
def refresh_bn_train_only(model, x_tr_u8, mean, std, bs=256, passes=1):
    """Refresh BatchNorm running stats strictly on 45k train images (zero dev access)."""
    if not has_batchnorm(model):
        return model
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None  # exact cumulative moving average
    m.train()
    N = x_tr_u8.size(0)
    mean_v = mean.view(1, 3, 1, 1)
    std_v = std.view(1, 3, 1, 1)
    ar32 = torch.arange(32, device=x_tr_u8.device)
    ar3 = torch.arange(3, device=x_tr_u8.device).view(1, 3, 1, 1)
    for p in range(passes):
        perm = torch.randperm(N, device=x_tr_u8.device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb = x_tr_u8[idx].float().mul_(1.0 / 255.0)
            if p > 0:
                xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
                B = xb.size(0)
                dy = torch.randint(0, 9, (B,), device=xb.device)
                dx = torch.randint(0, 9, (B,), device=xb.device)
                row = dy[:, None] + ar32[None, :]
                col = dx[:, None] + ar32[None, :]
                bi = torch.arange(B, device=xb.device)[:, None, None, None]
                xb = xp[bi, ar3, row[:, None, :, None], col[:, None, None, :]]
                flip = torch.rand((B, 1, 1, 1), device=xb.device) < 0.5
                xb = torch.where(flip, xb.flip(-1), xb)
            xb = ((xb - mean_v) / std_v).contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                m(xb)
    m.eval()
    return m


@torch.inference_mode()
def extract_logits(model, x_u8, mean, std, bs=256, pad=2, compute_10v=True):
    """Returns (logits_1v, logits_2v, logits_10v) in float32 CPU numpy arrays."""
    model.eval()
    N = x_u8.size(0)
    mean_v = mean.view(1, 3, 1, 1)
    std_v = std.view(1, 3, 1, 1)
    shifts = [(pad, pad), (0, 0), (0, 2 * pad), (2 * pad, 0), (2 * pad, 2 * pad)]

    out1 = np.empty((N, 10), dtype=np.float32)
    out2 = np.empty((N, 10), dtype=np.float32)
    out10 = np.empty((N, 10), dtype=np.float32) if compute_10v else None

    for i in range(0, N, bs):
        xb = x_u8[i : i + bs].float().mul_(1.0 / 255.0).sub_(mean_v).div_(std_v)
        x_cl = xb.contiguous(memory_format=torch.channels_last)
        xf_cl = xb.flip(-1).contiguous(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            l1 = model(x_cl).float()
            lf = model(xf_cl).float()
        l2 = 0.5 * (l1 + lf)
        out1[i : i + bs] = l1.cpu().numpy()
        out2[i : i + bs] = l2.cpu().numpy()

        if compute_10v:
            lsum = l1 + lf
            xp = F.pad(xb, (pad, pad, pad, pad), mode="reflect")
            for dy, dx in shifts[1:]:
                crop = xp[:, :, dy : dy + 32, dx : dx + 32]
                c_cl = crop.contiguous(memory_format=torch.channels_last)
                cf_cl = crop.flip(-1).contiguous(memory_format=torch.channels_last)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lsum = lsum + model(c_cl).float() + model(cf_cl).float()
            out10[i : i + bs] = (lsum * 0.1).cpu().numpy()

    return out1, out2, out10


@torch.inference_mode()
def quick_eval(model, x_dv_u8, y_dv_np, mean, std, bs=256, eval_10v=False):
    l1, l2, l10 = extract_logits(model, x_dv_u8, mean, std, bs=bs, compute_10v=eval_10v)
    a1 = float((l1.argmax(1) == y_dv_np).mean())
    a2 = float((l2.argmax(1) == y_dv_np).mean())
    a10 = float((l10.argmax(1) == y_dv_np).mean()) if eval_10v else -1.0
    return a1, a2, a10


def atomic_torch_save(obj, path):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_model(args):
    if args.arch == "wrn2810":
        return WideResNet(depth=28, widen_factor=10, drop_rate=args.dropout, num_classes=10, pretrained=False)
    elif args.arch == "prn34":
        return PreActResNet(blocks=(3, 4, 6, 3), ch=(64, 128, 256, 512), num_classes=10, pretrained=False)
    elif args.arch == "wtiniest":
        dims = tuple(int(v) for v in args.wt_dims.split(","))
        ffs = tuple(int(v) for v in args.wt_ffs.split(","))
        depths = tuple(int(v) for v in args.wt_depths.split(","))
        return WideTiniest(
            dims=dims,
            ffs=ffs,
            depths=depths,
            drop_path=args.drop_path,
            gate=args.gate,
            num_classes=10,
            pretrained=False,
        )
    else:
        raise ValueError(f"Unknown arch: {args.arch}")


def build_optimizer(model, args):
    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or n.endswith(".bias") or "bn" in n or "ln" in n or "rs" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    groups = [
        {"params": decay_p, "weight_decay": args.wd},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]
    if args.opt == "sgd":
        try:
            return torch.optim.SGD(groups, lr=args.lr, momentum=0.9, nesterov=True, fused=True)
        except Exception:
            return torch.optim.SGD(groups, lr=args.lr, momentum=0.9, nesterov=True, foreach=True)
    elif args.opt == "adamw":
        try:
            return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99), fused=True)
        except Exception:
            return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99), foreach=True)
    else:
        raise ValueError(f"Unknown opt: {args.opt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["wrn2810", "prn34", "wtiniest"], required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--data-tar", type=str, required=True)
    ap.add_argument("--train-idx", type=str, required=True)
    ap.add_argument("--dev-idx", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--opt", choices=["sgd", "adamw"], default="sgd")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--mix-prob", type=float, default=0.35)
    ap.add_argument("--mix-stop-frac", type=float, default=0.88)
    ap.add_argument("--cutout-len", type=int, default=16)
    ap.add_argument("--cutout-prob", type=float, default=0.8)
    ap.add_argument("--color-prob", type=float, default=0.5)
    ap.add_argument("--affine-prob", type=float, default=0.30)
    ap.add_argument("--ra-extra-prob", type=float, default=0.15)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--drop-path", type=float, default=0.08)
    ap.add_argument("--wt-dims", type=str, default="96,160")
    ap.add_argument("--wt-ffs", type=str, default="96,160")
    ap.add_argument("--wt-depths", type=str, default="3,3")
    ap.add_argument("--gate", choices=["mish", "swiglu"], default="mish")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    print(f"=== Starting Clean 45k Teacher: {args.tag} ({args.arch}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | pretrained=False", flush=True)
    print(f"Args: {vars(args)}", flush=True)

    x_tr_np, y_tr_np, x_dv_np, y_dv_np = load_cifar10_45k_5k(args.data_tar, args.train_idx, args.dev_idx)
    # Compute channel mean/std strictly on train_idx_45k.npy
    x_tr_f = x_tr_np.astype(np.float32) / 255.0
    mean_list = [float(v) for v in x_tr_f.mean(axis=(0, 2, 3))]
    std_list = [float(v) for v in x_tr_f.std(axis=(0, 2, 3))]
    del x_tr_f
    print(f"45k-only mean={np.round(mean_list, 6).tolist()} std={np.round(std_list, 6).tolist()}", flush=True)

    mean_t = torch.tensor(mean_list, device=device, dtype=torch.float32)
    std_t = torch.tensor(std_list, device=device, dtype=torch.float32)
    x_tr_u8 = torch.from_numpy(x_tr_np).to(device, non_blocking=True)
    y_tr_gpu = torch.from_numpy(y_tr_np).to(device, non_blocking=True)
    x_dv_u8 = torch.from_numpy(x_dv_np).to(device, non_blocking=True)

    model = build_model(args).to(device, memory_format=torch.channels_last)
    ema = FastEMA(model, decay=args.ema_decay)
    opt = build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda")
    aug = GPUAugment(
        mean_t,
        std_t,
        device,
        cutout_len=args.cutout_len,
        cutout_prob=args.cutout_prob,
        color_prob=args.color_prob,
        affine_prob=args.affine_prob,
        ra_extra_prob=args.ra_extra_prob,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}", flush=True)

    start_ep = 1
    best_acc1 = -1.0
    best_acc2 = -1.0
    best_acc10 = -1.0
    best_ep = 0
    best_src = "ema"
    best_sd = None
    prev_elapsed = 0.0

    ckpt_latest = os.path.join(args.out_dir, f"{args.tag}_ckpt_latest.pt")
    best_path = os.path.join(args.out_dir, f"{args.tag}_best.pt")

    resume_path = args.resume if args.resume else (ckpt_latest if os.path.exists(ckpt_latest) else "")
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.steps = int(ck.get("ema_steps", 0))
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_acc1 = float(ck.get("best_acc1", -1.0))
        best_acc2 = float(ck.get("best_acc2", -1.0))
        best_acc10 = float(ck.get("best_acc10", -1.0))
        best_ep = int(ck.get("best_ep", 0))
        best_src = ck.get("best_src", "ema")
        prev_elapsed = float(ck.get("elapsed", 0.0))
        if os.path.exists(best_path):
            bck = torch.load(best_path, map_location="cpu", weights_only=False)
            best_sd = bck["state_dict"]
        else:
            best_sd = {k: v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu() for k, v in ema.ema.state_dict().items()}
        print(f"Resumed from {resume_path} at epoch {start_ep}/{args.epochs} (best 1v={best_acc1*100:.2f}%)", flush=True)

    N = x_tr_u8.size(0)
    steps_per_ep = N // args.bs
    total_steps = args.epochs * steps_per_ep
    warmup_steps = args.warmup_epochs * steps_per_ep
    t0 = time.time()

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(N, device=device)
        loss_sum = torch.zeros((), device=device)
        mild = ep > int(args.mix_stop_frac * args.epochs)
        cur_mix_p = 0.0 if mild else args.mix_prob

        for s in range(steps_per_ep):
            gstep = (ep - 1) * steps_per_ep + s
            if gstep < warmup_steps:
                lr = args.lr * (0.02 + 0.98 * (gstep + 1) / max(1, warmup_steps))
            else:
                prog = (gstep - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = perm[s * args.bs : (s + 1) * args.bs]
            xb = aug(x_tr_u8[idx], mild=mild)
            xb, yt = apply_mixup_cutmix(
                xb,
                y_tr_gpu[idx],
                prob=cur_mix_p,
                mixup_alpha=0.4,
                cutmix_alpha=1.0,
                label_smoothing=args.label_smoothing,
            )
            xb = xb.contiguous(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(xb)
                loss = -(yt * F.log_softmax(out.float(), dim=1)).sum(dim=1).mean()
            scaler.scale(loss).backward()
            if args.grad_clip > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            ema.update()
            loss_sum += loss.detach()

        torch.cuda.synchronize()
        ep_sec = time.time() - t_ep
        elapsed = prev_elapsed + (time.time() - t0)

        if ep <= 3:
            print(
                f"[{args.tag}] ep {ep:3d}/{args.epochs} | {ep_sec:.2f}s/ep | est_total={ep_sec*args.epochs/60:.1f}m | loss={loss_sum.item()/steps_per_ep:.4f}",
                flush=True,
            )

        do_eval = (
            ep % args.eval_every == 0
            or ep == args.epochs
            or (ep >= args.epochs - 10 and ep % 2 == 0)
            or ep in (50, 100, 150, 175, 190, 200)
        )
        if do_eval:
            want_10v = ep >= int(0.80 * args.epochs) or ep in (50, 100, 150, 200)
            e1, e2, e10 = quick_eval(ema.ema, x_dv_u8, y_dv_np, mean_t, std_t, bs=256, eval_10v=want_10v)
            r1, r2, r10 = quick_eval(model, x_dv_u8, y_dv_np, mean_t, std_t, bs=256, eval_10v=want_10v)
            if (e1, e2) >= (r1, r2):
                c1, c2, c10, src_name, src_mod = e1, e2, e10, "ema", ema.ema
            else:
                c1, c2, c10, src_name, src_mod = r1, r2, r10, "raw", model

            improved = (c1 > best_acc1) or (c1 == best_acc1 and c2 > best_acc2)
            if improved:
                best_acc1, best_acc2, best_ep, best_src = c1, c2, ep, src_name
                if c10 > 0:
                    best_acc10 = c10
                best_sd = {k: v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu() for k, v in src_mod.state_dict().items()}
                atomic_torch_save(
                    {
                        "arch": args.arch,
                        "tag": args.tag,
                        "pretrained": False,
                        "args": vars(args),
                        "mean": mean_list,
                        "std": std_list,
                        "best_epoch": best_ep,
                        "best_src": best_src,
                        "dev_1v": best_acc1,
                        "dev_2v": best_acc2,
                        "dev_10v": best_acc10,
                        "state_dict": best_sd,
                    },
                    best_path,
                )

            extra_s = f" 10v=({e10*100:.2f}/{r10*100:.2f})" if want_10v else ""
            print(
                f"[{args.tag}] ep {ep:3d}/{args.epochs} ({elapsed/60:.1f}m, {ep_sec:.2f}s/ep) "
                f"lr={opt.param_groups[0]['lr']:.2e} loss={loss_sum.item()/steps_per_ep:.4f} | "
                f"ema=({e1*100:.2f}/{e2*100:.2f}) raw=({r1*100:.2f}/{r2*100:.2f}){extra_s} | "
                f"BEST=({best_acc1*100:.2f}/{best_acc2*100:.2f} @ep{best_ep} {best_src})",
                flush=True,
            )

        if ep % args.ckpt_every == 0 or ep == args.epochs:
            ck_obj = {
                "epoch": ep,
                "model": model.state_dict(),
                "ema": ema.ema.state_dict(),
                "ema_steps": ema.steps,
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "best_acc1": best_acc1,
                "best_acc2": best_acc2,
                "best_acc10": best_acc10,
                "best_ep": best_ep,
                "best_src": best_src,
                "elapsed": elapsed,
            }
            atomic_torch_save(ck_obj, ckpt_latest)
            if ep % 50 == 0:
                ep_path = os.path.join(args.out_dir, f"{args.tag}_ep{ep:03d}.pt")
                atomic_torch_save(
                    {
                        "arch": args.arch,
                        "tag": args.tag,
                        "epoch": ep,
                        "mean": mean_list,
                        "std": std_list,
                        "dev_1v": best_acc1,
                        "state_dict": {k: v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                    },
                    ep_path,
                )
            print(f"[{args.tag}] Saved checkpoint at ep {ep}", flush=True)

    # Restore best model & optionally test clean 45k-only BN refresh
    final_model = build_model(args).to(device, memory_format=torch.channels_last)
    final_model.load_state_dict({k: v.to(device).float() if v.dtype.is_floating_point else v.to(device) for k, v in best_sd.items()})
    final_model.eval()
    f1, f2, f10 = quick_eval(final_model, x_dv_u8, y_dv_np, mean_t, std_t, bs=256, eval_10v=True)
    used_bn_refresh = False

    if has_batchnorm(final_model):
        ref_model = refresh_bn_train_only(final_model, x_tr_u8, mean_t, std_t, bs=256, passes=2)
        rf1, rf2, rf10 = quick_eval(ref_model, x_dv_u8, y_dv_np, mean_t, std_t, bs=256, eval_10v=True)
        print(
            f"[{args.tag}] BN check | orig=({f1*100:.2f}/{f2*100:.2f}/{f10*100:.2f}) vs 45k-BN=({rf1*100:.2f}/{rf2*100:.2f}/{rf10*100:.2f})",
            flush=True,
        )
        if (rf1, rf10) > (f1, f10):
            final_model = ref_model
            f1, f2, f10 = rf1, rf2, rf10
            used_bn_refresh = True
            best_sd = {k: v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu() for k, v in final_model.state_dict().items()}

    # Save final verified best checkpoint
    atomic_torch_save(
        {
            "arch": args.arch,
            "tag": args.tag,
            "pretrained": False,
            "leak_free": True,
            "args": vars(args),
            "mean": mean_list,
            "std": std_list,
            "best_epoch": best_ep,
            "best_src": best_src,
            "used_bn_refresh": used_bn_refresh,
            "dev_1v": f1,
            "dev_2v": f2,
            "dev_10v": f10,
            "state_dict": best_sd,
        },
        best_path,
    )

    # Extract ALL 45,000 train logits (1v, 2v clean+flip, 10v) and ALL 5,000 dev logits (1v, 2v, 10v)
    t_ext = time.time()
    print(f"[{args.tag}] Extracting 1v / 2v / 10v clean logits for 45,000 train + 5,000 dev images...", flush=True)
    tr_1v, tr_2v, tr_10v = extract_logits(final_model, x_tr_u8, mean_t, std_t, bs=256, compute_10v=True)
    dv_1v, dv_2v, dv_10v = extract_logits(final_model, x_dv_u8, mean_t, std_t, bs=256, compute_10v=True)

    tr_acc1 = float((tr_1v.argmax(1) == y_tr_np).mean())
    tr_acc2 = float((tr_2v.argmax(1) == y_tr_np).mean())
    tr_acc10 = float((tr_10v.argmax(1) == y_tr_np).mean())
    dv_acc1 = float((dv_1v.argmax(1) == y_dv_np).mean())
    dv_acc2 = float((dv_2v.argmax(1) == y_dv_np).mean())
    dv_acc10 = float((dv_10v.argmax(1) == y_dv_np).mean())

    # Save FP16 logits (~900 KB each for 45k)
    np.save(os.path.join(args.out_dir, f"{args.tag}_train_fp16.npy"), tr_2v.astype(np.float16))
    np.save(os.path.join(args.out_dir, f"{args.tag}_train_1v_fp16.npy"), tr_1v.astype(np.float16))
    np.save(os.path.join(args.out_dir, f"{args.tag}_train_10v_fp16.npy"), tr_10v.astype(np.float16))
    np.save(os.path.join(args.out_dir, f"{args.tag}_dev_1v_fp16.npy"), dv_1v.astype(np.float16))
    np.save(os.path.join(args.out_dir, f"{args.tag}_dev_2v_fp16.npy"), dv_2v.astype(np.float16))
    np.save(os.path.join(args.out_dir, f"{args.tag}_dev_10v_fp16.npy"), dv_10v.astype(np.float16))

    # Verify FP16 round-trip accuracy
    dv_acc1_f16 = float((dv_1v.astype(np.float16).argmax(1) == y_dv_np).mean())
    dv_acc2_f16 = float((dv_2v.astype(np.float16).argmax(1) == y_dv_np).mean())
    dv_acc10_f16 = float((dv_10v.astype(np.float16).argmax(1) == y_dv_np).mean())

    total_sec = prev_elapsed + (time.time() - t0)
    metrics = {
        "tag": args.tag,
        "arch": args.arch,
        "pretrained": False,
        "leak_free": True,
        "params": n_params,
        "epochs": args.epochs,
        "best_epoch": best_ep,
        "best_src": best_src,
        "used_bn_refresh": used_bn_refresh,
        "mean_45k": [round(v, 6) for v in mean_list],
        "std_45k": [round(v, 6) for v in std_list],
        "train_acc_1v": round(tr_acc1, 6),
        "train_acc_2v": round(tr_acc2, 6),
        "train_acc_10v": round(tr_acc10, 6),
        "dev_acc_1v": round(dv_acc1, 6),
        "dev_acc_2v": round(dv_acc2, 6),
        "dev_acc_10v": round(dv_acc10, 6),
        "dev_acc_1v_fp16": round(dv_acc1_f16, 6),
        "dev_acc_2v_fp16": round(dv_acc2_f16, 6),
        "dev_acc_10v_fp16": round(dv_acc10_f16, 6),
        "train_2v_logit_std": round(float(tr_2v.std()), 4),
        "dev_1v_logit_std": round(float(dv_1v.std()), 4),
        "extract_seconds": round(time.time() - t_ext, 2),
        "total_seconds": round(total_sec, 2),
        "data_sha256": {
            "cifar10_train_only.tar.gz": sha256_file(args.data_tar),
            "train_idx_45k.npy": sha256_file(args.train_idx),
            "dev_idx_5k.npy": sha256_file(args.dev_idx),
        },
        "args": vars(args),
    }
    with open(os.path.join(args.out_dir, f"{args.tag}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n=== DONE TEACHER ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
