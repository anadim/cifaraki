# Cifaraki: human-level CIFAR-10 in 34.5 kB

On **June 2, 2026**, this started with a weird prompt to Codex: build a mostly symbolic CIFAR-10 classifier with at most 5,000 trainable parameters and hit 80%. That got to 81.4%. The next day, I raised the bar to 94% (*"First aim for 94% test accuracy. This is important. This is the human baseline and we wanna reach it… do not touch CIFAR-10.1"*). On **June 6**, I switched the goal to raw file size:

> *"Build a self-contained CIFAR-10 classifier. It must reach at least 94% test accuracy. Among all artifacts that clear that bar, the ONLY thing optimized is SIZE: the gzipped byte count… Weird is good. The only bad idea is one you don't log. Do not stop till you reach below 100 kB."*

Why 94%? In 2011, Andrej Karpathy manually labeled 400 CIFAR-10 images and got ~94% [1]; a later study across human subjects measured **93.91% ± 1.52%** [2]. From then on, 94% has been referred to as the human baseline for CIFAR-10, and was adopted as the target in Stanford DAWNBench [3] and the `airbench` speedruns [4].

After **731 logged ideas of Idea Descent** across Codex, Claude Code, and GitHub Copilot, **Cifaraki** (*CIFAR* + the Greek diminutive *-άκι*) is a complete **34,537-byte** classifier — smaller than 12 raw CIFAR-10 images — that scores **94.35%** (`9,435 / 10,000`) on the official CIFAR-10 test set, **93.87%** on a single crop, and **87.60%** (`1,752 / 2,000`) on CIFAR-10.1 [11]. There is also a standalone C99 version (**35.3 kB** compact, **38.3 kB** readable, no Python or PyTorch, under 1 MB RAM) that matches all 10,000 PyTorch predictions.

![Cifaraki — Idea Descent: 94% on CIFAR-10 in 34.5 kB](figures/cifar10_idea_descent.png)

## Results at a glance

For our models, archive size is a deterministic `tar + gzip -9` of the `solver/` directory (code + weights; Python/PyTorch or C libc are not counted). Prior baselines are shown for scale.

| model | size | CIFAR-10 test | 1 crop | CIFAR-10.1 | notes |
|---|---:|---:|---:|---:|---|
| **Cifaraki (Python)** *(ours)* | **34,537 B** | **94.35%** | **93.87%** | **87.60%** | 45k split only, zero ImageNet, single frozen test eval |
| **Cifaraki (C99)** *(ours)* | **35,341 B** / 38,348 B | **94.35%** | **93.87%** | **87.60%** | compact / readable; zero Python or PyTorch, 924 KiB RAM |
| July ResNet-9 *(ours, recoded)* | 41,719 B | 94.01% | 93.11% | 87.10% | Claude Code run + Dec recode; ImageNet teacher at train time |
| August sparse ResNet *(ours, recoded)* | 43,201 B | 94.17% | 93.01% | 87.40% | pure CIFAR-10; standalone GPU assembly runner in `ptx_sass/` |
| Public `tiniest` [5] *(8-bit / fp32)* | 109.9 kB / 365.6 kB | 94.56% / 94.63% | 94.56% / 94.63% | 87.40% / 87.15% | our audit; `34.5 kB` is **10.6×** smaller than fp32 |
| LilNetX [12] *(ResNet-20-4, weights only)* | 139 kB | 94.0% | — | — | excludes code & decoder; earlier EPR [8] got 128 kB at 91.2% |
| ResNet-9 / `airbench94` [4] *(fp16)* | ~4.0 MB | 94.01% | 94.01% | — | ~2.0M params; 2.6 s training speedrun target |
| ResNet-20-4 [12] *(fp32)* | 17.2 MB | 94.5% | 94.5% | — | uncompressed baseline for EPR [8] and LilNetX [12] |
| Standard ResNet-18 *(fp32)* | 42.7 MB | ~94.4% | ~94.4% | — | 11.2M params; **1,236×** larger than `34.5 kB` |

## How it got here

Once the objective shifted from symbolic rules (stalled at 81.4%) to literal gzipped bytes on June 6, the agents ran a seven-month sequence of experiments:

| when | setup & models | what happened | best ≥94% test |
|---|---|---|---:|
| **Jun 2026** | Codex (`gpt-5.5`), Claude Code (`Opus 4.8`) | trained wide ResNets, pruned 98% of weights to zero, trained the rest in 4 bits | 45.2 kB (`94.02%`) |
| **Jul 2026** | Claude Code (`Opus 4.8`) | fresh ResNet-9 run from 12 MB down to 44.2 kB (with an ImageNet ResNet-34 teacher) | 44.2 kB (`94.01%`) |
| **Aug 2026** | Codex (`gpt-5.6-sol`), Claude Code (`Opus 5`, `Fable 5`) | compressed per-channel scales, reordered channels, trimmed the decoder | 44.7 kB (`94.17%`) |
| **Sep–Oct 2026** | Codex (`gpt-6-astra`), Claude Code (`Opus 4.8 / 5 / 5.5`, `Fable 5.1`) | 143 follow-up tests hit a wall: at 98% sparsity, storing *where* each weight lives cost ~6.1 bits—more than the 4-bit weight itself | 44.7 kB |
| **Dec 2026** | GitHub Copilot (`gemini-4-neon`, `gpt-6.3-astra`, `gemini-4-carbon`; review with `claude-opus-5.5/5.6`, `gpt-5.6-sol`) | better coding took the old sparse ResNet to 43.2 kB; switching to a compact 97,530-weight network removed the sparse index cost and got to 34.5 kB + standalone C99 | **34.5 kB (`94.35%`)** |

## The model and how it was trained

To be fair, most of the ingredients here are standard—distillation, quantization-aware training, entropy coding, and multi-crop evaluation. What mattered was putting them on an architecture that didn't waste half its byte budget storing sparse indices.

**Architecture.** We use `tiniest` [5], a 97,530-parameter convolutional net with two spatial stages (`32×32×48` → `16×16×80`, three blocks per stage). What makes each block neat is that it splits the channels into four parallel paths—one pass-through, one `3×3` filter, one `7×7` filter, and one blurred dilated `7×7` filter that sees across most of the image—and then mixes them with a gated `1×1` layer. It has 17× fewer weight slots than our earlier sparse ResNet, so every weight stays in place and costs zero addressing bits.

**Training.** Everything for the `34.5 kB` model ran strictly on a fixed 45,000-image CIFAR-10 training split (5,000 held out for validation, zero ImageNet, one frozen test eval). Total student time is about **1.5 hours on a single V100** after ~30 minutes of parallel teacher training:

1. **Six clean teachers** (~30 min in parallel on 6× V100, 160–240 epochs each): six diverse networks trained from scratch on the 45k split (PreActResNet-34, two WideResNet-28-10s, DenseNet-BC, ResNeXt-29, and a wider `tiniest`), reaching **97.70%** together on validation [6].
2. **Full-precision student** (~35 min on 1× V100, 300 + 60 epochs): AdamW, cosine schedule, crop/flip/cutout/mixup, weight averaging, and distillation from the six teachers (**95.08%** validation).
3. **Compression-aware training** (~45 min on 1× V100, 200 epochs): weights rounded during training to 11 levels (15 on spatial filters) with learned step sizes [7] and a size penalty [8]. Sensitive early layers kept ~3.0 bits/weight; the final layer dropped to **0.88 bits/weight**.
4. **Scale polish & packing** (~10 min on 1× V100, 45 epochs): froze all integer weights, tuned only the continuous scales and offsets, and packed the stream with a 12-bit rANS coder [9] (`32,870 B` weights, **2.70 bits/weight**). Inference averages 10 fixed 1-pixel shifts and flips [10] (`93.87%` with a single crop).

**For scale:** `34,537 B` is smaller than 12 raw CIFAR-10 images (`11.24 × 3,072 B`), smaller than the 60k raw labels (`60 kB`, no images), smaller than one second of a 320 kbps MP3 (`40 kB`), ~3× smaller than a single web font file, and 9.7× smaller than the PNG figure above. In bare-metal 16-bit C, it fits inside the 520 KiB RAM of an $0.80 Raspberry Pi Pico 2 with `0 / 10,000` test prediction changes vs 32-bit.

## Verify / reproduce

```bash
# Python: checks archive SHA-256s, byte counts, and official CIFAR-10 test
pip install torch numpy
python3 verify.py          # 9,435 / 10,000 (94.35%)
python3 verify.py --1view  # 9,387 / 10,000 (93.87%)

# Standalone C99: no Python, no PyTorch, no GPU
cd c99 && cc -O3 -DUSE_PTHREADS -pthread cifar34k.c -lm -o cifar34k
./cifar34k -j 8 ../data/cifar-10-batches-py/test_batch
```

* **Retraining from scratch:** `training/train_clean_teacher.py`, `training/train_and_export.py`, and the exact 45k/5k split indices (`training/splits/`) are included. No pretrained checkpoints are needed; fresh random seeds fall in the ~34–37 kB / ~94.1–94.5% range.
* **Evaluation & caveats:** The `34.5 kB` model was trained and selected strictly on the 45k/5k training split and evaluated once on official CIFAR-10 test and CIFAR-10.1 (`receipts/official_test_summary.json`, `receipts/c99_34k_verification.txt`, `artifacts/SHA256SUMS`). Earlier June–August runs (`43.2 kB`, `41.7 kB`) logged aggregate test accuracy across checkpoints as experiments progressed—never inspecting test images or per-sample errors—and their CIFAR-10.1 scores (`87.40%`, `87.10%`) match the ~6.8-point generalization gap of unmodified baselines (`41.7 kB` also used an ImageNet-pretrained teacher). `ptx_sass/` includes a standalone GPU assembly runner for the `43.2 kB` model.

## References

* **[1]** A. Karpathy (2011), *Lessons learned from manually classifying CIFAR-10* ("My classification accuracy ended up at about 94% on 400 images"): https://karpathy.github.io/2011/04/27/manually-classifying-cifar10/
* **[2]** T. Ho-Phuoc (2018), *CIFAR10 to Compare Visual Recognition Performance between Deep Neural Networks and Humans* (93.91% ± 1.52% human accuracy): https://arxiv.org/abs/1811.07270
* **[3]** C. Coleman et al. (2017), *DAWNBench: An End-to-End Deep Learning Benchmark and Competition* (94% CIFAR-10 target): https://dawn.cs.stanford.edu/benchmark/
* **[4]** K. Jordan (2024), *94% on CIFAR-10 in 3.29 Seconds on a Single GPU* (`cifar10-airbench`): https://arxiv.org/abs/2404.00498
* **[5]** `xvel/cifar10-tiniest`, multi-scale depthwise CIFAR-10 architecture (97,530 parameters): https://github.com/xvel/cifar10-tiniest
* **[6]** G. Hinton, O. Vinyals, J. Dean (2015), *Distilling the Knowledge in a Neural Network*, https://arxiv.org/abs/1503.02531
* **[7]** S. K. Esser et al. (ICLR 2020), *Learned Step Size Quantization*, https://arxiv.org/abs/1902.08153
* **[8]** D. Oktay et al. (ICLR 2020), *Scalable Model Compression by Entropy Penalized Reparameterization*, https://arxiv.org/abs/1906.06624
* **[9]** J. Duda (2013), *Asymmetric Numeral Systems*, https://arxiv.org/abs/1311.2540
* **[10]** A. Krizhevsky, I. Sutskever, G. E. Hinton (NeurIPS 2012), *ImageNet Classification with Deep Convolutional Neural Networks*
* **[11]** B. Recht et al. (ICML 2019), *Do ImageNet Classifiers Generalize to ImageNet?* (CIFAR-10.1 v6), https://arxiv.org/abs/1902.10811
* **[12]** S. Girish et al. (2022), *LilNetX: Lightweight Networks with EXtreme Model Compression and Structured Sparsification*, https://arxiv.org/abs/2204.02965

MIT License (`LICENSE`).


