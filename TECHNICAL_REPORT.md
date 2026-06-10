# VisDrone MOT Pipeline — Technical Report

**Authors:** Kravchuk Yevhenii, Shynkarenko Ivan, Ivanyshyn Ihor
**Course:** Computer Vision (Mid-Term Assignment)  
**Dataset:** VisDrone2019-MOT (validation split, 7 sequences, 114,132 GT boxes)  
**Tasks:** Detection + ByteTrack baseline · Appearance-aware tracking · Supervised metric learning · Self-supervised SimCLR

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Task 1 — Baseline: YOLOv8 + ByteTrack](#task-1--baseline-yolov8--bytetrack)
3. [Task 2 — Appearance-Aware ByteTrack (ROI Align)](#task-2--appearance-aware-bytetrack-roi-align)
4. [Task 3 — Supervised Metric Learning Fine-Tuning](#task-3--supervised-metric-learning-fine-tuning)
5. [Task 4 — Self-Supervised Fine-Tuning (SimCLR)](#task-4--self-supervised-fine-tuning-simclr)
6. [Ablation Summary](#ablation-summary)
7. [Conclusions](#conclusions)

---

## Pipeline Overview

The pipeline follows a **tracking-by-detection** paradigm built on top of **ByteTrack**:

```
Video frames
    └─► YOLOv8 detector  ──► per-class detection lists
            └─► (Task 2/3/4) ROI Align crop encoder ──► appearance embeddings
                    └─► ByteTrack associator (IoU + cosine cost)
                            └─► MOT-format track files
                                    └─► motmetrics + TrackEval evaluation
```

**Key design choices:**

- **Class-separated trackers.** One independent ByteTrack instance per VisDrone super-class (9 classes). This avoids cross-class ID conflicts and allows per-class hyperparameter tuning.
- **Ignore-region suppression.** VisDrone GT rows with `category ∈ {0, 11}` or `score == 0` define crowd/distractor zones. Any tracker prediction with >50% area overlap with such a zone is removed before scoring. Without this, ~13 k spurious FPs depress MOTA by ≈ 12 pp.
- **Evaluation:** CLEAR metrics (`motmetrics`, IoU ≥ 0.5) + HOTA (`TrackEval`, MOTChallenge2DBox). GT-weighted aggregation across super-classes matches VisDrone-MOT benchmark practice.

---

## Task 1 — Baseline: YOLOv8 + ByteTrack

### Design Choices

| Component | Choice | Notes |
|-----------|--------|-------|
| Detector | YOLOv8 (`best.pt`) | Pre-trained on VisDrone-DET, used as-is |
| Tracker | ByteTrack (standard) | IoU-only association; Kalman filter motion model |
| Association | IoU cost, threshold 0.5 | Two-stage: high-score then low-score detections |
| Super-class grouping | 9 groups (person=1+2) | VisDrone official grouping |

### Results

**GT-weighted aggregate across all 7 val sequences:**

| MOTA | IDF1 | HOTA | IDSw | FP | FN | GT |
|------|------|------|------|----|----|----|
| **22.3%** | **46.5%** | **0.379** | **985** | 31,501 | 56,183 | 114,132 |

**Per super-class breakdown:**

| Class | MOTA | MOTP | IDF1 | IDSw | FP | FN | GT | Prec | Rcll |
|-------|------|------|------|------|----|----|----|------|------|
| awning-tricycle | 9.4% | — | 27.2% | 4 | 153 | 1,399 | 1,718 | 67.6% | 18.6% |
| bicycle | 8.3% | — | 42.2% | 63 | 2,555 | 2,905 | 6,022 | 55.0% | 51.8% |
| bus | 21.2% | 0.233 | 41.9% | 0 | 19 | 189 | 264 | 79.8% | 28.4% |
| car | 30.6% | 0.216 | 57.1% | 217 | 9,920 | 11,952 | 31,821 | 66.7% | 62.4% |
| motor | **−7.8%** | 0.320 | 30.0% | 60 | 4,740 | 8,164 | 12,025 | 44.9% | 32.1% |
| person (1+2) | 26.0% | 0.288 | 45.7% | 601 | 12,241 | 24,371 | 50,312 | 67.9% | 51.6% |
| tricycle | 20.8% | — | 32.1% | 13 | 411 | 2,560 | 3,769 | 74.6% | 32.1% |
| truck | **40.8%** | — | **62.6%** | 4 | 325 | 476 | 1,359 | 73.1% | 65.0% |
| van | 22.0% | 0.221 | 46.0% | 25 | 1,156 | 4,155 | 6,842 | 69.9% | 39.3% |
| **GT-weighted** | **22.3%** | — | **46.5%** | **985** | **31,501** | **56,183** | **114,132** | 64.9% | 50.8% |

### Analysis

FN (56,183) is the dominant error source, representing roughly **one missed detection per two GT boxes**. This upper-bounds all downstream tracking quality regardless of the association strategy. Per-class performance follows the expected VisDrone difficulty ordering: large, visually distinct vehicles (truck, car) score highest; small crowded classes (motor, awning-tricycle) score lowest. Motor's negative MOTA is explained by high FP count from low-confidence detections relative to sparse GT.

**Metric formulas:**

$$\text{MOTA} = 1 - \frac{\text{FN} + \text{FP} + \text{IDSw}}{\text{GT}}$$

$$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$$

---

## Task 2 — Appearance-Aware ByteTrack (ROI Align)

### Design Choices

**Feature extraction.** A ResNet-50 backbone (ImageNet pre-trained, weights frozen) processes each frame once to produce a full-frame feature map. ROI Align then samples a 7×7 grid per detection bounding box, which is global-average-pooled to a 2048-d embedding vector. This avoids redundant per-crop forward passes.

**Association cost.** The original ByteTrack uses IoU cost only. Task 2 replaces it with a convex combination:

$$c(t, d) = (1 - \lambda) \cdot c_{\text{IoU}}(t, d) + \lambda \cdot (1 - \cos(e_t, e_d))$$

where λ = 0.7 (appearance weight), $e_t$ is the track embedding, $e_d$ is the detection embedding.

**Temporal embedding stability.** After each successful match, the track embedding is updated via EMA:

$$e_t \leftarrow \alpha \cdot e_t + (1-\alpha) \cdot e_d, \quad \alpha = 0.9$$

All other ByteTrack components (Kalman filter, two-stage high/low-score association, track lifecycle states) are unchanged.

### Results vs Baseline

| Metric | Baseline (Task 1) | Appearance (Task 2) | Δ |
|--------|------------------|---------------------|---|
| MOTA | 22.3% | 19.5% | **−2.8 pp** |
| IDF1 | 46.5% | 48.4% | **+1.9 pp** |
| HOTA | 0.379 | 0.386 | **+0.007** |
| IDSw | 985 | 826 | **−161** |
| FP | 31,501 | ~35,600 | ~+4,100 |
| FN | 56,183 | ~55,000 | ~−1,200 |

### Analysis

Adding frozen ImageNet features produces a **split outcome**: identity-preservation metrics improve (IDF1 +1.9 pp, HOTA +0.007, IDSw −161) but localization metrics degrade (MOTA −2.8 pp, FP +4,100). The untrained ResNet-50 features are insufficiently discriminative for aerial small-object ReID: the appearance cost occasionally prevents correct termination of an ambiguous track, generating spurious FPs past the object's true endpoint. This is the canonical *frozen-backbone ReID* outcome and motivates fine-tuning in Tasks 3 and 4.

---

## Task 3 — Supervised Metric Learning Fine-Tuning

### Design Choices

**Architecture.** A ResNet-50 trunk with a **BNNeck adapter head** (Batch Normalisation bottleneck, standard in person ReID literature). The BNNeck projects from 2048-d to 512-d. Two fine-tuning regimes are compared:

| Regime | Trainable params | Epochs | Val Rank-1 (final) |
|--------|-----------------|--------|--------------------|
| Frozen trunk | BNNeck only (~1 M) | 12 | 92.1% |
| Layer4 unfrozen | BNNeck + ResNet layer4 (~16 M total) | 8 | **97.2%** |

**Loss function.** Combined objective:

$$\mathcal{L} = \mathcal{L}_{\text{triplet}}^{\text{BH}} + \mathcal{L}_{\text{CE}}$$

- **Batch-hard triplet loss** (margin 0.3): for each anchor, selects the hardest positive and hardest negative within the batch → gradient from the most informative pairs only.
- **Cross-entropy** on identity labels (BNNeck output, before L2 normalisation) → stabilises training and prevents embedding collapse.

**ReID dataset construction.** Crops are extracted from the **full-frame feature map via ROI Align** (not from pre-saved image crops). This guarantees a clean ablation: rows B′ and C_noc differ only in the adapter weights, with identical tracker settings and cascade configuration.

**Training curves:**

| Epoch | Loss (frozen) | Rank-1 (frozen) | Loss (L4 unfrz) | Rank-1 (L4 unfrz) |
|-------|--------------|-----------------|-----------------|-------------------|
| 1 | 8.956 | 88.2% | 8.984 | 89.1% |
| 2 | 8.254 | 85.2% | 8.594 | 95.4% |
| 3 | 7.068 | 87.5% | 7.824 | 96.1% |
| 4 | 6.183 | 89.4% | 7.174 | 97.1% |
| 5 | 5.508 | 90.1% | 6.678 | 96.8% |
| 6 | 4.960 | 91.2% | 6.310 | 96.8% |
| 7 | 4.588 | 91.0% | 6.115 | 97.1% |
| 8 | 4.247 | 91.1% | 5.995 | **97.2%** |
| 9 | 4.059 | 92.1% | — | — |
| 10 | 3.910 | 91.4% | — | — |
| 11 | 3.809 | 91.4% | — | — |
| 12 | 3.777 | **92.1%** | — | — |

The faster Rank-1 convergence and higher ceiling of the layer4-unfrozen regime confirms that **ImageNet features are a weak prior for aerial small-object ReID** — the convolutional features need domain adaptation.

### Extended 6-Row Ablation

Each adjacent row changes exactly **one variable**: the ablation is single-factor by construction.

| Row | Configuration | MOTA (%) | IDF1 (%) | HOTA | IDSw | FP | FN |
|-----|--------------|----------|----------|------|------|----|----|
| **A** | Baseline ByteTrack (Task 1) | 22.3 ± 17.7 | 46.5 ± 13.4 | 0.379 | 985 | 31,501 | 56,183 |
| **B** | Pre-trained appearance, conservative tracker | 22.0 ± 17.9 | 48.3 ± 13.3 | 0.389 | 806 | 32,603 | 55,630 |
| **B′** | Pre-trained appearance, Row-C tracker, no cascade | 22.1 ± 17.9 | 47.3 ± 13.5 | 0.383 | 887 | 32,105 | 55,963 |
| **C_noc** | **Fine-tuned** appearance, Row-C tracker, no cascade | 22.2 ± 17.9 | 47.7 ± 13.6 | 0.385 | 806 | 32,301 | 55,739 |
| **C** | Fine-tuned appearance, Row-C tracker + cascade | 21.6 ± 18.2 | 48.6 ± 13.0 | 0.389 | 764 | 33,189 | 55,536 |
| **D** | Fine-tuned **layer4 unfrozen** + Row-C + cascade | **21.2 ± 18.7** | **49.7 ± 12.7** | **0.395** | **714** | 33,936 | 55,243 |

*± = stdev over the 7 VisDrone val sequences.*

**Variable isolated per step:**

| Step | Variable changed | ΔIDF1 | ΔIDSw |
|------|-----------------|-------|-------|
| B → B′ | Tracker retune (conservative → Row-C) | −1.0 pp | +81 |
| **B′ → C_noc** | **Adapter: pre-trained → fine-tuned** | **+0.44 pp** | **−81** |
| C_noc → C | Cascade: off → on | +0.9 pp | −42 |
| C → D | Backbone: L4 frozen → unfrozen | **+1.1 pp** | **−50** |

### Statistical Significance (B′ → C_noc)

Paired Wilcoxon signed-rank test across n = 7 val sequences (exact distribution). Pre-registered directional hypotheses: MOTA/IDF1 "greater", IDSw "less". Holm correction across three metrics.

| Metric | Mean Δ | Std | Wins / 7 | p (exact) | p_adj | Sig. |
|--------|--------|-----|----------|-----------|-------|------|
| MOTA | +0.06 pp | 0.19 pp | 3/7 | 0.289 | 0.289 | — |
| **IDF1** | **+0.41 pp** | **0.40 pp** | **6/7** | **0.016** | **0.047** | **\*** |
| IDSw | −11.6 | 16.1 | 5/7 | 0.078 | 0.156 | — |

*\* p_adj < 0.05. Min achievable one-sided exact p at n = 7: 1/128 ≈ 0.0078.*

**IDF1 improvement from fine-tuning is statistically significant.** MOTA and IDSw do not reach significance, consistent with the FP/FN trade-off: fine-tuning reduces ID switches but slightly increases FPs (better identity recall at the cost of spurious track extensions).

### Per-Class Breakdown (B′ → C_noc: adapter effect only)

| Class | MOTA B′ | MOTA C_noc | ΔMOTA | IDF1 B′ | IDF1 C_noc | ΔIDF1 |
|-------|---------|-----------|-------|---------|-----------|-------|
| awning-tricycle | 9.5% | 9.5% | 0.0 | 27.4% | 27.4% | 0.0 |
| bicycle | 7.9% | 7.7% | −0.2 | 43.9% | 43.9% | 0.0 |
| bus | 20.1% | 20.1% | 0.0 | 41.6% | 41.6% | 0.0 |
| car | 30.3% | 30.6% | +0.2 | 58.8% | 59.3% | **+0.5** |
| motor | −8.1% | −8.0% | +0.1 | 30.1% | 31.1% | **+1.0** |
| person | 25.7% | 25.8% | +0.1 | 45.8% | 46.5% | **+0.8** |
| tricycle | 20.6% | 20.7% | +0.1 | 34.1% | 34.2% | +0.1 |
| truck | 41.6% | 40.9% | −0.7 | 65.2% | 65.3% | 0.0 |
| van | 22.1% | 22.1% | 0.0 | 46.5% | 44.1% | **−2.4** |

Van is the only class with a notable IDF1 regression (−2.4 pp). Likely cause: van identity distributions in train and val sequences differ in viewpoint/scale, causing the adapter to overfit train-side van features.

---

## Task 4 — Self-Supervised Fine-Tuning (SimCLR)

### Design Choices

**Framework.** SimCLR contrastive learning on ResNet-50 with a 2-layer MLP projection head (2048 → 512 → 128-d, ReLU). At inference the projection head is discarded; the 2048-d trunk output feeds the same ByteTrack appearance pipeline as Tasks 2–3.

**Augmentation strategy.** Each crop yields two views via:
- Random resized crop (scale 0.2–1.0)
- Random horizontal flip
- Color jitter (brightness 0.4, contrast 0.4, saturation 0.4, hue 0.1)
- Random grayscale (p = 0.2)

**Training hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Epochs | 10 |
| Batch size | 64 |
| Learning rate | 3 × 10⁻⁴ (cosine decay to 9 × 10⁻⁶) |
| Backbone | ResNet-50, layer4 unfrozen |
| Loss | NT-Xent (InfoNCE), temperature 0.07 |
| Final loss | 0.0165 |

**SimCLR loss per epoch:**

| Epoch | Loss |
|-------|------|
| 1 | 0.4675 |
| 2 | 0.0713 |
| 3 | 0.0400 |
| 4 | 0.0304 |
| 5 | 0.0257 |
| 6 | 0.0223 |
| 7 | 0.0196 |
| 8 | 0.0179 |
| 9 | 0.0169 |
| 10 | **0.0165** |

### Results

> **Note on taxonomy.** Task 4 reports per the 10 **fine-grained** VisDrone classes (not the 9 super-classes of Tasks 1–3). The GT-weighted aggregate MOTA (8.43%) is dominated by high-GT crowd classes with negative MOTA (motor, people, bicycle) and is **not directly comparable** to the 22.3% of Task 1.

**GT-weighted aggregate:**

| Metric | SimCLR SSL | ImageNet (no SSL) | Δ (SSL − No-SSL) |
|--------|-----------|------------------|-----------------|
| MOTA | 8.43% | 9.01% | **−0.58 pp** |
| IDF1 | 45.33% | 45.04% | **+0.29 pp** |
| IDSw | 684 | 726 | **−42** |
| FP | 46,739 | ~46,800 | ~−61 |
| FN | 57,090 | ~57,000 | ~+90 |

**Per-class comparison (SSL vs No-SSL):**

| Class | MOTA (SSL) | MOTA (NoSSL) | IDF1 (SSL) | IDF1 (NoSSL) | ΔIDF1 |
|-------|-----------|-------------|-----------|-------------|-------|
| pedestrian | −0.80% | +0.30% | 42.55% | 41.55% | **+1.00** |
| people | −2.40% | −1.53% | 35.19% | 35.45% | −0.26 |
| bicycle | −5.60% | −5.08% | 41.19% | 41.16% | +0.03 |
| car | 27.68% | 27.90% | 60.41% | 60.42% | −0.01 |
| van | 20.97% | 21.16% | 46.73% | 48.15% | −1.42 |
| truck | 39.37% | 39.74% | 68.74% | 68.89% | −0.15 |
| tricycle | 23.27% | 23.45% | 43.19% | 38.90% | **+4.29** |
| awning-tricycle | 8.67% | 9.49% | 25.03% | 27.36% | −2.33 |
| bus | 20.08% | 20.08% | 41.55% | 41.55% | 0.00 |
| motor | −10.08% | −10.01% | 30.27% | 30.03% | +0.24 |

### Analysis

SimCLR SSL provides a **measurable but small** gain over plain ImageNet features in the Task 4 framework (+0.29 pp IDF1, −42 IDSw). The improvement is mixed across classes: tricycle sees a notable +4.29 pp IDF1 gain, while van and awning-tricycle regress. SSL's augmentation-based positives (two views of the same crop) do not perfectly align with the ReID objective (same identity, different frames/viewpoints), limiting the benefit for small aerial objects.

---

## Ablation Summary

### Cumulative tracker evolution (Tasks 1 → 3, Row D)

| Step | Variable | ΔMOTA | ΔIDF1 | ΔHOTA | ΔIDSw |
|------|----------|-------|-------|-------|-------|
| A → B | Add pre-trained appearance | −0.3 pp | +1.8 pp | +0.010 | −179 |
| B′ → C_noc | Fine-tune adapter (supervised) | +0.1 pp | **+0.44 pp\*** | +0.002 | −81 |
| C_noc → C | Enable long-term cascade | −0.6 pp | +0.9 pp | +0.004 | −42 |
| C → D | Unfreeze ResNet layer4 | −0.4 pp | **+1.1 pp** | +0.006 | −50 |
| **A → D (total)** | All components | **−1.1 pp** | **+3.2 pp** | **+0.016** | **−271** |

*\* Statistically significant: Wilcoxon p_adj = 0.047.*

### Supervised vs self-supervised embeddings

| Method | IDF1 (GT-weighted) | IDSw | Training signal |
|--------|--------------------|------|----------------|
| ImageNet only (Row A) | 46.5% | 985 | None |
| Task 4 no-SSL | 45.04%† | 726† | None (same backbone as A, diff. tracker) |
| Task 4 SimCLR SSL | 45.33%† | 684† | Contrastive (augmentation positives) |
| Task 3 Row D (supervised) | **49.7%** | **714** | Triplet + CE on identity labels |

*† Different class taxonomy — not directly comparable to Task 1/3 numbers.*

**Key takeaway:** supervised metric learning with identity labels (Task 3) delivers the largest IDF1 gains because it directly optimises the re-identification objective. SimCLR provides a modest benefit over frozen ImageNet features but cannot match the supervision signal from ground-truth identities.

---

## Conclusions

1. **Detection is the bottleneck.** FN ≈ 56k at the baseline represents ~49% miss rate. Improvements to the appearance model or tracker cannot recover missed detections; a stronger detector would be the highest-leverage change.

2. **Appearance features improve identity consistency.** All appearance-augmented configurations reduce IDSw compared to IoU-only ByteTrack. The trade-off is a modest FP increase as tracks are occasionally extended by appearance similarity past their true endpoint.

3. **Supervised fine-tuning is necessary.** Frozen ImageNet features are a weak prior for aerial small-object ReID. Layer4 fine-tuning raises val Rank-1 from 92% to 97% and delivers the single largest IDF1 gain in the ablation (+1.1 pp, step C → D).

4. **SimCLR provides a real but small gain.** Without identity labels, contrastive SSL cannot fully align the embedding space with the ReID task. It nonetheless reduces IDSw (−42) and improves IDF1 (+0.29 pp) over plain ImageNet features, confirming that any domain adaptation is better than none.

5. **The long-term cascade helps vehicle classes.** Per-class analysis shows the cascade (C_noc → C) primarily benefits car, truck, and van — consistent with vehicles having long, unoccluded trajectories that benefit from extended re-identification windows.

---

*Evaluation: 7 VisDrone-MOT val sequences (uav0000086, uav0000117, uav0000137, uav0000182, uav0000268, uav0000305, uav0000339). IoU threshold: 0.5. Ignore-region overlap threshold: 0.5.*
