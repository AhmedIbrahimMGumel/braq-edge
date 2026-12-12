# Pre-registration: seed-level replication, stronger baselines and a confirmation dataset

**Status:** DRAFT. Complete the fields marked `[...]`, commit this file, and tag the commit (`prereg-v1`) **before** running any experiment below.
Date committed: `[2026-12-12]`  Commit hash: `[...]`

## 0. What is already known (disclosure)
* All ShuffleNetV2-0.5x configurations are frozen (hashes in `evidence/data/frozen_test_registry.json`). Their single-seed official-test results (training seed 0) are known to the authors.
* The frozen test was not blind: earlier project phases saw official-test results of related models (see `data_protocol/dataset_usage_policy.json` in the evidence bundle).
* MobileNetV3-small has never been evaluated on the official test set.

## 1. Questions
* **Q1 (seed noise).** Are the reported ShuffleNetV2 differences larger than fine-tuning-seed variability?
* **Q2 (stronger baselines).** Does joint allocation beat (a) a published-style dense mixed-precision method (HAWQ-V3-style) and (b) uniform 3-bit and 5-bit weights?
* **Q3 (confirmation).** Do the conclusions hold on a second dataset that was not used to design the method?

## 2. Design
| Item | Specification |
|---|---|
| Frozen configurations | ShuffleNetV2-0.5x: methods A and D at 192, 224, 256, 288, 320 KiB; uniform W2A8 and W4A8 |
| Seeds | fine-tuning seeds 0-4 (data order and augmentation only; FP32 checkpoint, split, calibration and configuration are fixed). **Seed 0 must reproduce the archived result**; report any discrepancy |
| Protocol | identical to the frozen full-QAT run: 3 epochs, SGD (momentum 0.9, Nesterov), lr 0.005, weight decay 0, cosine, clip 5.0, batch 256 |
| Evaluation | official CIFAR-100 test set (10,000 images), per-image correctness saved for every run |
| New uniform references | W3A8 (238.7 KiB) and W5A8 (345.2 KiB) under the budget accounting, same protocol |
| New baseline `E_hawq_dense` | dense layers only; sensitivity = Hutchinson Hessian trace (20 probes x 8 batches, FP32 model) x quantization perturbation; ILP under the same storage accounting at 192, 224, 256, 288 KiB; same QAT. Bits {2,4,6,8} (and {2,3,4,5,6,8} as a labelled variant) |
| Optional (needs the allocation notebooks) | joint allocation re-run with bits {2,3,4,5,6,8} |

## 3. Primary comparisons (Holm correction across this family only)
| ID | Comparison | Expected direction / test |
|---|---|---|
| P1 | A@256 vs uniform W4A8 | paired t over seeds, two-sided |
| P2 | A@192 vs D@192 (joint vs dense, same QAT) | paired t, two-sided |
| P3 | A@224 vs D@224 | paired t, two-sided |
| P4 | A@288 vs uniform W4A8 (storage 285.1 vs 291.9 KiB) | **equivalence** (TOST, margin +-0.5 points) |
| P5 | A@256 vs `E_hawq_dense`@256 | paired t, two-sided |
| P6 | A@224 and A@256 vs uniform W3A8 (238.7 KiB) | descriptive (storage differs); report accuracy and storage |

Every primary comparison is reported with: seed-level mean difference, 95% t-interval, Holm-adjusted p, per-image **two-level cluster bootstrap** interval (seeds and images, 10,000 replicates), and the minimum detectable effect at 80% power for the observed seed SD.

## 4. Decision rules (fixed in advance)
* A claim is called **confirmed** only if the Holm-adjusted p < 0.05 **and** both the seed-level interval and the cluster-bootstrap interval exclude zero.
* "No difference" is claimed only through the equivalence test (P4); otherwise a non-significant result is reported as **inconclusive**.
* If seed 0 deviates from the archived value by more than 0.3 points, stop and diagnose determinism before using the seed study.
* Results are reported whatever the outcome. No configuration is re-selected or re-tuned after seeing test results.

## 5. Confirmation dataset (Q3): Tiny-ImageNet, 64x64, 200 classes
* Architectures: ShuffleNetV2-0.5x (conv1 stride 1, max-pool kept) and MobileNetV3-small (default stride) via `seedkit/second_dataset.py`.
* Splits (class-stratified, partition seed 2027): training 90,000; search 5,000 (25/class); rerank 5,000 (25/class). The 10,000 validation images (public labels) serve as the **official test set** and are evaluated **once** per frozen model.
* Budgets: 0.66, 0.77, 0.88 and 1.00 x the storage of uniform W4A8 of each architecture on this dataset (computed with the same accounting).
* Pipeline: FP32 training (same recipe), sensitivities on the search split, MILP, rerank on the rerank split, **freeze**, then test. Same methods A-D, same uniform references, same `E_hawq_dense`.
* Primary confirmation claims: (C1) joint beats dense at the smallest budget; (C2) joint is not better than W4A8 at the W4A8 size (equivalence, margin 0.5); (C3) recovery-aware is not better than PTQ allocation. Single FP32 seed is acceptable for this dataset only if fine-tuning seeds 0-4 are run on the frozen configurations.

## 6. Deviations
Any deviation from this document must be listed in the paper's supplementary material with the reason and date.
