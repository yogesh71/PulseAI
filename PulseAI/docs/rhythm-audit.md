# PulseAI Challenge 2017 classifier audit

**Bottom line.** The existing checkpoint reproduces the saved 0.707 macro F1. Its largest hidden-error channel is **Other → Normal**. AFib is more often mistaken for Other than Normal. The Noisy label is sensitive but overcalled. The current holdout has now been used for error analysis, so it cannot serve as the untouched final test for improvements motivated by this review.

## 1. Verified baseline

Rows are the archive reference label and columns are the model's argmax. These figures precede the dashboard’s ambiguity and quality checks.

| Reference ↓ / prediction → | Normal | AFib | Other | Noisy | Total |
|---|---:|---:|---:|---:|---:|
| Normal | 699 | 5 | 25 | 28 | 757 |
| AFib | **8** | 77 | **22** | 4 | 111 |
| Other | **101** | 21 | 217 | 29 | 368 |
| Noisy | 3 | 2 | 0 | 38 | 43 |

- **AFib → Normal** was 8/111 (7.2%). **Other → Normal** was 101/368 (27.4%). Of the 34 missed AFib recordings, 22 went to Other, 8 to Normal, and 4 to Noisy.
- There were 105 AFib predictions and **28 false AFib flags** relative to the labels. They came from 21 Other, 5 Normal, and 2 Noisy recordings. This is 28/1,168 (2.4%) of all reference non-AFib recordings. Normal-only false AFib flags were 5/757 (0.7%).
- Of 99 Noisy predictions, **61 had non-Noisy reference labels** (28 Normal, 29 Other, 4 AFib). Noise therefore removed 33 AFib/Other recordings from their reference categories. Noise precision was similarly low on validation (32/86, 37.2%), so the finding is not confined to one split.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 86.2% | 92.3% | 0.892 |
| AFib | 73.3% | 69.4% | 0.713 |
| Other | 82.2% | 59.0% | 0.687 |
| Noisy | 38.4% | 88.4% | 0.535 |

## 2. Data integrity and model limitations

- **Splits.** Recreated the exact seed-42 split from the public archive and checkpoint configuration. The 5,968 training, 1,279 validation, and 1,279 holdout IDs are pairwise disjoint. Two full-waveform duplicates were removed. Across all retained records, 544,897 distinct exact two-second fingerprints centered on prominent peaks yielded zero cross-split matches. This targeted check cannot rule out shared patients, modified duplicates, or untested alignments. Patient IDs were unavailable. The competition's private test set is separate. [PhysioNet dataset and reference files](https://physionet.org/content/challenge-2017/1.0.0/)
- **Preprocessing.** The checkpoint settings match training defaults. Each of the 2,558 validation and holdout recordings produced identical model-ready arrays through the shared training transform and inference inspection. The archived 300 Hz data bypasses resampling, is bandpassed at 0.5–40 Hz, standardized per recording, clipped at ±8 standard deviations, and capped at the first 60 seconds. For 12 validation records, the largest logit difference between batched and single-record inference was 1.7 × 10⁻⁶. This audit does not validate external device inputs.
- **Padding caveat.** Training BatchNorm computes statistics before the mask is applied at each block. A simulated seed-42 shuffle of the recorded training lengths put 45.8% padded positions into first-layer BatchNorm inputs. This is a plausible training-time bias, not measured accuracy loss. It does not move information across splits. Evaluation uses frozen statistics. Test length bucketing or padding-aware normalization in development, keeping the baseline unchanged.
- **Temporal context.** The five convolution layers give a final feature position a nominal receptive field of **911 samples, 3.04 seconds at 300 Hz**, at 0.20-second steps. The head pools mean and max over all valid positions. It can accumulate short-pattern evidence across a recording, but the final pooling discards their order and cannot explicitly compare widely separated beats or intervals. This creates a plausible limitation for sustained or intermittent rhythm changes. The error cases alone do not establish that architecture caused the misses.

**Annotation sensitivity.** The archive’s bundled labels match public **v2** exactly. Public v3 changes 148 of the 8,528 archive labels, including 29 validation and 19 holdout labels. With the same predictions and no fitting, holdout macro F1 is 0.715 under v3, with AFib recall 79/109 and 101 Other→Normal errors. Only one of the 61 v2 false Noisy predictions becomes Noisy under v3. This makes label version relevant for benchmarking, while the major error patterns persist. The reference revisions do not establish which individual label is correct. [PhysioNet reference versions](https://physionet.org/content/challenge-2017/1.0.0/#files)

## 3. Duration and signal-quality slices

Cells show correct/reference counts (recall). The last column shows correct/predicted Noisy counts (precision). Buckets are descriptive and unadjusted for class mix. An em dash indicates a missing denominator.

| Duration | Records | Normal | AFib | Other | Noisy | Noisy precision |
|---|---:|---:|---:|---:|---:|---:|
| <25 s | 119 | 52/60 | 10/16 | 14/26 | 13/17 | 13/24 |
| 25–35 s | 978 | 553/597 | 58/85 | 153/274 | 21/22 | 21/68 |
| >35 s | 182 | 94/100 | 9/10 | 50/68 | 4/4 | 4/7 |

The longer bin had better observed AFib and Other recall, but only 10 AFib and 4 Noisy reference cases. Eight holdout recordings exceeded 60 seconds and were capped by the existing model. The 25–35 s slice supplied **47 of the 61 false Noisy flags**.

| Current app quality heuristic | Records | Normal | AFib | Other | Noisy | Noisy precision |
|---|---:|---:|---:|---:|---:|---:|
| No warnings | 894 | 559/586 | 44/67 | 146/239 | 2/2 | 2/13 |
| Heart-rate estimate withheld only | 381 | 140/171 | 33/44 | 71/127 | 34/39 | 34/84 |
| Artifact warning | 4 | — | — | 0/2 | 2/2 | 2/2 |
| Insufficient variation | 0 | — | — | — | — | — |

**Noisy class.** Of the 61 false Noisy flags, 50 were in the heart-rate-withheld group and 11 had no app warnings. A withheld heart-rate estimate can reflect irregular beat spacing or peak-detection uncertainty as well as artifacts. This is a heuristic slice, and it cannot establish that these 50 recordings were genuinely unusable. If quality and rhythm are separated in a future design, validate a quality gate against independently reviewed signal usability.

**Displayed versus argmax performance.** The current score-gap rule withheld 57 holdout findings, 7 of which also had Noisy argmax. No recording triggered the low-variation block. Seven reference AFib recordings met the rule, including three correctly classified by argmax. As a result, **74/111 (66.7%)** reference AFib recordings retained an AFib finding under the existing display rule. Baseline AFib average precision was 0.797 on validation and 0.765 on holdout. Approximate recording-level 95% Wilson intervals were 60.3–77.2% for AFib recall, 64.2–80.9% for AFib precision, and 29.4–48.2% for Noisy precision. Repeated patients would limit these intervals’ interpretation.

## 4. Representative waveform review

![Eight representative ECG classification errors with raw waveforms and filtered detail](rhythm-error-plots.png) The eight examples are selected at the median predicted-class score within each confusion pair. Each panel shows the complete raw recording and a fixed, central five-second filtered zoom. The zoom is for visual inspection and does not mark a model explanation. All eight examples retain the same reference label under v3.

- **Missed AFib.** A07255 (AFib→Normal, score 0.750) shows several similar-looking consecutive deflections with visible spacing variation across the full trace. A08486 (AFib→Other, 0.714) has stretches of similar morphology and more variable spacing elsewhere. Neither triggered a quality warning.
- **Other→Normal and false AFib.** A05401 (Other→Normal, 0.800) has repeated complexes and fairly regular spacing in the displayed portion. A00765 (Normal→AFib, 0.669) also shows regular-looking spacing in the zoom, whereas A01515 (Other→AFib, 0.639) has variable deflection shapes and spacing. These are visual observations, not rhythm re-adjudications.
- **Noisy overcalls and misses.** A03806 (Normal→Noisy, 0.809) has large early excursions followed by a more stable middle. A00158 (Other→Noisy, 0.714) has large intermittent excursions between visible complexes. A02730 (Noisy→Normal, 0.686) has baseline movement and large transient deflections. These examples motivate examining whether brief artifact dominates max pooling; they do not prove that mechanism.

## 5. Ranked improvements

| Rank | Experiment | Expected benefit / implementation cost |
|---|---|---|
| 1 | **Tune the decision rule on frozen logits first.** Compare argmax with a calibratable AFib threshold plus an explicit review/abstain region for close AFib–Other scores. Include class-specific treatment of Noisy. | High near-term value / low cost. Targets 22 AFib→Other misses directly; use the false-flag budget and count abstention so apparent gains cannot come from withholding difficult cases. |
| 2 | **Pin the reference version, review label disagreements, and test less aggressive imbalance handling.** Preselect the primary label protocol, retain an alternate-version sensitivity analysis, and compare current inverse-frequency weighting with capped or square-root weights. Keep the same model and threshold protocol. | Medium–high / low compute, moderate review cost. The Noisy class has 198 training examples and loss weight 7.54 versus 0.42 for Normal. Low precision on both splits justifies an ablation, although the weights have not been shown to cause the errors. |
| 3 | **Test a longer-context encoder and pooling.** Compare a parameter-budgeted 1D ResNet with a longer learned receptive field. Separately ablate temporal pooling or an interval-sequence branch on development data. | Potentially high / medium–high cost. Addresses the 3-second local view and orderless aggregation. Architectural benefit remains unproven. |

## 6. Controlled CNN versus 1D ResNet experiment

1. Lock the current checkpoint and argmax as the historical reference. Compare frozen-CNN threshold tuning first. For the training comparison, reproduce the CNN and train a 1D ResNet on identical development folds, using the same samples, input transform, label policy, batch size, loss, optimizer budget, and early-stopping rule. Use at least three paired seeds and comparable parameter and compute budgets. The baseline has **82,036 trainable parameters**.
2. Give the ResNet a predeclared local target of roughly **12 seconds** using residual/dilated blocks, while retaining the same masked mean/max head initially. Match padding and batch-length handling between arms. Run a local-context ResNet control if feasible so a gain from residual blocks can be distinguished from a gain from context. Test temporal aggregation and normalization changes in separate ablations.
3. Compare **AFib recall at a fixed non-AFib false-flag budget** with the same budget for each model. The observed baseline of about 2.4 false AFib flags per 100 non-AFib records can illustrate the trade-off, but select and register the actual budget on development data before opening any final test. Report AFib PR-AUC, precision and recall, N→AFib and O→AFib separately, A→N and O→N as safety guardrails, macro F1, Noisy precision/recall, and coverage. Count abstained AFib recordings in the recall denominator and report metrics on accepted cases separately. Use paired bootstrap intervals for model differences, clustered by patient where IDs are available.

## 7. Validation and final test protocol

- **Development only.** Use stratified grouped folds over the original development partitions. Keep exact/near-duplicate families together and group by patient wherever trustworthy IDs exist. Without IDs, describe the result as recording-level. Select checkpoint and architecture in inner development folds, and collect out-of-fold logits from unseen recordings. Neither validation-selected checkpoint metrics nor results on this audited holdout can be the final answer for a new model.
- **Calibration and thresholds.** Fit scalar temperature scaling on a designated calibration subset of out-of-fold logits. Use a separate development subset or nested cross-fitting to choose thresholds and abstention. Compare NLL, Brier score and classwise reliability, stating sample counts. Choose the AFib threshold under the prespecified false-flag cap and require no material increase in A/O→Normal or abstention. Freeze preprocessing, checkpoint, calibration, thresholds, metrics and subgroup definitions together.
- **Untouched confirmation.** Because the 1,279-record holdout was examined in this audit, it can track regression and historical comparability. Use a new independently labeled, ideally patient-disjoint and device-appropriate cohort with locked labels for final evaluation. If such a cohort is unavailable, label subsequent results as development/internal and defer confirmatory and smartwatch-performance claims. Collect enough AFib, Other and Noisy cases for informative confidence intervals before committing to a final evaluation.

**Audit scope.** No retraining, checkpoint changes, code changes, new threshold selection, or clinical adjudication was performed. The repository saved aggregate evaluation and split membership, without per-record predictions. This audit regenerated validation and holdout logits from the committed checkpoint and reproduced both saved confusion matrices exactly.
