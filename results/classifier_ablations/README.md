# Classifier capacity, grayscale and stronger color augmentation

**Grayscale helped most when trained on real images without geometric augmentation.** Mean accuracy on the two different animals rose from 50.00% to 54.47% in that comparison. With standard flips and rotations, both RGB and grayscale scored 51.22%. Smaller networks and stronger color augmentation left the tendency to predict cow largely intact.

## Accuracy on the two different animals

Each cell is the mean over seeds 11, 21 and 31. The three rightmost columns use standard geometry plus the indicated synthetic images.

| Classifier | No geometry | Standard | + GAN | + VAE | + Diffusion |
|---|---:|---:|---:|---:|---:|
| RGB baseline | 50.00% | 51.22% | 50.81% | 50.00% | 50.00% |
| Half width | 51.22% | 50.00% | 50.41% | 50.00% | 50.00% |
| Quarter width | 51.22% | 50.41% | 50.41% | 50.81% | 50.00% |
| Grayscale | **54.47%** | 51.22% | 50.81% | 51.22% | 50.00% |
| Strong color | 49.59% | 50.41% | 50.00% | 50.00% | 50.00% |

Viewpoint validation reached 100% in 23 of 25 comparisons. Grayscale and strong color with diffusion each missed one prediction in 246, giving 99.59%. On the test animals, 54 of the 75 full-data models predicted cow for every image, including 41 of the 60 new models. The dashed line marks the 50% accuracy of that strategy.

![Validation accuracy, test seed spread and recall for each species](transfer.png)

## Which predictions changed?

The grayscale model without geometry improved over its paired RGB baseline on all three seeds. Together these models corrected 13 horse predictions and lost two cow predictions. Their horse recall was still only 10.57%, compared with 98.37% cow recall. Mean macro-F1 rose from 0.333 to 0.436.

| Seed | Correct cow views | Correct horse views | Accuracy | Change from RGB |
|---|---:|---:|---:|---:|
| 11 | 40/41 | 4/41 | 53.66% | +3.66 pp |
| 21 | 40/41 | 3/41 | 52.44% | +2.44 pp |
| 31 | 41/41 | 6/41 | 57.32% | +7.32 pp |

Only six distinct horse views account for the 13 correct predictions. All three seeds recognized the following three views. The table shows the original RGB inputs before grayscale conversion.

| 068-090 | 090-068 | 090-090 |
|---|---|---|
| ![Horse 068-090](../../Newdata/Test/Shape2/horse3-068-090.png) | ![Horse 090-068](../../Newdata/Test/Shape2/horse3-090-068.png) | ![Horse 090-090](../../Newdata/Test/Shape2/horse3-090-090.png) |

Reducing width to one quarter removed 93.7% of the parameters and retained perfect viewpoint accuracy in every condition. Test accuracy stayed between 50.00% and 51.22%. Strong color made the standard classifier more confident in its errors overall, with test cross-entropy rising from 3.63 to 4.99. The largest gain from adding synthetic data to any matched standard condition was 0.41 percentage points, one net correct prediction over 246 repeated evaluations.

## What changed

Each experiment changes one factor from the [500-step RGB baseline](../duration/README.md). The duration study selected this endpoint for all five training conditions using validation cross-entropy. No checkpoint or augmentation strength was chosen from the new test scores.

| Classifier | Stage widths | Parameters | Training and evaluation |
|---|---|---:|---|
| RGB baseline | 32, 64, 128, 256 | 2,795,554 | Archived RGB predictions |
| Half width | 16, 32, 64, 128 | 700,434 | RGB, same depth and residual blocks |
| Quarter width | 8, 16, 32, 64 | 175,882 | RGB, same depth and residual blocks |
| Grayscale | 32, 64, 128, 256 | 2,795,554 | Grayscale for both fitting and evaluation |
| Strong color | 32, 64, 128, 256 | 2,795,554 | Color jitter during fitting, original RGB for evaluation |

The grayscale transform repeats 0.299 R + 0.587 G + 0.114 B across three channels to keep the first convolution and initialization unchanged. Strong color draws independent uniform factors per image for saturation (0.2–1.8), contrast (0.6–1.4), brightness (0.6–1.4) and each RGB channel (0.8–1.2), then clips to the image range. A separate random generator preserves batch sampling and geometric transforms. Both interventions apply equally to real and generated training examples.

The first condition uses real images without geometric transforms. Standard training adds random horizontal flips and rotations up to 8°. The three synthetic conditions each add one generator's raw samples to standard training. The 25% ratio adds eight examples per class in each fold and ten in each full-data fit. The same [training loop](../../cowhorse/train_classifier.py) uses class-balanced batches of 32, AdamW and a 500-iteration cosine schedule throughout.

## How to read the comparisons

- **Validation** pools predictions from all five folds before scoring each seed. Both classes share each held-out camera angle. The 82 views show cow3 and horse5, the same animals seen in training.
- **Test** uses three separate refits per condition on all 82 training views. The 82 test images show cow8 and horse3. These animals were examined in previous experiments. The test results are exploratory and cannot establish generalization across animals.
- **Paired changes** compare the same view and seed. `vs_rgb` holds the training data condition fixed. `vs_standard` holds the classifier variant fixed and compares against standard geometry on real images. `fixed` counts newly correct predictions, `lost` counts newly incorrect predictions and `delta_pp` is the net accuracy change in percentage points.
- **Variation** uses sample standard deviations across seeds 11, 21 and 31. The three seeds repeat the same views. They do not add independent animals.

[Summary](summary.csv) · [Per-seed comparisons](per_seed.csv) · [Per-fold and full-data fits](per_run.csv) · [Per-view logits](predictions.csv) · [Modal job records](jobs.csv)

## Reproduction

All 72 jobs ran on A10 GPUs, covering 300 cross-validation fits and 60 full-data refits. The report adds 90 archived RGB fits. It checks every held-out path and all synthetic image IDs against the archive. The ten RGB summary rows reproduced the archived metrics exactly. No generators were trained. All 360 new weight files were checked by path and file size.

The original mixed-precision schedule counts training iterations. Of the 360 new fits, 243 completed all 500 optimizer updates. The others completed 495–499 because gradient scaling can skip updates. The `completed` column in the per-run table records each count.

The [Modal run](https://modal.com/apps/flmaple1121/main/ap-wvXpPE0RvC8v3kFTMEIcLx) used [training revision da7753a](https://github.com/flmaple1121/cnn-gan-cow-horse/tree/da7753ac506e337e0bcd3bc1a2a78338b18e76c9). It read the original [image banks](../../cowhorse/duration.py) from `a3441b4970ba9d56acda194b1b8192ca6eccc805` on the private volume `cowhorse-experiments`. The classifier jobs share a limit of ten GPU containers. Each job handles one variant, fold and seed and fits five classifiers. The source banks remain unchanged.

To reproduce the tables and figure with volume access, run these commands from the branch root in Git Bash. The [report](../../cowhorse/ablation_report.py) reads the archived step-500 predictions directly from the repository.

```bash
revision=da7753ac506e337e0bcd3bc1a2a78338b18e76c9
mkdir -p "report_outputs/$revision"
modal volume get cowhorse-experiments "$revision/classifier_ablations/records" "report_outputs/$revision/records"
python -m cowhorse.ablation_report "report_outputs/$revision/records"
```

To launch new paid training, run `modal run --detach modal_app.py::ablations --approved` from a clean checkout with access to the original volume. The launcher skips jobs with existing records under the same Git revision. The corresponding `classifier_ablations/weights` directory stores each model state under key `500`.
