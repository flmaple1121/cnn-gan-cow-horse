# Synthetic augmentation on held-out views and different animals

**None of the selected synthetic conditions improved on standard augmentation.** Both controls classified every held-out view correctly, yet standard augmentation reached only 51.22% mean accuracy on a different pair of animals. The classifiers almost always predicted cow.

![Final accuracy and per-animal recall for the five conditions](test_accuracy.png)

## Test results

Each training seed produced a separate model. The table gives the mean and sample standard deviation over seeds 11, 21 and 31. The three seeds evaluated the same 82 images. The counts in the last column are correct horse predictions out of 41 for each seed. Every model classified all 41 cow views correctly.

| Training data | Mean accuracy ± SD | Macro-F1 | Change vs. standard | Horse counts by seed |
|---|---:|---:|---:|---:|
| Real only | 50.00% ± 0.00 | 0.3333 | −1.22 pp | 0 / 0 / 0 |
| Standard augmentation | 51.22% ± 2.11 | 0.3588 | — | 0 / 0 / 3 |
| Standard + GAN | 50.81% ± 1.41 | 0.3507 | −0.41 pp | 0 / 0 / 2 |
| Standard + VAE | 50.00% ± 0.00 | 0.3333 | −1.22 pp | 0 / 0 / 0 |
| Standard + diffusion | 50.00% ± 0.00 | 0.3333 | −1.22 pp | 0 / 0 / 0 |

All three synthetic conditions added ten unfiltered examples per class to the 41 real training images per class. Thirteen of the 15 final classifiers always predicted cow. Only seed 31 recognized any horse views. Standard augmentation recognized angles 090-068, 090-090 and 090-112. GAN augmentation recognized the first two. Thus the difference between the two best means comes from **one prediction in one seed**.

[Final scores](test/summary.csv) · [Per-seed confusion counts](test/per_seed.csv) · [Predictions and logits](test/predictions.csv) · [Plot script](../../scripts/plot_full.py)

## What the result means

Training uses one physical model per class, cow3 and horse5. Holding out viewpoints checks whether a classifier recognizes these animals at new angles. The test set substitutes cow8 and horse3. Model identity, color, surface texture and species are confounded in the training data. For example, compare the [dark training horse](../../Newdata/Train/Horse/horse5-000-000.png) with the [light spotted test horse](../../Newdata/Test/Shape2/horse3-000-000.png). Appearance is a plausible shortcut. These results cannot identify which cues drove the predictions.

Only two different identities appear in the test set. Repeated seeds measure training variation on the same images. Earlier coursework already viewed these test animals. The course CNN used a different input size, class weighting and ensemble, so its score cannot isolate the effect of this architecture or the generator. More identities per class would permit validation by animal and more informative model selection.

## Cross-validation on held-out views

Each condition predicted all 82 training views out of fold for each of three seeds. The split held out paired camera angles and kept the same two animal identities. Both real-only and standard augmentation achieved 82/82 for all three seeds. Of 26 conditions, 24 had perfect accuracy across every seed.

Only two of the 6,396 predictions were incorrect. Both involved the [same overhead cow image](../../Newdata/Train/Cow/cow3-000-000.png) in fold 0. They occurred with filtered diffusion at 200% for seed 11 and raw diffusion at 50% for seed 31. Both conditions averaged 99.59%. The other views were always classified correctly.

The predeclared rule maximized mean out-of-fold accuracy, then macro-F1, then preferred the smaller synthetic ratio and finally unfiltered samples. All three generators [selected 25% raw](validation/choices.json) by tie-break. This does not show that 25% is the optimal ratio, or that filtering hurts. Among matched raw-versus-filtered comparisons, filtering corrected one error and introduced one elsewhere.

[All 26 conditions](validation/summary.csv) · [Per-seed scores](validation/per_seed.csv) · [390 fits](validation/per_fold.csv) · [Out-of-fold predictions](validation/predictions.csv)

## Synthetic image quality

For a common comparison, the table uses the 200% training condition. Each cell averages 30 observations equally across two classes, five folds and three seeds. Each observation contains 64 or 66 generated images and only 8 or 9 real reference views. Lower KID indicates closer distributions of Inception features. LPIPS measures diversity, including variation caused by artifacts. Class agreement measures how often the real-only ResNet predicted the intended class.

| Generator | KID raw → filtered | LPIPS raw → filtered | Class agreement raw → filtered |
|---|---:|---:|---:|
| GAN | 0.232 → 0.232 | 0.298 → 0.282 | 99.8% → 100% |
| VAE | 0.285 → 0.254 | 0.221 → 0.226 | 100% → 100% |
| Diffusion | 0.204 → 0.169 | 0.506 → 0.458 | 74.9% → 79.2% |

Diffusion produced much more structure than in the [200-step pilot](../pilot/README.md). It had the lowest mean KID but also the weakest class agreement. At 200%, filtering raised diffusion agreement from 67.5% to 76.0% for cows and from 82.2% to 82.4% for horses. Some generated animals have disconnected body parts. High diversity and low KID alone cannot certify image quality.

None of the 23,040 validation-stage candidates fell below the fold-specific DINOv2 near-copy threshold. This screen can miss memorization. DINOv2 also ranks examples, so its distances are selection diagnostics. The [candidate ranks](validation/candidates.csv) and [image metrics](validation/image_metrics.csv) retain each condition.

The grids show the first eight samples in the seeded random order above the first eight filtered samples, from fold 0 and seed 11. No images were selected by hand.

| Class | GAN | VAE | Diffusion |
|---|---|---|---|
| Cow | [View](validation/gan-0.png) | [View](validation/vae-0.png) | [View](validation/diffusion-0.png) |
| Horse | [View](validation/gan-1.png) | [View](validation/vae-1.png) | [View](validation/diffusion-1.png) |

## Execution and checks

The [training revision](https://github.com/flmaple1121/cnn-gan-cow-horse/tree/a3441b4970ba9d56acda194b1b8192ca6eccc805) ran [the full schedule](../../configs/full.yaml) on Modal. All 18 jobs used NVIDIA A10 fallback after L4 capacity delays. The live concurrency limit increased from two to ten after five cross-validation jobs finished. The three final jobs ran in parallel after the selection file was written. The successful app ran for 88 minutes 39 seconds, excluding the previous L4 queue attempts. The sum of timed job durations was 4.77 GPU-hours. Mean device utilization across jobs was 87.6%. See [job measurements](jobs.csv), [validation timings](validation/timings.csv) and [test timings](test/timings.csv).

- Each fold and seed trained two GANs, one conditional VAE and one conditional diffusion model. The 15 validation jobs trained 60 generators and 390 classifiers. Three final jobs trained 12 generators and 15 classifiers.
- The audit matched held-out filenames and labels to the original manifest and recomputed per-fit classification scores from the saved predictions. There were 6,396 out-of-fold predictions and 1,230 test predictions. Each validation condition covered each training image once per seed.
- A CPU replay of the three saved real-only classifiers reproduced all test decisions. Each classifier got 82/82 training views and 41/82 test views correct. CPU and GPU logits differed slightly, by less than 0.013 in absolute value.
- The archived measurements include [validation training curves](validation/training.csv), [final training curves](test/training.csv), [final image metrics](test/image_metrics.csv) and [final candidate ranks](test/candidates.csv). The public grids in the test directory show both sampling orders for reference. Only the locked raw selections entered final training.
