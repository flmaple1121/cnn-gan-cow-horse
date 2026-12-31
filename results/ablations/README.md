# Generator ablations on fold 0

## Findings

**Longer training improved both generators on feature similarity.** Across all three seeds, diffusion at 16,000 updates scored best on KID and held-out DINOv2 distance. Its class agreement fell on every seed. The images still show disconnected bodies and strong color shifts. The separate GANs often show clearer outlines, particularly for horses in the seed 11 grid.

| Model | KID ↓ | Validation DINOv2 distance ↓ | Class agreement ↑ | LPIPS diversity |
|---|---:|---:|---:|---:|
| GAN, 4k per class | 0.209 | 0.529 | 100% | 0.308 |
| VAE, 3k | 0.276 | 0.616 | 100% | 0.222 |
| VAE, 6k | 0.245 | 0.590 | 100% | 0.230 |
| VAE, 6k with VGG | 0.240 | 0.587 | 100% | 0.229 |
| Diffusion, 8k / DDIM-50 | 0.186 | 0.539 | 69.3% | 0.511 |
| Diffusion, 16k / DDIM-50 | **0.138** | **0.499** | 62.5% | 0.569 |
| Diffusion, 8k / DDIM-100 | 0.210 | 0.541 | 72.9% | 0.471 |
| Diffusion, 8k / DDIM-200 | 0.233 | 0.552 | 69.8% | 0.451 |
| Attention and label dropout, scale 1 | 0.180 | 0.563 | 69.8% | 0.508 |
| Attention and label dropout, scale 2 | 0.194 | 0.537 | 76.3% | 0.491 |

- **VAE training accounted for most of the improvement.** The extra 3,000 updates reduced mean KID by 0.0302. The perceptual loss reduced it by another 0.0056. Both changes helped on all three seeds, but samples remain blurry.
- **Horses account for the drop in diffusion agreement.** Doubling training reduced agreement for generated horses from 87.5% to 72.9%. For cows it changed from 51.0% to 52.1%.
- **Keep 50 DDIM steps for this checkpoint.** Increasing to 100 and 200 worsened KID on every seed. At 200 steps, class agreement ranged from 50.0% to 96.9% across seeds.
- **Guidance helped class agreement.** Moving from scale 1 to 2 raised agreement by 6.5 percentage points and reduced held-out DINOv2 distance by 0.026. KID rose by 0.014. All three seeds showed these trade-offs.
- **For recognizable labeled images, keep the GAN as a reference.** No variant triggered the training near-copy flag. That check cannot rule out memorization. A downstream augmentation claim would require its own classification experiment.

![Per-seed KID, validation DINOv2 distance and class agreement](scores.png)

## Does longer training generalize to unseen viewpoints?

The [real-image checks](diagnostics.csv) show signs of overfitting. In every seed, training errors decreased while validation errors increased for VAE reconstruction and for diffusion at low and intermediate noise. At high noise the longer diffusion run improved both errors. Each cell below shows the mean across seeds before and after doubling training.

| Error ↓ | Training views | Validation views |
|---|---:|---:|
| VAE reconstruction MAE | 0.02750 → 0.02291 | 0.10457 → 0.10794 |
| Diffusion noise MSE at t = 100 | 0.01834 → 0.00905 | 0.08386 → 0.14510 |
| Diffusion noise MSE at t = 500 | 0.00253 → 0.00111 | 0.00926 → 0.01097 |
| Diffusion noise MSE at t = 900 | 0.00128 → 0.00088 | 0.00132 → 0.00098 |

The VGG variant reached 0.10800 validation MAE, close to the ordinary 6k VAE. Better distribution scores for random generations can coexist with worse reconstruction of particular unseen views. This evidence gives little reason to keep increasing training duration alone.

## Matched samples

The first row shows three real validation views per class for context. Every generated row shows the first three images from the pre-existing raw order. Columns share latent inputs within each generator family. The real images and the other generator families have no pose correspondence.

[Seed 11](seed-11.png) · [Seed 21](seed-21.png) · [Seed 31](seed-31.png)

![Real images and unfiltered samples for seed 11](seed-11.png)

## What changed

Fold 0 has 32 training and nine validation viewpoints per class. Both sets show the same cow and horse. Three seeds (11, 21, 31) measure training and sampling variability on this split. These results cannot establish generalization to different animals. We left the test split and all classifiers unchanged.

- **References.** Reuse the two separate GANs trained for 4,000 updates each, the conditional VAE at 3,000 and the diffusion model at 8,000 with 50 DDIM steps. Use the original unfiltered images and recorded metrics for each reference.
- **VAE.** Resume each 3,000-update checkpoint twice. Both continuations train another 3,000 updates. One adds 0.01 times the mean L1 discrepancy at the first three VGG16 blocks (relu1_2, relu2_2, relu3_3) using frozen ImageNet weights. Compare against the equally long continuation to isolate that extra loss.
- **Diffusion duration.** Resume from 8,000 to 16,000 updates with 50 DDIM steps. All continuations restore the optimizer, mixed-precision scaler and random states. Diffusion also restores the moving average of the weights used for sampling.
- **Sampler.** Reuse the same 8,000-update moving average with 100 and 200 DDIM steps. [DDIM-50 replay](ddim_replay.csv) exactly reproduced the first 16 archived images per class and seed, 96 in total.
- **Attention and guidance.** Train a new 8,000-update model per seed with four-head spatial attention at 16 × 16 and 10% label dropout. Sample that same model with 50 DDIM steps at scales 1 and 2. This scale comparison isolates guidance. Comparing scale 1 with the original diffusion model changes both attention and label dropout.

## Reading the evidence

Each condition uses [64 unfiltered sample IDs](sample_ids.csv) per class and seed. [Class metrics](metrics.csv) are averaged equally within [each seed](per_seed.csv), then across seeds in the [summary](summary.csv). Standard deviations use three seed means. [Paired changes](paired_deltas.csv) subtract the control within each seed. The nine real validation images per class make distribution estimates noisy.

- **KID** measures distribution discrepancy in Inception features against same-class validation images. Lower is better. A low score can coexist with distorted shapes.
- **Held-out DINOv2 distance** averages the cosine distance to the nearest same-class validation image. Lower indicates closer features. The separate `mean_nearest` column uses training images. The near-copy flag uses the fifth percentile of within-class real training nearest-neighbor distances.
- **Class agreement** compares each generated label with the prediction of the corresponding frozen real-only ResNet. It can reflect background or color cues. It measures neither visual realism nor the benefit of training a classifier with synthetic data.
- **LPIPS** averages all 2,016 within-class generated pairs. Higher means more variation, which may include artifacts and background changes.
- **[Real-image diagnostics](diagnostics.csv)** use all 64 training and 18 validation images without augmentation. VAE reconstruction MAE uses posterior means in the range [−1, 1] for image values. Diffusion noise-prediction MSE uses the exponential moving average at three timesteps and one fixed noise tensor per seed shared across models and timesteps. Compare like objectives within a family. [Training histories](training.csv) include the original prefixes for resumed runs.

## Reproduction

The [Modal run](https://modal.com/apps/flmaple1121/main/ap-Cokr9Swjn5bScfqx7JjUo1) completed all 18 tasks on A10 GPUs in 10 minutes of wall time. The workers recorded 63.7 minutes in total across parallel jobs. The report and real-image diagnostics ran locally.

[Modal job records](jobs.csv) cover 18 tasks on the [training revision](https://github.com/flmaple1121/cnn-gan-cow-horse/commit/71489cec90c1ab852c90f26c96d1a1b828af8c99). The private Modal volume `cowhorse-experiments` stores the original checkpoints at `a3441b4970ba9d56acda194b1b8192ca6eccc805/fold-0_seed-{11,21,31}` and new runs at `71489cec90c1ab852c90f26c96d1a1b828af8c99/ablations`. The branch contains the evaluation code, tables and previews. Recomputing the report requires the downloaded checkpoints and image banks.

```bash
python -m cowhorse.ablation_report report_outputs/results report_outputs/71489cec90c1ab852c90f26c96d1a1b828af8c99/ablations
```

To run new paid jobs from a clean checkout with access to the original volume, use `modal run --detach modal_app.py::ablations --approved`. The runner submits independent tasks together, prefers L4 with A10 fallback and skips completed tasks under the same Git revision. A different commit creates a separate output directory. Use that revision in the report command for a new run.
