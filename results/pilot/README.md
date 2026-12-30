# Kaggle pilot on paired viewpoints

**The pipeline completed all 26 runs. The pilot cannot establish an augmentation benefit.** Both controls missed the same single cow. Several augmented runs corrected it, including runs trained with diffusion samples that still look like noise. Run a longer generator check before scaling up.

## What ran

[Revision 1ed5001](https://github.com/flmaple1121/cnn-gan-cow-horse/tree/1ed50013fc906f875e6163ce3eaeb96802f72154) used fold 0 and seed 11. The 64 training and 18 validation images show the same cow and horse from disjoint angles. No cow8 or horse3 images entered the pilot. The original course results used different animals, a different classifier and a different evaluation protocol.

The [run manifest](run.json) records the configuration and fold map. Four generators ran 200 updates each. Each ResNet ran 50 updates. The audit matched all 468 saved logits and labels to the reported predictions, recomputed accuracy and macro-F1, and verified six pools of 128 images each. The 48 class-specific metric rows cover 24 synthetic conditions. The original ZIP matched all 128 exported CSV, JSON and PNG files byte for byte.

## Classification

The table gives correct predictions out of 18 on exactly the same images. Both real-only and standard augmentation scored **17/18 (94.44%, macro-F1 0.9443)**. One image changes accuracy by 5.56 percentage points.

| Generator and selection | 25% | 50% | 100% | 200% |
|---|---:|---:|---:|---:|
| GAN raw | 18 | 18 | 17 | 18 |
| GAN filtered | 17 | 17 | 17 | 17 |
| VAE raw | 18 | 18 | 18 | 18 |
| VAE filtered | 18 | 18 | 18 | 18 |
| Diffusion raw | 18 | 18 | 18 | 18 |
| Diffusion filtered | 18 | 18 | 17 | 17 |

Across 12 matched comparisons, filtering tied seven times and lost one correct prediction five times. Eight of the nine errors across all 26 conditions involved [cow3-000-000](../../Newdata/Train/Cow/cow3-000-000.png). Only diffusion filtered at 200% missed [horse5-035-225](../../Newdata/Train/Horse/horse5-035-225.png). These repeated predictions cannot be treated as 468 independent observations.

[Condition scores](summary/summary.csv) · [Per-image predictions](summary/predictions.csv) · [Accuracy plot](summary/ratios.png) · [Training curves](summary/training.csv)

## Generator quality

The largest arm uses 64 generated images per class. Values below average the two classes equally. Each class has only nine held-out real references, so small KID differences are uncertain. Class agreement uses the same real-only classifier for all conditions.

| Generator | KID raw → filtered | LPIPS raw → filtered | Class agreement raw → filtered |
|---|---:|---:|---:|
| GAN | 0.352 → 0.343 | 0.330 → 0.331 | 53.9% → 56.3% |
| VAE | 0.355 → 0.346 | 0.239 → 0.241 | 53.1% → 53.9% |
| Diffusion | 0.562 → 0.558 | 0.158 → 0.158 | 50.0% → 50.0% |

The raw 200% samples show a strong prediction bias. The real-only ResNet labeled every generated horse as a horse but recognized only 5/64 GAN cows, 4/64 VAE cows and 0/64 diffusion cows. This measures the classifier's behavior on unfamiliar inputs. It cannot certify animal identity.

No candidate fell below its class-specific DINOv2 near-copy threshold. That check only screens for copying. Mean nearest distances for raw 200% candidates were 0.836, 0.844 and 0.921 respectively, compared with about 0.122 between real same-class neighbors. Ranking a weak pool still admits weak samples.

The exported grids show seeded random examples above filtered examples. GAN outputs have rough silhouettes and artifacts. The VAE blurs the subjects. Both diffusion pools resemble colored noise. Across all 128 candidates per class, horizontal neighbor correlation was 0.177 for diffusion cows and 0.201 for diffusion horses, versus 0.975 for real training images. This is a texture diagnostic only.

| GAN | VAE | Diffusion |
|---|---|---|
| [Cows](summary/gan-0.png) | [Cows](summary/vae-0.png) | [Cows](summary/diffusion-0.png) |
| [Horses](summary/gan-1.png) | [Horses](summary/vae-1.png) | [Horses](summary/diffusion-1.png) |

[Image metrics](summary/image_metrics.csv) · [Candidate ranks](summary/candidates.csv)

### Diffusion checkpoint check

The last logged noise loss fell to 0.0774 from 1.1824. Sampling uses exponentially averaged weights. A separate CPU check used the saved step-200 checkpoint, training rows at offsets 0 and 3 of every eight rows, and the same Gaussian noise for both networks. With PyTorch 2.6, seed 11 was set before constructing the U-Net and drawing the noise. The table shows mean squared error in predicting noise on this batch.

| Noise step | Live | Averaged |
|---|---:|---:|
| 100 | 0.1494 | 0.2717 |
| 500 | 0.0569 | 0.1401 |
| 1000 | 0.0501 | 0.1389 |

The averaged model lagged on this batch. The nearly pure noise at step 1000 also makes clean-image reconstruction sensitive to estimation error. Neither observation isolates the cause of poor samples. Compare fixed-noise grids from both sets of weights at 1,000, 4,000 and 8,000 updates on Kaggle. Check class agreement, diversity and copying before committing to all folds. Keep the final test identities out of these checks.

## GPU use and projected cost

The [timed job](done.json) took 108.26 seconds after preflight. The [GPU log](gpu.csv) contains 54 readings per T4 at two-second intervals. GPU 0 averaged 87.3% utilization, with a median of 98.5% and peak device memory of 3,047 MiB. GPU 1 averaged 77.1%, with a median of 98% and peak memory of 1,797 MiB. Both have 15,360 MiB. Benchmark larger sampling batches before changing optimization batches. Diffusion sampling alone took 37.33 seconds on GPU 0.

The estimate sums [measured stage times](summary/timings.csv) across devices. Multiplying the dual-GPU wall time by the number of folds would omit the longer training schedules. The full design has 15 validation jobs plus three final jobs. Each trains two GANs, one VAE and one diffusion model. There are 390 validation and 15 final classifiers.

| Stage | Projection at T4 speed | GPU-hours |
|---|---|---:|
| Both GANs | 18 × 4,000 × (22.27 + 20.40) ms | 0.85 |
| VAE | 18 × 3,000 × 19.01 ms | 0.29 |
| Diffusion | 18 × 8,000 × 135.98 ms | 5.44 |
| ResNet | 405 × 500 × 70.31 ms mean | 3.95 |
| Sampling, selection, scoring | Double the initial pool and allow pilot scoring time per job | 0.47 |
| **Total** | **Aggregate across devices** | **11.00** |

The [Modal rate card](https://modal.com/pricing) lists $0.000206/s for L4 and $0.000275/s for A10. Assuming one physical CPU core at $0.0000131/s and 4 GiB at $0.00000222/GiB/s gives $0.821/h and $1.069/h respectively. The scenarios add 30 aggregate GPU-minutes for startup and other overhead. These are sensitivity checks, not benchmarks or hard limits. Extra candidate generation, retries, actual CPU and RAM usage, storage, network and separate reporting can change the bill.

| Runtime relative to measured T4 rates | L4 | A10 |
|---|---:|---:|
| 25% shorter | $7.18 | $9.35 |
| Same | $9.44 | $12.29 |
| 25% longer | $11.69 | $15.23 |

**Recommendation.** Validate the full training schedule on one Kaggle fold and seed first. If proceeding on Modal, benchmark a single L4 job, include its outputs in the final run and recalculate before queuing the rest. The current Modal entrypoint queues the entire experiment and does not enforce a dollar limit. Keep a reserve for overhead and retries.
