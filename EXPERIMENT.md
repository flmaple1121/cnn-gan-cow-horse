# Synthetic augmentation experiment

The question is whether adding generated views helps a small residual classifier distinguish cows from horses. The archived course submission stays separate. This extension uses external pretrained features for selection and evaluation. No pretrained weights enter the trainable networks.

## Run the pilot

Import [augmentation.ipynb](notebooks/augmentation.ipynb) into Kaggle. Choose two T4 GPUs, enable Internet and run all cells. The first run downloads DINOv2 ViT-S/14, torchvision Inception v3 and LPIPS AlexNet weights. No Kaggle dataset upload or credentials are needed. The notebook verifies the Git revision and SHA-256 manifest. The same pilot can run on a two-GPU host with Python 3.12 and a matching CUDA build of PyTorch and torchvision.

```bash
python -m pip install -r requirements.txt
python -m cowhorse.run --profile pilot --output pilot_outputs
```

[The pilot](configs/pilot.yaml) uses fold 0, seed 11, 200 updates for each generator, 128 candidates per class initially and 50 updates for each of 26 classifier conditions. These settings test the workflow and timing. Do not rank generators from this run. GPU 0 trains diffusion, GPU 1 trains separate GANs and a VAE. Workers take runnable classifier and evaluation jobs as dependencies finish. Each worker caches the fold on its own GPU. Batched sampling, mixed precision with dynamic scaling, cached DINO features and shared candidate pools reduce repeated work. Inspect GPU utilization alongside images per second and peak memory. A busy device alone does not establish optimal throughput.

Re-run the same command with the same output directory to resume. Each model checkpoint stores optimizer state, step, random states and gradient scaler. Finished classifiers retain predictions and the real-only baseline retains its weights for class agreement. A changed revision or configuration needs a fresh output directory. Restore the entire directory from a previous Kaggle output to resume across sessions.

## Comparisons

- [Data and folds](cowhorse/data.py) verify 164 RGB files and assign paired camera angles to five fixed folds with 9, 8, 8, 8 and 8 angles. Each fold sees 32 or 33 views per training class. Only cow3 and horse5 participate in cross-validation. Held-out viewpoints share the same two identities. Final results on cow8 and horse3 cover only two more animals, previously viewed in the original project.
- [Generators](cowhorse/train_generators.py) use independent noise-only GANs per class with spectral normalization, differentiable augmentation and hinge loss. The conditional VAE samples a Gaussian prior and minimizes pixel L1 plus a gradually weighted KL term. The conditional diffusion U-Net predicts injected noise at 1,000 cosine noise levels. DDIM sampling uses 50 steps and averaged weights. All models use 128 × 128 RGB. Training budgets differ, so compare entire pipelines and their cost.
- [Selection](cowhorse/selection.py) uses frozen DINOv2 cosine distances within each class. Reject candidates closer to training data than the fifth percentile of leave-one-out nearest-neighbor distances. Rank by proximity to three real neighbors and distance from already chosen samples. Greedily select distinct images. Expand the common candidate pool by 128 when necessary, stopping with an error at 1,024. The raw arm uses a seeded uniform shuffle. Both arms take nested prefixes of equal size per class, rounding half upward.
- [Classifier](cowhorse/train_classifier.py) uses a fresh 4-stage ResNet with widths 32, 64, 128 and 256. Initialization and optimizer steps match across conditions. The two controls are real-only and real with random horizontal flips and rotations up to 8 degrees. Add each generator separately to standard augmentation at 25%, 50%, 100% and 200% of the real training count, both raw and filtered. Use balanced batches of 32, unweighted cross-entropy, AdamW and cosine decay.
- [Image metrics](cowhorse/metrics.py) compare class-specific features against real held-out views. KID uses unbiased cubic-kernel MMD² on torchvision Inception features. It can be negative and noisy with so few examples. LPIPS measures mean pairwise diversity. Nearest-neighbor distances and near-copy rates reuse the filter features and are diagnostics. Class agreement uses the real-only classifier and inherits its errors. No image metric selects the winning condition.
- [Reporting](cowhorse/report.py) pools out-of-fold predictions per seed. Accuracy is correct predictions divided by sample count. Macro-F1 averages 2TP / (2TP + FP + FN) over both classes. Compare paired percentage-point differences against standard augmentation and the matched raw condition. Report sample standard deviations across seeds, plus individual fold results. Views and repeated seeds are not independent animal subjects.

## What to return

Download `cowhorse-pilot.zip` from Kaggle. It contains the audited summary tables, condition-level curves, per-image predictions, image metrics, candidate ranks, timings, GPU logs, environment and example grids. Each example grid shows eight raw images above eight filtered ones. The full checkpoints and image banks remain in the run directory. Review duplicate rates and class coverage before full training.

## Full experiment after budget approval

Use the same pinned revision as the pilot. Review [full.yaml](configs/full.yaml) and estimate L4 and A10G costs from warm update times, sampling per image, filtering, metrics, startup, CPU, memory, storage and final retraining. T4 timings alone cannot predict another device's exact speed. Reconfirm the estimate if changing budgets. Use an authenticated Modal installation and a clean checkout. Only launch with approved spending.

```bash
python -m pip install modal
modal run --detach modal_app.py::main --approved
```

A non-preemptible CPU coordinator prevents repeated submissions during a long GPU queue. The launcher prefers L4 with A10 fallback and runs a full fold and seed first. If extrapolated compute at the higher A10 rate and configured CPU and RAM limits exceeds $10.75, the remaining jobs wait for review. Each GPU job has a 2,000-second timeout. Startup, preemptions and other charges can change actual costs. This estimate is not a billing cap. The Modal application schedules at most two one-GPU fold jobs concurrently. Its volume stores resumable outputs under the Git revision. A local `--profile full` run performs cross-validation only. Modal also runs the final phase. Across three seeds and five folds, audit 60 generator fits and 390 classifier fits. Lock one condition per generator by mean validation accuracy, then macro-F1, lower ratio and raw samples in that order. Refit on all training views for 12 generator fits and 15 classifier fits. Report the two controls and three selected conditions on the test set. Retrieve the run using the volume command printed on completion.

## Checks

Install pytest and run `python -m pytest -q`. Tests exercise splits, counts, gradient flow, sampling, duplicate rejection, scheduling, scoring and exact CPU checkpoint recovery. GPU memory, speed and CUDA numerics must be assessed on the pilot hardware.
