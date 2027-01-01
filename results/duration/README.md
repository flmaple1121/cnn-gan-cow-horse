# Does the ResNet train for too long?

**The extra training mostly increases confidence on unfamiliar animals.** From step 100 to 500, test cross-entropy worsened in all 15 paired comparisons (five conditions × three seeds). Test accuracy stayed close to chance. On new viewpoints of the training animals, cross-entropy continued to improve on average in every condition.

With standard augmentation, the classifier reached 100% viewpoint accuracy by step 100. At 500 its test accuracy was 51.22% with 98.64% mean confidence. It recognized every cow view and only 3 of 123 horse predictions across the three seeds. Stopping earlier did not consistently solve that imbalance.

![Accuracy and cross-entropy by step for held-out views and different animals](duration.png)

## Test accuracy on the two different animals

Each cell averages the three full-data refits, each evaluated on 41 cow and 41 horse views. Columns are fixed training iterations. The comparison is exploratory because this test pair was already examined during the [original experiment](../full/README.md).

| Training data | 5 | 10 | 25 | 50 | 100 | 250 | 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real only | 53.66% | 59.35% | 47.56% | 41.87% | 49.59% | 50.00% | 50.00% |
| Standard | 50.00% | 53.25% | 45.12% | 45.12% | 49.59% | 50.41% | 51.22% |
| Standard + GAN | 55.69% | 55.28% | 54.88% | 45.93% | 50.81% | 50.81% | 50.81% |
| Standard + VAE | 53.25% | 57.32% | 51.63% | 47.97% | 50.41% | 50.00% | 50.00% |
| Standard + diffusion | 50.00% | 49.59% | 39.84% | 41.46% | 47.97% | 50.00% | 50.00% |

### Why the highest test mean is unstable

The real-only model at iteration 10 averaged 59.35% accuracy with a sample standard deviation of 15.15 percentage points. One seed accounts for most of the apparent gain. At that same iteration the mean out-of-fold accuracy was just 54.47%.

| Seed | Correct cow views | Correct horse views | Accuracy |
|---|---:|---:|---:|
| 11 | 9/41 | 33/41 | 51.22% |
| 21 | 39/41 | 24/41 | 76.83% |
| 31 | 0/41 | 41/41 | 50.00% |

Early results can also be sensitive to the ResNet's BatchNorm running statistics. At step 25, standard augmentation averaged 60.15% accuracy on the folds' real training images in evaluation mode and 60.57% on held-out views, despite very low training minibatch losses. Both the running statistics and model weights change across these checkpoints. This experiment cannot isolate their effects.

## Viewpoint validation accuracy

| Training data | 5 | 10 | 25 | 50 | 100 | 250 | 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real only | 51.22% | 54.47% | 64.23% | 96.34% | 100% | 100% | 100% |
| Standard | 55.28% | 54.07% | 60.57% | 98.37% | 100% | 100% | 100% |
| Standard + GAN | 58.54% | 57.32% | 60.98% | 96.34% | 100% | 100% | 100% |
| Standard + VAE | 66.67% | 58.54% | 71.95% | 99.59% | 100% | 100% | 100% |
| Standard + diffusion | 52.85% | 55.28% | 67.48% | 99.19% | 99.59% | 100% | 100% |

The [rule committed before launch](https://github.com/flmaple1121/cnn-gan-cow-horse/blob/0bc44b3a9d3b74149cdc2060c5fa1c37565d9e89/cowhorse/duration.py) minimizes mean out-of-fold cross-entropy for each condition, favoring the earlier checkpoint in a tie. It selected **500 for every condition**. Validation holds out viewpoints of cow3 and horse5. Test uses cow8 and horse3. With one animal per class in each split, viewpoint scores cannot identify which checkpoint will transfer best to new individuals.

The test images never enter fitting or checkpoint selection. Training duration is itself a hyperparameter. Choosing a checkpoint because it scores best on these test animals would require new independent animals for an unbiased follow-up evaluation.

## Protocol and verification

- The [Modal run](https://modal.com/apps/flmaple1121/main/ap-RHaXjiuh6Z5r1dbU1VK6fl) ran 18 jobs on A10 GPUs, up to 10 at once, in 150 seconds. Each job trained five classifiers. The 75 fold fits and 15 full-data refits produced 630 checkpoint evaluations.
- Seeds 11, 21 and 31 use the same original split, ResNet initialization procedure, batch size 32, AdamW settings, augmentation and 500-step cosine schedule. Each trajectory was trained once and evaluated after training from seven snapshots. A separately scheduled 10-step cosine run would be a different experiment.
- The original mixed-precision loop counts attempted iterations. At step 500, 70 runs had 500 successful optimizer updates, 18 had 499 and two had 498. The [per-run table](per_run.csv) records actual optimizer steps in `completed` and includes real training-set accuracy and loss in evaluation mode.
- All synthetic groups reuse the raw 25% subset for their exact fold and seed. Each adds eight images per class in validation or ten per class in full-data refits. All source IDs were checked against the archived banks. No generators were trained. [Replay checks](replay.csv) matched both logits exactly for all 2,460 original step-500 predictions.
- Validation pools all 82 out-of-fold predictions per condition and seed before computing metrics. Final refits train on all 82 training views. Mean confidence is the average predicted probability of the chosen class. The [summary](summary.csv) reports accuracy, macro-F1, cross-entropy, confidence and class recalls with sample standard deviations across seeds. Seeds share the same 82 test views.

[Validation-selected results](selected.csv) · [Per-seed scores](per_seed.csv) · [Per-image logits](predictions.csv) · [Job records](jobs.csv)

## Reproduction

The original banks are under `a3441b4970ba9d56acda194b1b8192ca6eccc805` in the private Modal volume `cowhorse-experiments`. This study wrote `0bc44b3a9d3b74149cdc2060c5fa1c37565d9e89/duration/records` and `duration/weights` under the run revision. Each of the 90 weight files maps the seven iteration numbers to model state dictionaries. The report needs only the 18 JSON records plus the repository's original predictions.

```bash
python -m cowhorse.duration_report report_outputs/0bc44b3a9d3b74149cdc2060c5fa1c37565d9e89/duration/records
```

With the original volume available, `modal run --detach modal_app.py::duration --approved` launches a paid run from a clean checkout. Each revision has its own output directory. Completed jobs are skipped within a revision.
