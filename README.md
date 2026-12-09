# When do Waterbirds classifiers start using the background?

Train a bird classifier on Waterbirds, where waterbirds usually appear on water and landbirds usually appear on land. At several points in training, ask two questions. How much accuracy does the model lose when the background conflicts with the bird label? Can a new classifier head recover that accuracy from the features already learned, and how much more does updating the whole network help?

## 1. Prepare the four groups

Use the released Waterbirds-95 images and official split. Read the bird label (`y`), background (`place`), image path and split from `metadata.csv`. Count all four bird × background groups in each split. Check that every image resolves, IDs are disjoint across splits, and the training counts reproduce the expected background skew. Save the counts and split assignments before training. [Official Waterbirds data and split description](https://github.com/kohpangwei/group_DRO#waterbirds)

| Data | Purpose |
|---|---|
| Official training set | Train the baseline on its original, skewed distribution. |
| Half of each official validation group | Build the correction set. Sample as many unique images from each group as the smallest available group. |
| Remaining half of each validation group | Monitor baseline trajectories and select correction settings. |
| Official test set | Evaluate all prespecified checkpoints and methods once the protocol is locked. |

Use split seed 42, assign odd extra images to monitoring, and keep the same manifest across methods, checkpoints and training seeds. Exclude unused correction-pool images from monitoring.

## 2. Capture the training trajectory

Start with an ImageNet-pretrained ResNet-18 and a fresh two-class head. Train with ordinary cross-entropy, uniform image sampling, SGD with momentum 0.9, learning rate 0.01, weight decay 0.0001 and batch size 64. Use 224-pixel inputs, ImageNet normalization and deterministic resize/center crop for evaluation. These settings were used for baseline training across three random seeds: 0, 1 and 2.

Save checkpoints at epochs **0, 1, 2, 5, 10 and 20**, and evaluate the baseline on monitoring data after each epoch. Epoch 0 measures what the pretrained features already support after correction. Its untreated head is random. For each bird class, plot accuracy on its usual and unusual background. A widening gap can occur even while accuracy on both groups improves.

## 3. Compare three models at each checkpoint

| Arm | Starting state | Update |
|---|---|---|
| Untreated baseline | Saved checkpoint | Evaluate the original classifier directly. |
| Last-layer retraining | Checkpoint backbone and a fresh linear head | Train the head. Freeze backbone weights and batch-normalization statistics. |
| Full-network fine-tuning | Same backbone and identical fresh head as the head-only arm | Train the head and backbone. Keep batch-normalization running statistics fixed in both arms to isolate parameter updates. |

Use identical balanced images, batch order, deterministic preprocessing and 20 correction epochs in both trained arms. Use SGD with the baseline momentum, weight decay and batch size. We evaluated head learning rates of 0.001 and 0.01 in both arms after encountering numerical instability with larger learning rates. The selected learning rate was 0.001 for last-layer retraining and 0.01 for full-network fine-tuning. For full fine-tuning, use one tenth of the head rate for the backbone. Select one rate per arm using mean monitoring worst-group accuracy across checkpoints and seeds at correction epoch 20. Break ties toward the lower rate. This gives each arm the same tuning budget and keeps its recipe fixed across stages. The head-only arm adapts the idea of fitting a classifier on balanced examples. [Last-layer retraining paper and implementation](https://github.com/PolinaKirichenko/deep_feature_reweighting)

**Run budget:** 3 baseline training runs, 18 saved checkpoints and 72 short correction fits (6 checkpoints × 3 seeds × 2 trained arms × 2 learning rates). Reuse the selected fits for final evaluation.

## 4. Decide what the results show

| Question | Measure and interpretation |
|---|---|
| When does the background gap appear? | Within each bird class, subtract unusual-background accuracy from usual-background accuracy. Average the two signed gaps with equal class weights. Plot this gap by epoch and retain both class-specific curves so opposing effects are visible. |
| When can the existing features support a more robust classifier? | Primary outcome is worst-group accuracy, the minimum of the four group accuracies. At each checkpoint, subtract the untouched baseline from head-only accuracy within each seed. Positive gains show what a new head can recover using fixed features. |
| When does updating the backbone help? | Compute full-network minus head-only worst-group accuracy for the same checkpoint and seed. The prespecified stage comparison is this difference at epoch 20 minus the difference at epoch 1. A positive value means the advantage of full tuning grew over training. |

Report differences in percentage points. Show all three paired seed values and their mean for the stage comparison. Report all four group accuracies, group sample sizes and the train-proportion-weighted average accuracy alongside worst-group accuracy. A narrower gap accompanied by declining accuracy on the usual background alone is weak evidence of better bird recognition. Group gaps measure an association with background. Establishing that a background change caused a prediction change would require evaluating the same bird on paired backgrounds.

## 5. Execute and report

1. **Audit the data.** Produce the split manifest and four-group count table.
2. **Pilot one checkpoint.** Run seed 0 through epoch 1 and exercise all three arms on monitoring data. Verify that head-only training changes the head while backbone weights and running statistics remain identical. Confirm full tuning changes a backbone weight. Record runtime to estimate the remaining budget.
3. **Run the matrix.** Preserve the pilot only if its configuration matches the final protocol. Save checkpoint, seed, method, hyperparameters, image ID, group, true label and prediction for each evaluation.
4. **Report two figures and one table.** Plot the baseline background gap over training and the paired worst-group gains by checkpoint. Tabulate group accuracies, denominators and weighted average accuracy for all three arms at epochs 1 and 20. Report the stage comparison even when its direction differs across seeds.

## Running the implementation

Use Python 3.10 or newer. In a virtual environment, install `requirements.txt` with `python -m pip install -r requirements.txt`. Extract the official dataset under `data/waterbirds`, with `metadata.csv` directly inside that folder. Run commands from this repository. The first baseline run downloads ImageNet weights through torchvision unless they are already cached.

```sh
python waterbirds.py audit --data data/waterbirds
python waterbirds.py pilot --data data/waterbirds
python waterbirds.py train --data data/waterbirds
python waterbirds.py evaluate --data data/waterbirds
python waterbirds.py report --data data/waterbirds
```

The default output directory is `runs/waterbirds`. Use the same `--out` for all five commands in an experiment. The pilot is independent of the matrix. Each phase creates its own directory and refuses to overwrite it. To retry an interrupted phase, move its incomplete directory aside first. Use a new output root for a changed protocol. Budget approximately 4 GB for model weights in addition to the dataset. GPU selection is automatic; `--device cpu`, `--device cuda` and `--device mps` select a device explicitly.

The pilot writes its timing to `pilot/pilot_summary.json`. Training saves monitoring predictions and writes `matrix/locked.json` after selecting the rates. Evaluation reads that lock and saves held-out scores and per-image predictions in `test/`. Reporting produces `report/background_gap.png` from monitoring data, `report/correction_gains.png` from held-out data, and CSVs for the paired stage comparison and group-level results. Faint lines in the figures show individual seeds. Bold lines show their means.

## Experimental Environment

The experiments were conducted using Kaggle and Google Colab.

- `notebooks/kaggle_training.ipynb`: Reproduction notebook for baseline training and corrective training.
- `notebooks/colab_evaluation.ipynb`: Reproduction notebook for evaluation and result generation.
- `results/`: Experimental CSV files.
- `results/figures/`: Figures included in the final report.

The notebooks document the experimental workflow and were reconstructed for reproducibility.

## Final Results

The following results are averaged across three random seeds at baseline epoch 20.

| Method | Worst-Group Accuracy | Weighted Accuracy |
|---|---:|---:|
| ERM Baseline | 59.97% | 97.24% |
| Last-Layer Retraining | 87.42% | 93.81% |
| Full-Network Fine-Tuning | 88.04% | 93.48% |

Last-layer retraining improved worst-group accuracy by 27.45 percentage points, while full-network fine-tuning improved it by 28.07 percentage points.

Our results suggest that most of the robustness improvement can be achieved by retraining the classifier without updating the entire network.

## Authors

- Sruthi Dacherla
- Shaury Gautam

University of Virginia

CS 6316: Machine Learning, Fall 2026
