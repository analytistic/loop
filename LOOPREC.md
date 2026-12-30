# LoopRec on Amazon Software

Run the three baselines and a control that keeps earlier items readable after exit. This experiment uses [LoopRec](https://arxiv.org/abs/2610.30128), pinned at [646e5c7](https://github.com/Elpmis117/LoopRec/tree/646e5c7ed161127fb43e488b02f1d1abe09c4c66).

## Single-GPU run

Keep the GPU allocation and CUDA mask set by the scheduler. Run from a new checkout with a CUDA-enabled Python 3.10+ environment. Set PYTHON to its absolute interpreter path if needed. The launcher checks the device and installs missing Python data/test dependencies. Use a local writable disk for the dataset and checkpoints when working on a network filesystem.

```bash
git clone --branch experiment/looprec-software --single-branch https://github.com/analytistic/loop.git looprec-software
cd looprec-software
bash run_looprec.sh
```

The launcher initializes only the LoopRec submodule. It downloads the [Software reviews](https://amazon-reviews-2023.github.io/), checks the archive SHA256, and runs both official preprocessing stages. Set LOOPREC_DATA_ROOT to reuse a directory containing raw/Software or processed_clean_v3_rearec/Software. On the standard Software split there are 11,597 training sequences, 11,645 validation rows and 1,036 test rows. The code uses the released time split, even though the paper describes leave-one-out. Full-sequence loss supervises all valid next-item positions. The three counts in paper Table 2 match. These settings reproduce the public templates with a 1,024 batch from Appendix A.2, without a grid search.

The default order is adaptive, memory, fixed, sasrec for each of 42, 73, 137, 202 and 3407. This is 20 independent fits. Change SEEDS or ARMS only to schedule a subset. The default output directory is runs/looprec_cuda. Set LOOPREC_OUT to put checkpoints elsewhere. Re-running the same command resumes the latest completed epoch and skips finished runs. Use a new folder for a different configuration. Do not run multiple commands writing the same folder.

```bash
bash run_looprec.sh check
bash run_looprec.sh prepare
SEEDS=42 bash run_looprec.sh
bash run_looprec.sh report
```

## What the controls measure

- **sasrec** uses the official two-layer SASRec.
- **fixed** reuses the same two SASRec layers three times. This implements the Table 5 description of the sequence-level control. There is no separate training entry for this baseline in the release.
- **adaptive** uses official LoopRec L2R3 with item-dependent routing. Tokens that have exited are omitted from later attention.
- **memory** keeps the same trainable parameters and the same warmup and routing objective. The last recursive state of each exited token remains visible to later causal queries. Each sublayer block restores inactive positions before the next layer. The state is frozen across depth but remains differentiable as context. This version uses dense attention. It measures ranking quality and is not an efficiency comparison.
- **replay** reuses the best adaptive checkpoint, caching router logits and replaying them exactly, including readout weights, on the same test rows with changed visibility. It requires no training. The recorded coverage counts rows where an earlier position exited before the final query. A low count limits what the intervention can detect. Dense and packed implementations can differ numerically.

Two more evaluations reuse the adaptive checkpoint without retraining. The upstream router scales the residual even when a token exits immediately. In the formulas below, x is the input to the shared block, h1 is its first output, and p1 is the first exit probability.

- **first_gate** stops all positions after one block and uses LayerNorm(x + p1 h1). The report checks that logits match the original on rows where the final query already exited at one. Adaptive minus first_gate measures the effect of allowing continuation, including the deeper exit weight.
- **first_unit** uses the upstream one-pass path LayerNorm(x + h1). First_gate minus first_unit measures the effect of scaling the first output. Both comparisons concern inference with the same weights. Neither tests how training with one pass would change them.

The main paired comparison is memory minus adaptive. Replay helps distinguish changes in the use of history from adaptation during training. The fixed comparison also changes architectural details such as layer normalization and readout, so it cannot isolate the effect of the router by itself.

## Outputs

Training uses Adam, up to 100 epochs with early stopping on validation NDCG@20, patience 10. Every epoch records training loss, validation metrics and training depth fractions where applicable. Progress and the best checkpoint are saved separately. The final test loads the latest checkpoint tied at the best rounded validation NDCG@20, following the upstream save rule. All arms use the same 50 positions and full-catalog evaluation.

- Software/seedN/ARM/result.json contains the selected epoch and full test metrics. history.json contains the learning curve. best.pt and last.pt stay local.
- Software/summary.csv gives the per-seed results. Software/paired.json gives unrounded test means, per-seed differences, coverage and paired 95% intervals. Intervals resample test users 2,000 times, keeping all rows and all seeds together. They do not represent uncertainty over retraining.
- Report per-seed and mean NDCG@20 and MRR@20, the paired differences, and how many test rows were exposed in replay. Coverage includes depths of the final query and of all non-padding positions, plus counts of improved, worsened and unchanged NDCG@20 rows. An unchanged score can also mean both ranks missed the top 20. Keep weights, raw examples and per-row predictions on the machine.

For an MPS run, set DEVICE=mps. Use ARMS="adaptive fixed sasrec" and SEEDS=42 for just the three baseline models.
