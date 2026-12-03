# Joint egg-code learning for sea ice floe size

Ice charts describe each polygon with an egg code: up to three ice types, each with its own partial
concentration, stage of development (SOD) and floe size (FLOE). The AI4Arctic / AutoICE labels keep
only the dominant class per polygon (65% rule) or mask it. This project measures what that discards
and trains models on the full egg-code proportions, including the joint stage x floe pairing.

- **H1:** dominant labels discard much of the stage and floe information, including the
  stage-floe pairing, which separate SOD and FLOE labels cannot recover.
- **H2:** cake, small and medium floes are under-represented in the dominant labels.

![From ice chart to training label](results/figures/egg_code_information_loss.png)

*From ice chart to training label. P1 keeps a label but ignores the minor component, P2 is
relabelled as a different class, and P3 is masked because no class reaches 65%.*

## Label analysis (512 training scenes, 496 with ice)

| % of ice area | CIS | DMI | All |
|---|---|---|---|
| ice concentration ignored by the dominant label | 23.8 | 33.4 | 30.6 |
| FLOE label available (65% rule) | 73.6 | 65.6 | 67.9 |
| egg code has a floe class | 92.7 | 89.5 | 90.4 |
| stage-floe pairing unrecoverable from separate labels | 30.6 | 58.9 | 50.7 |

Stage explains only 12% of floe-size entropy (H(F|S)/H(F) = 0.88). In DMI charts only 25-33% of
cake, small, medium and big floe ice keeps its own FLOE label, while 89% of vast ice does.

![Label coverage](results/h1h2_512/figures/fig2_label_coverage.png)

*Share of ice area with a training label: dominant-class labels vs. the full egg code.*

![Floe size given stage](results/h1h2_512/figures/fig1_floe_given_stage.png)

*Floe size given stage, P(F|S): thin first-year and young ice spread over all floe sizes, so stage
does not determine floe size.*

![Floe label fate](results/h1h2_512/figures/fig4_floe_label_fate.png)

*What happens to each floe class's ice under the dominant FLOE label: kept, relabelled or masked.*

## Models

All models use the MMSeaIce network (16 input channels, 800 m pixels) and differ only in training
targets.

| | Training targets |
|---|---|
| A | dominant labels (pretrained MMSeaIce, inference only) |
| B | egg-code stage and floe proportions, separate heads (polygon-average KL) |
| C | joint 31-class head (water + 5 stages x 6 floe sizes) + marginal losses |
| D | C + optimal-transport pseudo-labels per polygon (D2 soft, D3 hard) |

B and C: 15k iterations. B2, C2, D2, D3 and the ablations: 3k iterations, SIC loss weight 5.

## Results (20 AutoICE test scenes)

Polygon composition error (L1, ice-area weighted, lower is better):

| | A | B | C | B2 | C2 | D2 | D3 |
|---|---|---|---|---|---|---|---|
| SOD | 0.443 | 0.433 | 0.432 | 0.444 | 0.427 | 0.423 | **0.415** |
| FLOE | 0.974 | 0.913 | 0.902 | 0.942 | 0.896 | 0.878 | **0.872** |
| JOINT | 1.161 | 1.187 | 1.142 | 1.187 | 1.121 | 1.099 | **1.089** |
| JOINT, pairing unrecoverable | 1.370 | 1.375 | 1.314 | 1.342 | 1.304 | 1.287 | **1.283** |

- C - B on unrecoverable polygons: -0.061, 95% CI [-0.120, -0.011] (paired bootstrap over scenes).
- D3 - C2 joint: -0.032, [-0.048, -0.014].
- Official AutoICE score (ice-conditional decision): A 85.6, C2 85.8, D3 85.4. Our A with plain
  argmax gives 86.5 (published 86.3).

![Composition error](results/figures/composition_error.png)

*Polygon composition error per model, split by whether the stage-floe pairing is recoverable from
separate labels.*

![Class shares](results/figures/class_shares.png)

*Share of test ice per class: egg code vs. each model. All models still predict too much big ice
and too little vast and cake ice.*

Ablations of C2:

| | C2 | F2 (factorised) | C2E (+EMD) | C2CIS | C2DMI |
|---|---|---|---|---|---|
| JOINT, all test scenes | 1.121 | 1.153 | 1.111 | 1.218 | 1.325 |
| JOINT, CIS scenes | 1.082 | 1.128 | 1.069 | 1.028 | 1.391 |
| JOINT, DMI scenes | 1.208 | 1.209 | 1.205 | 1.644 | 1.177 |
| official score, all | 85.8 | 85.7 | 85.7 | 84.2 | 84.4 |

![Ablations](results/figures/ablations_composition_error.png)

*Ablations: the factorised head (F2) and the EMD penalty (C2E) change little; single-service
models are best on their own service and worst on the other.*

## Layout

```
data/       dataset download scripts (Figshare)
analysis/   H1/H2 label analysis (egg_code_full.py, Slurm job)
pipeline/   egg-code targets, baseline A, training and evaluation, tests
            run_pipeline.sh has every command used for the results
checkpoints/ trained weights of every model (B.pt ... C2DMI.pt) and the pretrained MMSeaIce weights
results/    evaluation JSONs, figures, training logs, H1/H2 tables
```

## Reproducing the results

There are three levels: rebuilding the tables from the saved outputs in `results/` (minutes, no
data), evaluating the saved models in `checkpoints/` (test data only, ~13 GB), or retraining
everything from the raw data (GPU, ~340 GB).

### Level 1: from the saved outputs (no data, no GPU)

```
pip install torch numpy pandas xarray matplotlib     # the CPU build of torch is enough

# H1/H2 tables and figures, from the saved per-component table (components.csv.gz)
python analysis/egg_code_full.py --data none --out results/h1h2_512

# official scores, composition errors and paired bootstrap, from the saved eval JSONs
cd results
E="A=eval_A.json B=eval_B.json C=eval_C.json B2=eval_B2.json C2=eval_C2.json D2=eval_D2.json D3=eval_D3.json"
for pr in "B C" "B2 C2" "C2 D2" "C2 D3" "D2 D3" "A C2"; do python ../pipeline/train_bc.py compare $E --pair $pr; done
E="C2=eval_C2.json F2=eval_F2.json C2E=eval_C2E.json C2CIS=eval_C2CIS.json C2DMI=eval_C2DMI.json"
for pr in "C2 F2" "C2 C2E" "C2 C2CIS" "C2 C2DMI"; do python ../pipeline/train_bc.py compare $E --pair $pr; done
```

This prints the official scores, composition errors and paired bootstrap over all test scenes.
Per-service scores are in each JSON under the keys `CIS` and `DMI`.

### Level 2: evaluate the saved models

`checkpoints/` has the weights used for every reported number: `B.pt` and `C.pt` (best validation
loss) and the final iteration of `B2`, `C2`, `D2`, `D3`, `F2`, `C2E`, `C2CIS`, `C2DMI`.

```
bash pipeline/run_pipeline.sh setup
bash data/download_rtt_plain.sh ai4arctic_rtt     # stop after rtt_test/ and raw_test/ are done
export DATA=ai4arctic_rtt
bash pipeline/run_pipeline.sh targets
bash pipeline/run_pipeline.sh evalckpt            # eval_<model>.json and evaldir_<model>/ for all 11 models
bash pipeline/run_pipeline.sh report              # results/compare_main.txt
bash pipeline/run_pipeline.sh ablreport           # results/compare_ablations.txt
bash pipeline/run_pipeline.sh disputes
```

`download_rtt_plain.sh` fetches the test sets first; the training files can be skipped (Ctrl+C) for
this level. Evaluation runs on a CPU too, slowly.

### Level 3: retrain from the raw data

**Requirements.** Linux, Python 3.11-3.12, a CUDA GPU (we used one NVIDIA L4, 24 GB), ~16 GB RAM,
~340 GB disk. The H1/H2 analysis and the egg-code targets need only CPUs and were run as Slurm jobs.

1. **Data** (Buus-Hinkler et al. 2022, [doi:10.11583/DTU.21284967](https://doi.org/10.11583/DTU.21284967)):
   ```
   sbatch data/download_ai4arctic.sh                    # raw scenes with egg codes, 261 GB
   bash data/download_rtt_plain.sh ai4arctic_rtt        # ready-to-train train/test + raw test, ~73 GB
   ```
   The Slurm scripts use `/share/$GROUP/$USER/...` and `#SBATCH --account=YOUR_ALLOCATION`; edit
   these for your cluster. The download prints the expected count (512 scenes: 197 CIS, 315 DMI).
2. **Environment:** `bash pipeline/run_pipeline.sh setup` creates `venv/`, installs PyTorch (CUDA
   12.4) and `requirements.txt`, and clones MMSeaIce (https://github.com/echonax07/MMSeaIce) at
   commit `01c7730`. Only its `unet.py` is used. MMSeaIce has no license, so its code is not
   included here.
3. **Checkpoint:** all models start from the pretrained MMSeaIce weights in
   `checkpoints/mmseaice_best.pth` (the default for `CKPT`).
4. **Run** each step from the repository root, in this order:
   ```
   source venv/bin/activate
   export DATA=ai4arctic_rtt RAW_TRAIN=ai4arctic_raw/nc MMSEAICE=MMSeaIce
   bash pipeline/run_pipeline.sh <step>
   ```

| Step | What it does | Output |
|---|---|---|
| `targets` | egg-code targets for the 20 test scenes, aligned to the RTT grid | `targets_test/scenes/` |
| `rttsic` | SIC-only copies of the RTT training charts (for the grid check) | `rtt_sic/` |
| `trtargets` | egg-code targets for the 512 training scenes | `eggcode_targets/scenes/` |
| `h1h2` | H1/H2 label analysis | `results/h1h2_512/` |
| `baselineA` | pretrained MMSeaIce on the test set (official scores) | `baseline_a/` |
| `cache` | training inputs at x10 downsampling in one file (~4 GB) | `cache_train.pkl` |
| `testot` | self-test of the OT pseudo-labels (prints `PASSED`) | |
| `train` | B, C (15k it.), B2, C2, D2, D3 (3k it.) | `runs/<model>/`, `runs_<model>.log` |
| `eval` | all models on the 20 test scenes | `eval_<model>.json`, `evaldir_<model>/` |
| `report` | official scores, composition errors, paired bootstrap | `results/compare_main.txt` |
| `disputes` | where all models agree with each other but not with the chart | `results/disputes_{sod,floe}.txt` |
| `ablations` | self-test, then train and evaluate F2, C2E, C2CIS, C2DMI | `runs/`, `eval_<model>.json` |
| `ablreport` | the same for the ablations | `results/compare_ablations.txt` |

A 3k-iteration run takes about 11 minutes on the L4 and a 15k-iteration run about 52 minutes. Every
model was trained once with `--seed 0`. GPU training is not bit-exact, so a rerun gives numbers
close to, but not identical with, the saved ones.

## References

- Buus-Hinkler, J., et al. (2022). AI4Arctic Sea Ice Challenge Dataset. DTU.
- Stokholm, A., et al. (2024). The AutoICE Challenge. *The Cryosphere* 18, 3471-3494.
- Chen, X., et al. (2024). MMSeaIce: a collection of techniques for improving sea ice mapping with a multi-task model. *The Cryosphere* 18, 1621-1632.
- Alkaee Taleghan, S., et al. (2026). Multi-label proportion learning for sea ice stage of development. arXiv:2609.16347.
- Learning crop type mapping from regional label proportions in large-scale SAR and optical imagery (2022). arXiv:2208.11607.
- Hou, L., Yu, C.-P., Samaras, D. (2016). Squared earth mover's distance-based loss. arXiv:1611.05916.
