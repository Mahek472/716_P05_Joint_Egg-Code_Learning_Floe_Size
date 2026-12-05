#!/bin/bash
# bash pipeline/run_pipeline.sh <step>, run from the repository root, steps in this order:
#   setup targets rttsic trtargets h1h2 baselineA cache testot train eval report disputes ablations ablreport
#   evalckpt: evaluate the saved models in checkpoints/ (needs only the test data)
set -euo pipefail

DATA=${DATA:-ai4arctic_rtt}
RAW_TRAIN=${RAW_TRAIN:-ai4arctic_raw/nc}
MMSEAICE=${MMSEAICE:-MMSeaIce}
CKPT=${CKPT:-checkpoints/mmseaice_best.pth}
P="--mmseaice $MMSEAICE --checkpoint $CKPT"
T="--rtt-test $DATA/rtt_test --targets targets_test/scenes"
CODE=${CODE:-pipeline}

case "${1:-}" in
setup)
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/bin" sh
    export PATH="$PWD/bin:$PATH"
    uv venv venv --python python3
    source venv/bin/activate
    uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    uv pip install -r requirements.txt
    [ -d "$MMSEAICE" ] || git clone https://github.com/echonax07/MMSeaIce.git "$MMSEAICE"
    git -C "$MMSEAICE" checkout 01c7730565712f58b1ebe8049972379a9f0a0dce
    python -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available())"
    ;;
targets)
    SLURM_CPUS_PER_TASK=8 python $CODE/preprocess_eggcode.py --data $DATA/raw_test --rtt $DATA/rtt_test --out targets_test
    ;;
rttsic)
    python $CODE/export_rtt_sic.py --rtt $DATA/rtt_train --out rtt_sic
    ;;
trtargets)
    SLURM_CPUS_PER_TASK=8 python $CODE/preprocess_eggcode.py --data "$RAW_TRAIN" --rtt rtt_sic --out eggcode_targets
    ;;
h1h2)
    python analysis/egg_code_full.py --data "$RAW_TRAIN" --out results/h1h2_512
    ;;
baselineA)
    python $CODE/baseline_a_mmseaice.py $P --rtt-test $DATA/rtt_test --targets targets_test/scenes --out baseline_a
    ;;
cache)
    python $CODE/train_bc.py cache $P --rtt-train $DATA/rtt_train --targets eggcode_targets/scenes \
        --out cache_train.pkl --workers 24
    ;;
testot)
    (cd $CODE && python test_ot.py)
    ;;
train)
    C="--cache cache_train.pkl $P"
    python $CODE/train_bc.py train --variant B $C --out runs/B  --iters 15000 | tee runs_B.log
    python $CODE/train_bc.py train --variant C $C --out runs/C  --iters 15000 | tee runs_C.log
    S="--w-sic 5 --iters 3000 --eval-every 250"
    python $CODE/train_bc.py train --variant B $C --out runs/B2 $S | tee runs_B2.log
    python $CODE/train_bc.py train --variant C $C --out runs/C2 $S | tee runs_C2.log
    python $CODE/train_bc.py train --variant D $C --out runs/D2 $S | tee runs_D2.log
    python $CODE/train_bc.py train --variant D $C --out runs/D3 $S --ot-hard | tee runs_D3.log
    ;;
eval)
    # B, C: best validation loss; 3k-iteration runs: last checkpoint
    for m in A B C B2 C2 D2 D3; do
        case $m in A) M="";; B|C) M="--model runs/$m/best.pt";; *) M="--model runs/$m/last.pt";; esac
        python $CODE/train_bc.py eval --variant ${m:0:1} $M $P $T --out eval_$m.json --save-dir evaldir_$m > eval_$m.txt 2>&1
        echo "$m done"
    done
    ;;
report)
    # summary tables (results/report_summary.txt, results/tables/*.csv) and the result figures
    # (results/figures: composition_error, class_shares, training_curves, systematic_shifts, maps_*)
    E=""; Dd=""; R=""
    for m in A B C B2 C2 D2 D3; do E="$E --eval $m=eval_$m.json"; Dd="$Dd --dir $m=evaldir_$m"; done
    for m in B C B2 C2 D2 D3; do R="$R --run $m=results/logs/history_$m.json"; done
    python $CODE/make_report.py $E $Dd $R --pair B:C --pair B2:C2 --pair C2:D2 --pair C2:D3 --pair D2:D3 --pair A:C2 \
        --maps A,C2,D3 --fig-dir results/figures --table-dir results/tables | tee results/report_summary.txt
    ;;
disputes)
    for c in SOD FLOE; do
        python $CODE/disputes.py --rtt-test $DATA/rtt_test --raw-test $DATA/raw_test \
            --dir A=evaldir_A --dir C2=evaldir_C2 --dir D3=evaldir_D3 --chart $c | tee results/disputes_${c,,}.txt
    done
    ;;
ablations)
    (cd $CODE && python test_ablation.py)
    C="--cache cache_train.pkl $P"
    S="--w-sic 5 --iters 3000 --eval-every 250"
    python $CODE/train_bc.py train --variant F $C --out runs/F2    $S                 | tee runs_F2.log
    python $CODE/train_bc.py train --variant C $C --out runs/C2E   $S --w-emd 1       | tee runs_C2E.log
    python $CODE/train_bc.py train --variant C $C --out runs/C2CIS $S --service CIS   | tee runs_C2CIS.log
    python $CODE/train_bc.py train --variant C $C --out runs/C2DMI $S --service DMI   | tee runs_C2DMI.log
    for m in F2 C2E C2CIS C2DMI; do
        python $CODE/train_bc.py eval --variant ${m:0:1} --model runs/$m/last.pt $P $T --out eval_$m.json --save-dir evaldir_$m > eval_$m.txt 2>&1
        echo "$m done"
    done
    ;;
ablreport)
    # the same for the ablations: results/ablations_summary.txt, results/tables/ablations_*.csv,
    # results/figures/ablations_*.png (ablations_composition_error.png = README Fig. 7)
    E=""; Dd=""; R=""
    for m in A C2 D3 F2 C2E C2CIS C2DMI; do E="$E --eval $m=eval_$m.json"; Dd="$Dd --dir $m=evaldir_$m"; done
    for m in C2 F2 C2E C2CIS C2DMI; do R="$R --run $m=results/logs/history_$m.json"; done
    python $CODE/make_report.py $E $Dd $R --pair C2:F2 --pair C2:C2E --pair C2:C2CIS --pair C2:C2DMI \
        --maps C2,F2,C2E --fig-dir results/figures --fig-prefix ablations_ --table-dir results/tables \
        | tee results/ablations_summary.txt
    ;;
evalckpt)
    for m in A B C B2 C2 D2 D3 F2 C2E C2CIS C2DMI; do
        [ $m = A ] && M="" || M="--model checkpoints/$m.pt"
        python $CODE/train_bc.py eval --variant ${m:0:1} $M $P $T --out eval_$m.json --save-dir evaldir_$m > eval_$m.txt 2>&1
        echo "$m done"
    done
    ;;
*)
    sed -n '2,4p' "$0"; exit 1 ;;
esac
