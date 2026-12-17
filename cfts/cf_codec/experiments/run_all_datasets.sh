#!/usr/bin/env bash
# CoDec ablation + baseline comparison over the benchmark suite for one or more
# run seeds, then the cross-dataset analysis (mean ± std over the seeds).
# A (dataset, seed) step whose summary.csv already exists is skipped.
#
# Usage:
#   ./run_all_datasets.sh [--only cbf,fruitflies] [--seeds 13,14,15,16,17] [--jobs 12]
#                         [--force] [--no-analysis] [--ablation-only] [extra args for both scripts]
#   ./run_all_datasets.sh --only heartbeat --model disjointcnn --standardize --train-batch-size 32
#
# --jobs N runs N (dataset, seed) jobs at once, slowest datasets first, spread
# over the visible GPUs; logs go to results/logs/<dataset>[_<model tag>]_seed<seed>.log.
# Extra args (e.g. --model, --standardize, --train-batch-size, --train-epochs,
# --max-search-samples) go to both scripts. ABLATION_N / COMPARE_N override --n-samples.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHON="${PYTHON:-python}"

# slowest first, so long jobs start early
DATASETS=(Heartbeat FruitFlies FaultDetectionA Cricket FordA Yoga ECG5000 TwoPatterns CBF)
SEEDS=(13); JOBS=1; FORCE=0; ANALYSIS=1; STEPS=both; EXTRA=(); TAG=simplecnn; STD=""; BS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) IFS=',' read -ra want <<< "${2,,}"; selected=()
                for d in "${DATASETS[@]}"; do [[ " ${want[*]} " == *" ${d,,} "* ]] && selected+=("$d"); done
                DATASETS=("${selected[@]}"); shift 2 ;;
        --seeds) IFS=',' read -ra SEEDS <<< "$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --no-analysis) ANALYSIS=0; shift ;;
        --ablation-only) STEPS=ablation; shift ;;  # skip compare_ucr.py
        --model) TAG="$2"; EXTRA+=("$1" "$2"); shift 2 ;;
        --standardize) STD="_std"; EXTRA+=("$1"); shift ;;
        --train-batch-size) [[ "$2" != 256 ]] && BS="_bs$2"; EXTRA+=("$1" "$2"); shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
TAG="$TAG$STD$BS"  # must match common.model_tag()
export SUFFIX=$([[ "$TAG" == simplecnn ]] && echo "" || echo "_$TAG") FORCE STEPS EXTRA_ARGS="${EXTRA[*]}"
N_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
mkdir -p results/logs

run_job() {  # dataset seed gpu
    local d=$1 seed=$2 gpu=$3 kind script n
    for step in "codec_ablation decomposition_compare_ucr.py ${ABLATION_N:-}" "baseline_compare compare_ucr.py ${COMPARE_N:-}"; do
        read -r kind script n <<< "$step"
        [[ "$STEPS" == ablation && "$kind" == baseline_compare ]] && continue
        local summary="results/${d,,}_${kind}${SUFFIX}/seed${seed}/summary.csv"
        if [[ "$FORCE" -eq 0 && -f "$summary" ]]; then echo "[$d seed $seed $kind] skipped, $summary exists"; continue; fi
        echo "=== [$d seed $seed $kind] $(date +%T)"
        CUDA_VISIBLE_DEVICES=$gpu "$PYTHON" "$script" --dataset "$d" --seed "$seed" ${n:+--n-samples "$n"} $EXTRA_ARGS \
            || { echo "FAILED [$d seed $seed $kind]"; return 1; }
    done
}
export -f run_job

# The GPU comes from xargs' slot number (unique among running jobs), so the running jobs
# are always spread evenly over the GPUs, never stacked on one as round-robin by job index does.
export N_GPUS
for d in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "$d $seed"
    done
done | xargs -P "$JOBS" -L 1 --process-slot-var=SLOT bash -c 'run_job "$0" "$1" $(( N_GPUS > 0 ? SLOT % N_GPUS : 0 )) > "results/logs/${0,,}${SUFFIX}_seed$1.log" 2>&1; tail -n 1 "results/logs/${0,,}${SUFFIX}_seed$1.log"'

[[ "$ANALYSIS" -eq 1 ]] && "$PYTHON" analyze.py --model-tag "$TAG"
echo "All done."
