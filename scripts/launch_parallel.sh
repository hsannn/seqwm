#!/bin/bash
# Max-parallel experiment: 8 workers across 2 GPUs
# GPU 0 (3 workers): main experiment (200 queries), 1 per mode
# GPU 1 (5 workers): sweep (50 queries), 1 per gamma value

set -e
cd /scratch2/sunny5574/SequentialWM

PYTHON=/home/sunny5574/miniconda3/envs/agentmark/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_OUT="output/main_${TIMESTAMP}"
SWEEP_OUT="output/sweep_gamma_${TIMESTAMP}"

mkdir -p logs "$MAIN_OUT" "$SWEEP_OUT"

echo "=========================================="
echo " SequentialWM Max-Parallel Launch"
echo " Timestamp: $TIMESTAMP"
echo " Time: $(date)"
echo "=========================================="

# --- GPU 0: Main experiment (200 queries) ---
echo "[GPU 0] baseline..."
CUDA_VISIBLE_DEVICES=0 $PYTHON run_experiment.py \
    --config configs/main_react.json --output-dir "${MAIN_OUT}" --modes baseline \
    > logs/gpu0_baseline.log 2>&1 &

echo "[GPU 0] multi_channel..."
CUDA_VISIBLE_DEVICES=0 $PYTHON run_experiment.py \
    --config configs/main_react.json --output-dir "${MAIN_OUT}" --modes multi_channel \
    > logs/gpu0_mc.log 2>&1 &

echo "[GPU 0] watermark..."
CUDA_VISIBLE_DEVICES=0 $PYTHON run_experiment.py \
    --config configs/main_react.json --output-dir "${MAIN_OUT}" --modes watermark \
    > logs/gpu0_wm.log 2>&1 &

# --- GPU 1: Sweep (50 queries each, all gammas parallel) ---
for GAMMA in 0.5 1.0 1.5 2.0 3.0; do
    echo "[GPU 1] gamma=${GAMMA}..."
    # Create config for this gamma
    CFG="${SWEEP_OUT}/config_gamma_${GAMMA}.json"
    $PYTHON -c "
import json
with open('configs/sweep_react.json') as f: cfg = json.load(f)
cfg['watermark']['gamma_mc'] = ${GAMMA}
with open('${CFG}', 'w') as f: json.dump(cfg, f, indent=2)
"
    CUDA_VISIBLE_DEVICES=1 $PYTHON run_experiment.py \
        --config "${CFG}" --output-dir "${SWEEP_OUT}/gamma_${GAMMA}" --modes baseline multi_channel \
        > logs/gpu1_gamma_${GAMMA}.log 2>&1 &
done

echo ""
echo "8 workers launched. Waiting..."
wait
echo ""
echo "=========================================="
echo " All experiments completed: $(date)"
echo "=========================================="
