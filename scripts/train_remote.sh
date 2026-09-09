#!/usr/bin/env bash
# Remote training script for Angriffskrieg CTM
#
# Server: root@<SERVER_IP_REDACTED> -p 10924 (password: <your-password>)
#         2xRTX 3080 10GB, 31GB RAM, Ubuntu 22.04
#         Torch 2.2.2 (CUDA 12.1), Python 3.11.7
#
# Usage:
#   ./scripts/train_remote.sh test    — Run all tests on remote (Python + C++)
#   ./scripts/train_remote.sh sync    — Sync local code to remote via rsync
#   ./scripts/train_remote.sh train   — Start training on remote
#   ./scripts/train_remote.sh watch   — Follow training log on remote
#   ./scripts/train_remote.sh gpu     — Check GPU status on remote
#
# Environment:
#   SSH_HOST, SSH_PORT, SSH_PASS — override server connection (defaults below)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# ---- Server configuration (override via env) ----
SSH_HOST="${SSH_HOST:-root@<SERVER_IP_REDACTED>}"
SSH_PORT="${SSH_PORT:-10924}"
SSH_PASS="${SSH_PASS:-<your-password>}"
SSH_DEST="${SSH_HOST}:${SSH_PORT}"
SERVER_PROJECT_DIR="/root/Angriffskrieg/"

usage() {
    echo "Usage: $0 {test|sync|train|train-v2|watch|watch-v2|gpu|status}"
    echo ""
    echo "Commands:"
    echo "  test      Run all tests on remote (Python pytest + C++ ctest)"
    echo "  sync      Rsync local code to remote server"
    echo "  train     Start V1 training on remote (in tmux session)"
    echo "  train-v2  Start V2 training on remote (in tmux session)"
    echo "  watch     Follow V1 training log from remote"
    echo "  watch-v2  Follow V2 training log from remote"
    echo "  gpu       Show GPU status on remote (nvidia-smi)"
    echo "  status    Show running tmux sessions and GPU usage"
    exit 1
}

# ---- SSH helpers ----
# _ssh <command> — runs a command on remote after cd to project dir
_ssh() {
    sshpass -p "${SSH_PASS}" ssh \
        -o StrictHostKeyChecking=no \
        -p "${SSH_PORT}" \
        "${SSH_HOST}" \
        "cd ${SERVER_PROJECT_DIR} && $*"
}

# _ssh_simple <command> — runs a command on remote without dir prefix
_ssh_simple() {
    sshpass -p "${SSH_PASS}" ssh \
        -o StrictHostKeyChecking=no \
        -p "${SSH_PORT}" \
        "${SSH_HOST}" \
        "$*"
}

# ---- Commands ----

cmd_test() {
    echo "=== Running Python tests on remote ==="
    _ssh \
        PYTHONPATH="${SERVER_PROJECT_DIR}/python:"'${PYTHONPATH:-}' \
        python -m pytest tests/ -v --tb=short \
        2>&1 | tail -50

    echo ""
    echo "=== Building and running C++ tests on remote ==="
    _ssh_simple \
        'cd '"${SERVER_PROJECT_DIR}"' && \
         mkdir -p cpp/ctm/build && \
         cd cpp/ctm/build && \
         cmake .. \
           -DCMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)") \
           -DTORCH_CUDA_ARCH_LIST='8.6' \
           -DCUDA_cuda_driver_LIBRARY:FILEPATH=/root/anaconda3/targets/x86_64-linux/lib/stubs/libcuda.so \
           -DCUDA_nvrtc_LIBRARY:FILEPATH=/root/anaconda3/lib/libnvrtc.so.12 && \
         make -j$(nproc) 2>&1 && \
         ctest --output-on-failure -V' \
        2>&1 | tail -80
}

cmd_sync() {
    echo "=== Syncing local code to remote ${SSH_DEST} ==="
    echo "Local:  ${PROJECT_DIR}/"
    echo "Remote: ${SERVER_PROJECT_DIR}"
    echo ""

    # Ensure remote directory exists
    _ssh "mkdir -p ."

    # Rsync — exclude build artifacts, caches, git
    sshpass -p "${SSH_PASS}" rsync -avz --delete \
        --exclude='.git' \
        --exclude='__pycache__' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache' \
        --exclude='build' \
        --exclude='.pi-subagents' \
        --exclude='*.swp' \
        --exclude='*.swo' \
        --exclude='.DS_Store' \
        -e "ssh -o StrictHostKeyChecking=no -p ${SSH_PORT}" \
        "${PROJECT_DIR}/" \
        "${SSH_HOST}:${SERVER_PROJECT_DIR}" 2>&1 | tail -20

    echo ""
    echo "=== Sync complete ==="
}

cmd_train() {
    echo "=== Starting V1 training on remote ==="
    echo "Session name: ctm-train-v1"
    echo "Log file:     ${SERVER_PROJECT_DIR}logs/train_v1.log"
    echo "Config:       ${SERVER_PROJECT_DIR}configs/default_v1_continue.yaml"
    echo ""

    # Ensure directories exist
    _ssh "mkdir -p logs checkpoints"

    # Launch V1 training from best checkpoint, 200 epochs, larger data
    _ssh_simple \
        'cd '"${SERVER_PROJECT_DIR}"' && \
         tmux new-session -d -s ctm-train-v1 \
           "PYTHONPATH='"${SERVER_PROJECT_DIR}"'/python:\$PYTHONPATH \
            python '"${SERVER_PROJECT_DIR}"'scripts/train.py \
              --config '"${SERVER_PROJECT_DIR}"'configs/default_v1_continue.yaml \
              --resume '"${SERVER_PROJECT_DIR}"'checkpoints/best_model.pt \
              --epochs 200 \
              --batch-size 16 \
              --log-dir '"${SERVER_PROJECT_DIR}"'logs \
              --ckpt-dir '"${SERVER_PROJECT_DIR}"'checkpoints \
              2>&1 | tee '"${SERVER_PROJECT_DIR}"'logs/train_v1.log"' \
        2>&1

    echo ""
    echo "V1 training launched in tmux session: ctm-train-v1"
    echo "Use './scripts/train_remote.sh watch' to monitor progress."
}

cmd_train_v2() {
    echo "=== Starting V2 training on remote ==="
    echo "Session name: ctm-train-v2"
    echo "Log file:     ${SERVER_PROJECT_DIR}logs/train_v2.log"
    echo "Config:       ${SERVER_PROJECT_DIR}configs/v2_default.yaml"
    echo ""

    # Ensure directories exist
    _ssh "mkdir -p logs checkpoints/v2"

    # Launch V2 training from scratch, 200 epochs
    _ssh_simple \
        'cd '"${SERVER_PROJECT_DIR}"' && \
         tmux new-session -d -s ctm-train-v2 \
           "PYTHONPATH='"${SERVER_PROJECT_DIR}"'/python:\$PYTHONPATH \
            python '"${SERVER_PROJECT_DIR}"'scripts/train_v2.py \
              --config '"${SERVER_PROJECT_DIR}"'configs/v2_default.yaml \
              --epochs 200 \
              --batch-size 16 \
              --log-dir '"${SERVER_PROJECT_DIR}"'logs \
              --ckpt-dir '"${SERVER_PROJECT_DIR}"'checkpoints/v2 \
              2>&1 | tee '"${SERVER_PROJECT_DIR}"'logs/train_v2.log"' \
        2>&1

    echo ""
    echo "V2 training launched in tmux session: ctm-train-v2"
    echo "Use './scripts/train_remote.sh watch-v2' to monitor progress."
}

cmd_watch() {
    echo "=== Watching V1 training log on remote ==="
    echo "(Ctrl+C to stop following)"
    echo ""
    _ssh "tail -f logs/train_v1.log 2>/dev/null || echo 'No V1 training log found'; echo 'Start V1 training first with: ./scripts/train_remote.sh train'"
}

cmd_watch_v2() {
    echo "=== Watching V2 training log on remote ==="
    echo "(Ctrl+C to stop following)"
    echo ""
    _ssh "tail -f logs/train_v2.log 2>/dev/null || echo 'No V2 training log found'; echo 'Start V2 training first with: ./scripts/train_remote.sh train-v2'"
}

cmd_gpu() {
    echo "=== GPU status on ${SSH_DEST} ==="
    _ssh_simple "nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.total,memory.used,memory.free --format=csv" 2>&1
    echo ""
    _ssh_simple "nvidia-smi" 2>&1 | grep -E "^\||NVIDIA|MiB|Processes" | head -20
}

cmd_status() {
    echo "=== Remote Status: ${SSH_DEST} ==="
    echo ""
    echo "--- tmux sessions ---"
    _ssh_simple "tmux ls 2>/dev/null || echo 'No tmux sessions'" 2>&1
    echo ""
    echo "--- GPU ---"
    _ssh_simple "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv" 2>&1
    echo ""
    echo "--- Disk ---"
    _ssh_simple "df -h /root | tail -1" 2>&1
    echo ""
    echo "--- Memory ---"
    _ssh_simple "free -h | grep Mem" 2>&1
}

# ---- Dispatch ----
case "${1:-help}" in
    test)      cmd_test ;;
    sync)      cmd_sync ;;
    train)     cmd_train ;;
    train-v2)  cmd_train_v2 ;;
    watch)     cmd_watch ;;
    watch-v2)  cmd_watch_v2 ;;
    gpu)       cmd_gpu ;;
    status)    cmd_status ;;
    help|--help|-h) usage ;;
    *)
        echo "Unknown command: $1"
        echo ""
        usage
        ;;
esac
