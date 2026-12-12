#!/usr/bin/env bash
# Usage: vastai_job.sh <name> <threads> <python -m args...>
# Runs one training/analysis job detached, with bounded BLAS/OpenMP threads (the container sees
# 255 host cores but has a 32-core quota), and appends a single status line to
# /root/logs/jobs.log when it ends: "JOB <name> EXIT <rc> <seconds>s maxrss=<kB>".
name=$1; threads=$2; shift 2
cd /root/ml-vm-deobfuscation
source ml/.venv/bin/activate
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export PYTHONUNBUFFERED=1 PYTHONPATH=/root/ml-vm-deobfuscation
echo "JOB $name START $(date +%H:%M:%S)" >> /root/logs/jobs.log
start=$(date +%s)
/usr/bin/time -f "maxrss=%MkB" -o /root/logs/$name.time python -W ignore -m "$@" > /root/logs/$name.log 2>&1
rc=$?
echo "JOB $name EXIT $rc $(( $(date +%s) - start ))s $(cat /root/logs/$name.time 2>/dev/null)" >> /root/logs/jobs.log
