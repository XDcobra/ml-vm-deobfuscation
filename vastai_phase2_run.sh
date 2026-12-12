#!/usr/bin/env bash
# Phase-2 training plan on dataset_v2 (binary-search dispatcher, 32 configs). Three streams run in
# parallel; each job appends START/EXIT lines to /root/logs/jobs.log via vastai_job.sh.
# Re-runs everything whose data changed (any config with flatten) plus the new configs; results of
# configs without flatten are reused after verifying their builds are byte-identical.
cd /root/ml-vm-deobfuscation
J=./vastai_job.sh
D="--dataset dataset_v2"
T1=plain,permute,junk,junk+opaque,flatten,junk+opaque+flatten,junk+opaque+flatten+encode,full,flatten@chain,full@chain
T2F=opaque+permute,flatten+permute,full,full@chain,full_extended
T3F=junk+opaque,junk+opaque+encode,junk+flatten,junk+flatten+encode,junk+opaque+flatten,junk+opaque+flatten+encode,full,full@chain,full_extended
T3N="$T3F"
GNNC=flatten,flatten+permute,junk+flatten,junk+flatten+encode,junk+opaque+flatten,junk+opaque+flatten+encode,full,flatten@chain,full@chain,full_extended
FPO=junk+encode,junk+opaque+encode,junk+flatten+encode,junk+opaque+flatten+encode,full,full@chain,full_extended

# GPU stream A: T1 sequence models (longest)
nohup bash -c "$J t1_neural 8 ml.tasks.t1_trace2ir.train_neural $D --results-dir ml/results/t1_neural --device cuda --archs transformer,lstm --seeds 1,2,3 --max-windows-per-run 32 --configs $T1" >/dev/null 2>&1 &

# GPU stream B: GNN, then T2 and T3 sequence models on the changed configs
nohup bash -c "$J gnn 6 ml.tasks.gnn_cfg.train $D --results-dir ml/results/gnn --device cuda --seeds 1,2,3 --configs $GNNC; \
  $J t2_neural 6 ml.tasks.t2_opcode.train_neural $D --results-dir ml/results/t2_neural --device cuda --seeds 1,2,3 --configs $T2F; \
  $J t3_neural 6 ml.tasks.t3_dummy.train_neural $D --results-dir ml/results/t3_neural --device cuda --seeds 1,2,3 --configs $T3N" >/dev/null 2>&1 &

# CPU stream: classical models, T1 pipeline, analyses
nohup bash -c "$J t2_classical 4 ml.tasks.t2_opcode.train_classical $D --results-dir ml/results/t2_classical --configs $T2F; \
  $J t3_classical 4 ml.tasks.t3_dummy.train_classical $D --results-dir ml/results/t3_classical --configs $T3F; \
  $J t1_classical 4 ml.tasks.t1_trace2ir.train_classical $D --results-dir ml/results/t1_classical --max-windows-per-run 32 --configs $T1; \
  $J fp_origin 4 ml.analysis.t3_fp_origin $D --results-dir ml/results --configs $FPO; \
  $J lofo 4 ml.analysis.lofo $D --results-dir ml/results --seeds 1; \
  $J transfer_t3 4 ml.analysis.transfer $D --results-dir ml/results --task t3 --train-configs junk,full,full_extended; \
  $J transfer_t2 4 ml.analysis.transfer $D --results-dir ml/results --task t2 --train-configs permute,full,full_extended" >/dev/null 2>&1 &
echo launched
