#!/bin/bash
# usage: check_all.sh <nseeds>; prints per program: plain ok?, obf correct/nseeds
S=$(cd "$(dirname "$0")" && pwd); N=$1
for p in $S/progs/*.js; do
  name=$(basename $p .js); want=$(node $p | tr '\n' ' ')
  $S/build_one.sh $S/svm $p $S/out/$name/plain plain >/dev/null 2>&1
  got=$($S/run_capped.sh $S/out/$name/plain/client.js | tr '\n' ' ')
  pl=$([ "$got" = "$want" ] && echo ok || echo FAIL)
  ok=0; bad=""
  for s in $(seq 1 $N); do
    SVM_SEED=$s $S/build_one.sh $S/svm $p $S/out/$name/obf_$s obf >/dev/null 2>&1
    got=$($S/run_capped.sh $S/out/$name/obf_$s/client.js | tr '\n' ' ')
    if [ "$got" = "$want" ]; then ok=$((ok+1)); else bad="$bad $s"; fi
  done
  echo "$name plain=$pl obf_correct=$ok/$N failing_seeds:$bad"
done
