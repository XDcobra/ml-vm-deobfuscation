#!/bin/bash
# usage: build_one.sh <svm_dir> <prog.js> <outdir> <plain|obf>
set -e
SVM=$1; PROG=$2; OUT=$3; MODE=$4
mkdir -p $OUT
cd $SVM/compiler && node index.js $PROG $OUT/out.sasm > /dev/null
ASM=$OUT/out.sasm
if [ "$MODE" = obf ]; then cd $SVM/optfuscator && node index.js $OUT/out.sasm $OUT/optimized.sasm > $OUT/optf.log 2>&1; ASM=$OUT/optimized.sasm; fi
cd $SVM/assembler && node index.js $ASM $OUT/out.sobj $OUT/out.smap $OUT/instrs.txt
cp $SVM/client/src/index.js $OUT/client_template.js
cd $SVM/preprocessor && node index.js $OUT/out.sobj global $OUT/instrs.txt $OUT/client_template.js $OUT/client.js
