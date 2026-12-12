#!/usr/bin/env bash
# Native-trace pilot (ADR-033): export builds, build the target binary for linux/arm64 (with and
# without symbol table), trace it under QEMU with the vmtrace plugin, and write the VM-level ground
# truth. Usage: native_pilot/run_pilot.sh   (from the repository root)
set -euo pipefail
ROOT=$(pwd)
OUT=$ROOT/native_pilot/out
PROGRAMS=${PROGRAMS:-fib_rec,mulmod_peasant,bit_reverse8,crc8_arith}
CONFIGS=${CONFIGS:-plain,permute,full,full_extended}
INPUTS=${INPUTS:-"0 4 8"}
rm -rf "$OUT" && mkdir -p "$OUT/bin"
(cd minivm && go run ./tools/datagen export --configs "$CONFIGS" --corpus "$PROGRAMS" --seeds 1 \
    --output "$OUT/builds")
(cd minivm && GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -o "$OUT/bin/nativerun" ./cmd/nativerun \
    && GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" \
         -o "$OUT/bin/nativerun_stripped" ./cmd/nativerun \
    && go build -o "$OUT/bin/nativerun_host" ./cmd/nativerun)
# ground truth for scoring only: PC -> source line of the interpreter (from the unstripped twin;
# stripping does not move code, which the analysis checks by comparing the text sections)
(cd minivm && go tool objdump -s '^minivm/runtime\.' "$OUT/bin/nativerun" > "$OUT/bin/objdump_runtime.txt")
for b in "$OUT"/builds/*/*/seed=0; do
  rel=${b#"$OUT/builds/"}
  mkdir -p "$OUT/traces/$rel"
  for i in $INPUTS; do
    "$OUT/bin/nativerun_host" -build "$b" -input "$i" -vmtrace "$OUT/traces/$rel/vm_input=$i.jsonl" > /dev/null
  done
done
docker run --rm -v "$OUT:/work" -e GOMAXPROCS=1 -e INPUTS="$INPUTS" minivm-qemu-plugin bash -c '
  set -e
  for b in /work/builds/*/*/seed=0; do
    rel=${b#/work/builds/}
    for i in $INPUTS; do
      qemu-aarch64 -plugin /opt/qemu/libvmtrace.so,out=/work/traces/$rel/native_input=$i.bin \
        /work/bin/nativerun_stripped -build "$b" -input "$i" > /dev/null
    done
  done'
du -sh "$OUT/traces"
echo "PILOT TRACES DONE"
