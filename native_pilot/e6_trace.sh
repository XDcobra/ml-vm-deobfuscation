#!/usr/bin/env bash
# E6 feasibility study (docs/11_e6_native_stack.md): native traces WITH stores and 8-byte loads
# (vmtrace plugin arguments stores=1,wide=1) of two stripped linux/arm64 targets:
#   leak  -- the pilot binary (nativerun_stripped of run_pilot.sh); its interpreter calls the
#            (no-op) tracer every step with a fresh copy of the operand stack and the locals
#   hard  -- the same source built with a go-build overlay that skips the tracer call when the
#            tracer is the no-op tracer (a defender who removed the per-step debug copy)
# The repository source is not modified; the overlay file is generated under native_pilot/out/e6.
# Requires native_pilot/run_pilot.sh to have run (exported builds, VM ground-truth traces).
# Usage (repository root): native_pilot/e6_trace.sh   (BUILD_ONLY=1: only build the two binaries,
# as needed by the full E6 driver ml/analysis/native_stack_full.py)
set -euo pipefail
ROOT=$(pwd)
OUT=$ROOT/native_pilot/out
E6=$OUT/e6
# default: the 16 pilot builds (4 test programs x plain/permute/full/full_extended), input 4, plus
# fib_rec/plain input 8 (deeper recursion); override with RUNS="<program>/<config>:<input> ..."
DEFAULT_RUNS=""
for p in bit_reverse8 crc8_arith fib_rec mulmod_peasant; do
  for c in plain permute full full_extended; do DEFAULT_RUNS="$DEFAULT_RUNS $p/$c:4"; done
done
RUNS=${RUNS:-"$DEFAULT_RUNS fib_rec/plain:8"}
mkdir -p "$E6/overlay" "$E6/bin"
python3 - "$ROOT/minivm/runtime/runtime.go" "$E6/overlay/runtime.go" <<'EOF'
import sys
src = open(sys.argv[1]).read()
start = src.index("\t\tfr.tracer.OnStep(&Frame{")
end = src.index("}, op, traceArgs)\n", start) + len("}, op, traceArgs)\n")
body = "".join("\t" + l if l.strip() else l for l in src[start:end].splitlines(True))
patched = (src[:start] + "\t\tif _, nop := fr.tracer.(NoOpTracer); !nop {\n" + body + "\t\t}\n"
           + src[end:])
open(sys.argv[2], "w").write(patched)
EOF
printf '{"Replace":{"%s":"%s"}}\n' "$ROOT/minivm/runtime/runtime.go" "$E6/overlay/runtime.go" > "$E6/overlay.json"
cp "$OUT/bin/nativerun_stripped" "$E6/bin/leak"
(cd minivm && GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" \
    -overlay "$E6/overlay.json" -o "$E6/bin/hard" ./cmd/nativerun)
if [ "${BUILD_ONLY:-0}" = 1 ]; then echo "E6 BINARIES DONE"; exit 0; fi
for r in $RUNS; do
  rel=${r%%:*}/seed=0; i=${r##*:}
  mkdir -p "$E6/traces/$rel"
  cp "$OUT/traces/$rel/vm_input=$i.jsonl" "$E6/traces/$rel/"
done
docker run --rm -v "$OUT:/work" -e GOMAXPROCS=1 -e RUNS="$RUNS" minivm-qemu-plugin bash -c '
  set -e
  for r in $RUNS; do
    rel=${r%%:*}/seed=0; i=${r##*:}
    for t in leak hard; do
      qemu-aarch64 -plugin /opt/qemu/libvmtrace.so,out=/work/e6/traces/$rel/${t}_input=$i.bin,stores=1,wide=1 \
        /work/e6/bin/$t -build /work/builds/$rel -input $i > /dev/null
    done
  done'
du -sh "$E6/traces"
echo "E6 TRACES DONE"
