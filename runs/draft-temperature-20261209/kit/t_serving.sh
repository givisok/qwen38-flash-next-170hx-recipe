#!/bin/bash
# t_serving.sh <dts-trial.sh> - the trial driver's serving check on a mock
# docker, off the rig: status 0 for each arm as intended, 1 for production and
# for every wrong combination. The first run of the trial (2026-12-09) returned
# 1 for "as intended" and sent production back after its only switch; this is
# the test that run lacked.
set -u
F=${1:?dts-trial.sh}
D=runs/nd/dts; TREE=/root/src/vllm-jump/feat-draft-temp; PRODTREE=/root/src/vllm-jump/develop-next
V=/usr/local/lib/python3.14/dist-packages/vllm
say() { echo "say: $*" >&2; }
ple() { echo "resident=47.68/47.68GiB (100.0%)"; }
M_YML=; M_SRC=; M_P=0; M_SCALE=
docker() {
  case "$1" in
    inspect)
      case "$3" in
        *stack.yml*) echo "$M_YML" ;;
        *states.py*) echo "$M_SRC" ;;
        *) echo "img started" ;;
      esac ;;
    exec)
      case "$*" in
        *draft_sample_method*) echo "$M_P" ;;
        *draft_temperature_scale*) [ -n "$M_SCALE" ] && echo "  draft_temperature_scale: $M_SCALE" ;;
      esac ;;
  esac
}
eval "$(sed -n '/^serving() {/,/^}/p' "$F")"
fail=0
t() {  # t <arm> <want 0|1> <yml> <probabilistic x<n>> <scale> <states.py source> <name>
  local a=$1 want=$2 rc; M_YML=$3; M_P=$4; M_SCALE=$5; M_SRC=$6
  serving "$a" > /dev/null 2>&1; rc=$?
  if [ "$rc" = "$want" ]; then echo "ok   $7 -> $rc"; else echo "FAIL $7 -> $rc (want $want)"; fail=1; fi
}
T=$TREE/vllm/v1/worker/gpu/sample/states.py
PRODYML=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
t p1  0 /root/qwen38fn/$D/stack-p1.yml  1 ""   ""  "p1 as intended"
t s05 0 /root/qwen38fn/$D/stack-s05.yml 1 0.5  $T  "s05 as intended"
t s02 0 /root/qwen38fn/$D/stack-s02.yml 1 0.2  $T  "s02 as intended"
for a in p1 s05 s02; do t $a 1 $PRODYML 0 "" "" "$a on production"; done
t s05 1 /root/qwen38fn/$D/stack-s05.yml 1 0.5  ""  "s05 with states.py not bound"
t s02 1 /root/qwen38fn/$D/stack-s02.yml 1 0.5  $T  "s02 with the scale 0.5"
t p1  1 /root/qwen38fn/$D/stack-s05.yml 1 0.5  ""  "p1 with the s05 yml"
t s05 1 /root/qwen38fn/$D/stack-p1.yml  1 ""   $T  "s05 with the p1 yml"
t p1  1 /root/qwen38fn/$D/stack-p1.yml  1 ""   $T  "p1 with states.py bound"
echo "serving() of $(basename "$F"): $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
