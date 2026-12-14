#!/bin/bash
# trial49-deadline.sh - offer 49: the backstop of the morning trial. The word
# it runs under: by 09:00 MSK the server is ready for work. At DEADLINE (epoch
# seconds; the default is 08:15 MSK of 2026-12-11 - with TZ before -d, the
# CT's date takes no zone inside the string) production must serve:
# health 200 with its image vllm-jump-test:f8d35134. When it does, this leaves.
# When it does not, the trial's driver is ended (TERM only: its switch child
# runs on to its final line), the guard gets DRIVER_WAIT seconds to bring
# production back its own way, and when production still does not serve once
# no switch runs, the same restore the guard does runs here (switch-to.sh has
# the lock: a second switch beside a running one does not start).
# It stops nothing and switches nothing while production serves.
# Knobs for the mock test (tests/trial49-deadline-mock-test.sh): RUN, D,
# DEADLINE, POLL, HEALTHY_CMD, IMG_CMD, KILL_CMD, RESTORE_CMD, SWITCH_CMD,
# DRIVER_WAIT, SWITCH_WAIT.
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
DEADLINE=${DEADLINE:-$(TZ=Europe/Moscow date -d '2026-12-15 00:30:00' +%s)}
case "$DEADLINE" in ''|*[!0-9]*) echo "trial49-deadline: the deadline is not a number: '$DEADLINE' - nothing done" >&2; exit 2 ;; esac
POLL=${POLL:-20}
DRIVER_WAIT=${DRIVER_WAIT:-600}   # after the driver is ended: this long for the guard to bring production back
SWITCH_WAIT=${SWITCH_WAIT:-300}   # a switch that still runs gets this long to end
LOG=$D/trial49-deadline.log
PROD_IMAGE=${PROD_IMAGE:-vllm-jump-test:f8d35134}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the knob commands run in subshells: whatever they leave behind ends there
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
img() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
end_driver() {
  if [ -n "${KILL_CMD:-}" ]; then ( eval "$KILL_CMD" )
  else pkill -TERM -f "$D/bin/[b]ase-trial.sh" > /dev/null 2>&1; fi
}
switch_runs() {
  if [ -n "${SWITCH_CMD:-}" ]; then ( eval "$SWITCH_CMD" )
  else pgrep -f "runs/jump-next/scripts/[s]witch-to.sh" > /dev/null 2>&1; fi
}
restore() {
  if [ -n "${RESTORE_CMD:-}" ]; then ( eval "$RESTORE_CMD" )
  else ( cd "$RUN" && bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh ) > /dev/null 2>&1; fi
}
prod_serves() { [ "$(img)" = "$PROD_IMAGE" ] && healthy; }
say "armed: the deadline $(TZ=Europe/Moscow date -d "@$DEADLINE" '+%F %T') MSK; production serves now: $(prod_serves && echo yes || echo no)"
while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep "$POLL"; done
if prod_serves; then say "the deadline: production serves (health 200, the image $PROD_IMAGE): nothing to do"; exit 0; fi
say "the deadline: health $(healthy && echo 200 || echo down), the image $(img): ending the trial's driver"
end_driver
t0=$(date +%s)
until prod_serves || [ $(( $(date +%s) - t0 )) -ge "$DRIVER_WAIT" ]; do sleep "$POLL"; done
prod_serves && { say "production is back $(( $(date +%s) - t0 )) s after the driver was ended"; exit 0; }
t0=$(date +%s)
while switch_runs && [ $(( $(date +%s) - t0 )) -lt "$SWITCH_WAIT" ]; do
  sleep "$POLL"
  prod_serves && { say "production is back while a switch ran"; exit 0; }
done
if prod_serves; then say "production is back after the switches ended"; exit 0; fi
say "still not production that serves: restoring through switch-to.sh"
restore
rc=$?
say "the switch ended rc=$rc; production serves: $(prod_serves && echo yes || echo NO)"
exit "$rc"
