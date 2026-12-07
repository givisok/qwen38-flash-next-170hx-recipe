#!/bin/bash
# ct.sh - reach CT 101 from the workstation through the PVE host. The host's
# address and the VMID are not in this repository: they are read from the file
# QWEN38FN_CT names (default ~/.config/qwen38fn/ct; two lines, "host=<user@host>"
# and "vmid=<n>").
#   ct.sh push <local file> <absolute path in CT 101>
#   ct.sh pull <absolute path in CT 101> <local file>
#   ct.sh exec <command ...>          one shell line, run by bash inside the CT
#   ct.sh launch <absolute script path>   detached (setsid nohup); push it first
#   ct.sh host <command ...>          on the PVE host itself
# Output is passed through unfiltered: what may carry a secret is the caller's
# to filter. A script that is running on the CT is never pushed over.
set -euo pipefail
CONF=${QWEN38FN_CT:-$HOME/.config/qwen38fn/ct}
HOST=$(sed -n 's/^host=//p' "$CONF" | head -n 1)
VMID=$(sed -n 's/^vmid=//p' "$CONF" | head -n 1)
[ -n "$HOST" ] && [ -n "$VMID" ] || { echo "ct.sh: no host/vmid in $CONF" >&2; exit 2; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 $HOST"
SCP="scp -q -o BatchMode=yes -o ConnectTimeout=20"
case "${1:-}" in
  push)
    L=${2:?local file}; CT=${3:?absolute path in CT}
    B=/tmp/ct-push-$(basename "$L")
    $SCP "$L" "$HOST:$B"
    $SSH "pct exec $VMID -- mkdir -p '$(dirname "$CT")'; pct push $VMID $B '$CT'; rc=\$?; rm -f $B; exit \$rc" ;;
  pull)
    CT=${2:?absolute path in CT}; L=${3:?local file}
    B=/tmp/ct-pull-$(basename "$CT")
    $SSH "pct pull $VMID '$CT' $B; rc=\$?; [ \$rc = 0 ] && echo pulled; exit \$rc"
    $SCP "$HOST:$B" "$L"
    $SSH "rm -f $B" ;;
  exec)
    # The line travels base64-encoded: pct exec and the shells in between get
    # nothing to re-quote (a quote inside the line broke the plain form).
    shift; CMD="$*"
    B64=$(printf '%s' "$CMD" | base64 -w0)
    $SSH "pct exec $VMID -- bash -c 'echo $B64 | base64 -d | bash'" ;;
  launch)
    S=${2:?absolute script path}
    B64=$(printf '%s' "setsid nohup bash '$S' >/dev/null 2>&1 </dev/null &" | base64 -w0)
    $SSH "pct exec $VMID -- bash -c 'echo $B64 | base64 -d | bash'" ;;
  host)
    shift; $SSH "$*" ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
