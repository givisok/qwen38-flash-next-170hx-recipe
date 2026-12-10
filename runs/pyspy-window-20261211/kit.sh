#!/bin/bash
# kit.sh <tarball> - the kit of the window as one tarball for the rig: this
# directory's scripts and the two they must find next to them there
# (scripts/lane_probe.py, scripts/prod-refs.sh). Extract into
# <trial directory>/w46/ on CT 101 and chmod 755 the scripts.
#   runs/pyspy-window-20261211/kit.sh /tmp/w46-kit.tgz
set -eu
HERE=$(dirname "$(readlink -f "$0")")
ROOT=$(cd "$HERE/../.." && pwd)
tar -C "$HERE" -czf "${1:?set the tarball}" \
  w46.sh w46-lane.sh w46-lane-table.py w46-draws.sh w46-mix.py w46-post.sh w46-before.sh w46-go.sh \
  w46-profile.py w46-steps.py w46-handoff.py \
  -C "$ROOT/scripts" lane_probe.py prod-refs.sh
tar -tzf "$1" | tr '\n' ' '; echo
