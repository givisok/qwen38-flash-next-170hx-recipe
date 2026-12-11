#!/bin/bash
# trial-a796-69899, offer 49: the server-down trial of the candidate WITH the
# hand-off fix - the tree /root/src/vllm-jump/fix49-post-at-once at 72d3dddcf9
# (the trial tree 9ce787768d + "PP: post the sampled-token receive at once"),
# the gated config a1-rnull-idx. Started detached (scripts/ct.sh launch), by
# a word: guard.sh (detached) and a done baseline arm must be there first.
# SKIP_CPU=1: the CPU suites ran on 12-10 on this tree without the fix (the
# fix is one file of the GPU worker outside their paths), and the fix's own
# test file passed on the fix tree (w49-pytest.sh: 14 of 14).
# KEEP_NEW=1: when the candidate comes through its arm healthy it keeps
# serving for the guard's grace (900 s) - trial49-kept.sh takes the storm
# draws on it there - then the guard restores production. Without KEEP_NEW
# the trial goes straight back (remove it here, and do not start the watcher).
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-a796-69899
J=$RUN/runs/jump-next
FORK=/root/src/vllm-jump/fix49-post-at-once
HEAD=72d3dddcf9
YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/trial49-launch.out"; }
fail() { say "NOT STARTED: $*"; exit 1; }
TAG=$(cat "$D/baseline.tag" 2>/dev/null)
[ -n "$TAG" ] || fail "no baseline tag"
[ -f "$RUN/runs/mnbt-ab/$TAG.json" ] || fail "no baseline arm $TAG.json"
/usr/bin/grep -qE "^.*ARM done" "$J/$TAG.status" 2>/dev/null || fail "the baseline arm $TAG is not done"
pgrep -f "$D/guard.sh" > /dev/null || fail "the guard is not running"
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || fail "production is not serving"
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel)" = vllm-jump-test:f8d35134 ] || fail "it is not production's image that serves"
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || fail "another container runs: $(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$' | tr '\n' ' ')"
iptables -t nat -S DOCKER > /dev/null 2>&1 || fail "no DOCKER chain in the nat table"
[ -z "$(git -C "$FORK" status --porcelain)" ] || fail "the candidate tree is dirty"
[ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$HEAD" ] || fail "the tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $HEAD"
[ "$(sha256sum "$YML" | cut -c1-16)" = c7b6ac968cb98213 ] || fail "the config is not the gated one (sha16 $(sha256sum "$YML" | cut -c1-16), wanted c7b6ac968cb98213)"
n=$(pgrep -fc "$D/bin/[b]ase-trial\.sh|$D/bin/[b]ase-arm\.sh|[a]b_run\.sh|[s]witch-to\.sh|[d]eep-logprob|[j]ump-deepcheck|$D/bin2/[s]econd-boot\.sh")
[ "$n" = 0 ] || fail "$n drivers or watchers of a trial or a window run"
rm -f "$D/guard.restored"; : > "$D/guard.log"
say "starting the trial: baseline $TAG; the candidate a7969e711d + the fix $HEAD on vllm-jump-test:a7969e71 with the config a1-rnull-idx; SKIP_CPU=1, KEEP_NEW=1 (the guard brings production back)"
cd "$RUN" || exit 1
NEW_BASE=a7969e711d0c399ab6e652d833873969d54ad5e4 NEW_IMAGE=vllm-jump-test:a7969e71 \
  NEW_FORK="$FORK" STOCK=/root/src/vllm-jump/watch-20261210-stock \
  YML="$YML" BASE_TAG="$TAG" SKIP_CPU=1 KEEP_NEW=1 \
  setsid nohup bash "$D/bin/base-trial.sh" > "$D/trial49-driver.out" 2>&1 < /dev/null &
say "started, pid $!"
