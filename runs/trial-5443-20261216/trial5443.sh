#!/bin/bash
# trial5443.sh - the server-down trial of 2026-12-17: the candidate 5443de9e
# (the nightly of 2026-12-15) + the hand port of the fork (the record of
# 2026-12-15: the tree a88d2976a4 on the nightly, the jump/watch-20261215
# worktree of the upstream watch at 29319c7f57), the gated config a1-rnull-idx.
# trial44.sh of the kit of 2026-12-14 with four lines changed - the defaults
# of FORK and STOCK, NEW_BASE, NEW_IMAGE - and this header; the body is the
# same, byte for byte (tests/trial5443-go-mock-test.sh).
# Started detached (scripts/ct.sh launch), by a word: the fixed guard and a
# done baseline arm must be there first (night5443.sh does it in order).
# SKIP_CPU=1: the CPU suites ran on these very trees in the preparation
# beside production (runs/nd/watch/20261215.status: PREP AVAILABLE).
# KEEP_NEW=1: when the candidate comes through its arm healthy it keeps
# serving for the guard's grace - kept44.sh takes the storm draws on it,
# probes44.sh the probes, dc5443.sh the short-step readings - then the guard
# restores production.
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
FORK=${FORK:-/root/src/vllm-jump/watch-20261215-fork}
STOCK=${STOCK:-/root/src/vllm-jump/watch-20261215-stock}
HEAD=${HEAD:-}   # the candidate tree's commit (short, 10 characters), read after the preparation made it
YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
NEW_BASE=5443de9e975463966b139b7d0432f074b3f0cfc2
NEW_IMAGE=vllm-jump-test:5443de9e
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/trial44-launch.out"; }
fail() { say "NOT STARTED: $*"; exit 1; }
TAG=$(cat "$D/baseline.tag" 2>/dev/null)
[ -n "$HEAD" ] || fail "set HEAD to the candidate tree's commit (short, 10 characters)"
[ -n "$TAG" ] || fail "no baseline tag"
[ -f "$RUN/runs/mnbt-ab/$TAG.json" ] || fail "no baseline arm $TAG.json"
/usr/bin/grep -qE "^.*ARM done" "$J/$TAG.status" 2>/dev/null || fail "the baseline arm $TAG is not done"
[ "$(sha256sum "$D/bin2/trial-guard.sh" 2>/dev/null | cut -c1-16)" = 4c1682a87b01f5ae ] || fail "the fixed guard (sha16 4c1682a87b01f5ae) is not in $D/bin2"
pgrep -f "$D/bin2/[t]rial-guard.sh" > /dev/null || fail "the fixed guard is not running: guard44.sh starts it"
pgrep -f "$D/[g]uard.sh" > /dev/null && fail "the first version of the guard runs: stop it first (remove $D/guard.on)"
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || fail "production is not serving"
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel)" = vllm-jump-test:f8d35134 ] || fail "it is not production's image that serves"
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || fail "another container runs: $(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$' | tr '\n' ' ')"
iptables -t nat -S DOCKER > /dev/null 2>&1 || fail "no DOCKER chain in the nat table"
[ -d "$FORK" ] || fail "the candidate tree is not at $FORK"
[ -d "$STOCK" ] || fail "the stock tree is not at $STOCK"
[ -z "$(git -C "$FORK" status --porcelain)" ] || fail "the candidate tree is dirty"
[ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$HEAD" ] || fail "the tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $HEAD"
[ "$(git -C "$FORK" rev-parse HEAD~1)" = "$NEW_BASE" ] || fail "the tree's parent is $(git -C "$FORK" rev-parse --short=10 HEAD~1), not the base ${NEW_BASE:0:10}"
[ "$(git -C "$STOCK" rev-parse HEAD)" = "$NEW_BASE" ] || fail "the stock tree is at $(git -C "$STOCK" rev-parse --short=10 HEAD), not the base ${NEW_BASE:0:10}"
[ "$(sha256sum "$YML" | cut -c1-16)" = c7b6ac968cb98213 ] || fail "the config is not the gated one (sha16 $(sha256sum "$YML" | cut -c1-16), wanted c7b6ac968cb98213)"
/usr/bin/grep -q "_post_recvs(len(self.queue))" "$FORK/vllm/v1/worker/gpu/pp_utils.py" || fail "the hand-off fix is not in the candidate tree (pp_utils.py)"
n=$(pgrep -fc "$D/bin/[b]ase-trial\.sh|$D/bin/[b]ase-arm\.sh|[a]b_run\.sh|[s]witch-to\.sh|[d]eep-logprob|[j]ump-deepcheck|$D/bin2/[s]econd-boot\.sh|[u]pstream-prep\.sh")
[ "$n" = 0 ] || fail "$n drivers or watchers of a trial or a window run"
rm -f "$D/guard.restored"   # the guard's log is the guard's: truncating it here lost its "guard on" line
say "starting the trial: baseline $TAG; the candidate ${NEW_BASE:0:10} + the hand port $HEAD on $NEW_IMAGE with the config a1-rnull-idx; SKIP_CPU=1, KEEP_NEW=1 (the guard brings production back)"
cd "$RUN" || exit 1
NEW_BASE=$NEW_BASE NEW_IMAGE="$NEW_IMAGE" \
  NEW_FORK="$FORK" STOCK="$STOCK" \
  YML="$YML" BASE_TAG="$TAG" SKIP_CPU=1 KEEP_NEW=1 \
  setsid nohup bash "$D/bin/base-trial.sh" > "$D/trial44-driver.out" 2>&1 < /dev/null &
say "started, pid $!"
