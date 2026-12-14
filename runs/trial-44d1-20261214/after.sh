#!/bin/bash
# trial-44d1-20261214, after: is production itself after the trial? The stack by
# its marks, then the teacher-forced logprobs of this boot against the
# baseline arm's (bit for bit when the stack is the same).
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
T=$RUN/tools
S=$RUN/runs/jump/scripts
DEEP=$RUN/runs/jump/deep
TAG=posttrial-$(date -u +%Y%m%dT%H%M%SZ)
echo "$TAG" > "$D/post.tag"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/after.log"; }
B=$(cat "$D/baseline.tag")
say "after: the stack that serves"
say "  image/start: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}} policy {{.HostConfig.RestartPolicy.Name}}' qwen-intel)"
Y=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{.Destination}}{{println}}{{end}}' qwen-intel | awk '$2 ~ /stack\.yml$/ {print $1}' | head -n 1)
say "  the yml mounted: $(basename "$Y") sha16 $(sha256sum "$Y" 2>/dev/null | cut -c1-16)"
say "  health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
docker logs qwen-intel > "$D/post.dockerlog" 2>&1
say "  boot log: Traceback $(/usr/bin/grep -cE 'Traceback' "$D/post.dockerlog"), ERROR $(/usr/bin/grep -cE 'ERROR' "$D/post.dockerlog"); $(/usr/bin/grep -oE 'GPU KV cache size: [0-9,]+ tokens, Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x' "$D/post.dockerlog" | tail -n 1)"
say "  PLE: $(timeout 30 python3 "$RUN/tools/ple_lock.py" 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1)"
say "  containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
say "the teacher-forced logprobs of this boot ($TAG-lp)"
t0=$(date +%s)
timeout --foreground 2400 bash "$S/deep-logprob.sh" "$TAG-lp" 2 > "$D/post-logprob.out" 2>&1
say "deep-logprob rc=$? in $(( $(date +%s) - t0 )) s"
for pair in "code1:$B-lp-code1:$TAG-lp-code1:code" "code2:$B-lp-code2:$TAG-lp-code2:code" "prose:$B-lp-prose:$TAG-lp-prose:prose" "ru:$B-lp-ru:$TAG-lp-ru:ru"; do
  IFS=: read -r name a b corp <<< "$pair"
  if [ -f "$DEEP/$a.corpus-$corp.bin" ] && [ -f "$DEEP/$b.corpus-$corp.bin" ]; then
    python3 -I "$T/deep_logprob.py" --compare "$DEEP/$a.corpus-$corp.bin" "$DEEP/$b.corpus-$corp.bin" > "$D/post-compare-$name.txt" 2>&1
    say "  baseline -> this boot, $name ($corp): $(/usr/bin/grep -iE 'identical|differ|same|positions' "$D/post-compare-$name.txt" | head -n 2 | tr '\n' ';' | cut -c1-230)"
  else
    say "  $name: a corpus is missing ($a / $b)"
  fi
done
say "after done"
