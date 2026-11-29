#!/bin/bash
# jump-lint.sh <tree> [base-ref] - ruff check + ruff format --check on the
# Python files a tree changes relative to base-ref (default jump/base), with
# the tree's own pyproject.toml: the lint upstream's CI applies.
# FIX=1 rewrites the files instead (ruff format, ruff check --fix).
# Exit status: non-zero when lint or format would change anything.
set -u
TREE=$(realpath "${1:?tree}") || exit 2
BASE=${2:-jump/base}
IMG=${IMG:-vllm-jump-test:70b67cf8}
cd "$TREE" || exit 2
# Changed files, and the new ones that are not added to the index yet.
mapfile -t FILES < <({
  git diff --name-only --diff-filter=AM "$BASE" -- '*.py'
  git ls-files --others --exclude-standard -- '*.py'
} | sort -u)
if [ "${#FILES[@]}" -eq 0 ]; then echo "no changed python files vs $BASE"; exit 0; fi
printf '  %s\n' "${FILES[@]}"
if [ "${FIX:-0}" = 1 ]; then
  docker run --rm --network none -v "$TREE:/src:rw" -w /src --entrypoint bash "$IMG" \
    -c 'ruff check --no-cache --fix "${@}"; ruff format --no-cache "${@}"' -bash "${FILES[@]}"
  exit $?
fi
docker run --rm --network none -v "$TREE:/src:ro" -w /src --entrypoint bash "$IMG" \
  -c 'ruff check --no-cache "${@}"; a=$?; ruff format --check --no-cache "${@}"; b=$?; exit $((a | b))' \
  -bash "${FILES[@]}"
