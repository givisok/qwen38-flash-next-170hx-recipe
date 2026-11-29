#!/bin/bash
# Inside the test image: copy the mounted tree ($1, default /src) to /work and
# put the image's compiled modules and _version.py next to its Python files,
# so that `import vllm` from /work resolves to the tree. Ends in /work.
# The probe of the installed package runs isolated: neither the tree just
# copied nor PYTHONPATH may answer it.
set -e
D=$(dirname "$(python3 -I -P -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
[ -f "$D/_version.py" ] || { echo "jump-tree-setup: cannot find the installed vllm (D=$D)"; exit 1; }
rm -rf /work
cp -a "${1:-/src}" /work
(cd "$D" && find . -name "*.so") | while read -r f; do
  mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
done
cp "$D/_version.py" /work/vllm/_version.py
cd /work
