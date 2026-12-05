#!/usr/bin/env python3
"""oci-fetch.py <tag> <out-dir> - fetch the amd64 image `<tag>` of
vllm/vllm-openai from Docker Hub into an OCI layout, layer by layer, with
resume: for when `docker pull` keeps losing a partly downloaded multi-GiB layer
to a read timeout (runs/jump-next/pull.log, 2026-12-05).

Every attempt re-resolves the blob's signed location and asks for the bytes
the partial file still lacks; a finished file must hash to the digest in the
manifest, and the manifest must hash to the digest the registry's index
names, so the layout is anchored to what Docker Hub served over TLS.

Output: <out-dir>/{oci-layout,index.json,blobs/sha256/*}; import with
  tar -C <out-dir> -cf image.oci.tar oci-layout index.json blobs
  docker load -i image.oci.tar        (or: ctr -n moby images import < it)
The image keeps its name (docker.io/vllm/vllm-openai:<tag>) through the
annotations of index.json. Stdlib only; the token is kept in memory.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "vllm/vllm-openai"
REGISTRY = f"https://registry-1.docker.io/v2/{REPO}"
ACCEPT_INDEX = "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.index.v1+json"
ACCEPT_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"
TAG = sys.argv[1]
OUT = sys.argv[2]
BLOBS = os.path.join(OUT, "blobs", "sha256")
os.makedirs(BLOBS, exist_ok=True)
TOKEN = [""]
LOCK = threading.Lock()
DONE = [0]
TIMEOUT_S = float(os.environ.get("TIMEOUT_S", "20"))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


NOREDIR = urllib.request.build_opener(NoRedirect)


def token():
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    for _ in range(30):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read())["token"]
        except Exception as e:  # network
            print(f"token: retry ({type(e).__name__})", flush=True)
            time.sleep(5)
    raise SystemExit("token: gave up")


def authed(url, accept):
    with LOCK:
        tok = TOKEN[0]
    return urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}", "Accept": accept})


def fetch_json(url, accept):
    for _ in range(30):
        try:
            with urllib.request.urlopen(authed(url, accept), timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 401:
                with LOCK:
                    TOKEN[0] = token()
                continue
            print(f"json: retry ({e.code})", flush=True)
        except Exception as e:
            print(f"json: retry ({type(e).__name__})", flush=True)
        time.sleep(5)
    raise SystemExit(f"json: gave up on {url}")


def locate(digest):
    """The signed location of a blob; a fresh one per attempt."""
    for _ in range(30):
        try:
            req = authed(f"{REGISTRY}/blobs/{digest}", "*/*")
            try:
                with NOREDIR.open(req, timeout=60) as r:
                    return r.geturl()
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308):
                    return e.headers["Location"]
                raise
        except urllib.error.HTTPError as e:
            if e.code == 401:
                with LOCK:
                    TOKEN[0] = token()
                continue
            print(f"locate {digest[7:19]}: retry ({e.code})", flush=True)
        except Exception as e:
            print(f"locate {digest[7:19]}: retry ({type(e).__name__})", flush=True)
        time.sleep(5)
    raise SystemExit(f"locate: gave up on {digest}")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def fetch_blob(digest, size):
    path = os.path.join(BLOBS, digest[7:])
    part = path + ".part"
    if os.path.exists(path) and os.path.getsize(path) == size and sha_file(path) == digest:
        with LOCK:
            DONE[0] += size
        return f"{digest[7:19]} cached"
    attempt = 0
    since = time.time()
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
        if have == size:
            if sha_file(part) == digest:
                os.replace(part, path)
                with LOCK:
                    DONE[0] += size
                return f"{digest[7:19]} ok after {attempt} attempt(s), {size / 2**30:.2f} GiB"
            os.remove(part)
        attempt += 1
        try:
            loc = locate(digest)
            headers = {"Range": f"bytes={have}-"} if have else {}
            # A stream here runs ~35 s and then hangs; a short read timeout
            # resumes it (TIMEOUT_S, default 20 s) instead of waiting a minute.
            with urllib.request.urlopen(urllib.request.Request(loc, headers=headers), timeout=TIMEOUT_S) as r:
                resumed = have > 0 and r.status == 206
                with open(part, "ab" if resumed else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as e:
            now = os.path.getsize(part) if os.path.exists(part) else 0
            print(f"  {digest[7:19]} attempt {attempt}: {type(e).__name__} {str(e)[:70]} at {now / 2**20:.0f}/{size / 2**20:.0f} MiB", flush=True)
            time.sleep(3)


def main():
    with LOCK:
        TOKEN[0] = token()
    index = fetch_json(f"{REGISTRY}/manifests/{TAG}", ACCEPT_INDEX)
    amd = [m for m in index["manifests"] if m["platform"]["architecture"] == "amd64" and m["platform"]["os"] == "linux"]
    assert len(amd) == 1, amd
    amd = amd[0]
    print(f"index: {len(index['manifests'])} platforms; amd64 manifest {amd['digest']}", flush=True)
    t0 = time.time()
    fetch_blob(amd["digest"], amd["size"])  # the manifest, as the bytes the digest names
    with open(os.path.join(BLOBS, amd["digest"][7:]), "rb") as f:
        manifest_bytes = f.read()
    manifest = json.loads(manifest_bytes)
    print(f"manifest: mediaType {manifest['mediaType']}, config {manifest['config']['digest'][7:19]}, {len(manifest['layers'])} layers", flush=True)
    blobs = [manifest["config"]] + manifest["layers"]
    total = sum(b["size"] for b in blobs)
    print(f"to fetch: {total / 2**30:.2f} GiB in {len(blobs)} blobs", flush=True)

    def watch():
        last = DONE[0]
        while DONE[0] < total:
            time.sleep(30)
            with LOCK:
                d = DONE[0]
            parts = 0
            for name in os.listdir(BLOBS):
                if name.endswith(".part"):
                    parts += os.path.getsize(os.path.join(BLOBS, name))
            print(f"  {DONE[0] / 2**30:.2f} GiB verified, {parts / 2**30:.2f} GiB in flight, {(d - last) / 30 / 2**20:.1f} MiB/s done-rate, {time.time() - t0:.0f} s", flush=True)
            last = d

    threading.Thread(target=watch, daemon=True).start()
    order = sorted(blobs, key=lambda b: -b["size"])
    with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        for msg in ex.map(lambda b: fetch_blob(b["digest"], b["size"]), order):
            print(f"blob {msg}", flush=True)
    for b in blobs:
        p = os.path.join(BLOBS, b["digest"][7:])
        assert os.path.getsize(p) == b["size"], b
    name = f"docker.io/{REPO}:{TAG}"
    layout_index = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [{
            "mediaType": manifest["mediaType"],
            "digest": amd["digest"],
            "size": amd["size"],
            "platform": {"architecture": "amd64", "os": "linux"},
            "annotations": {"io.containerd.image.name": name, "org.opencontainers.image.ref.name": TAG},
        }],
    }
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(layout_index, f)
    with open(os.path.join(OUT, "oci-layout"), "w") as f:
        f.write('{"imageLayoutVersion": "1.0.0"}\n')
    print(f"layout complete in {time.time() - t0:.0f} s: {name} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
