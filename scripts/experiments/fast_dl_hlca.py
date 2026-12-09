import concurrent.futures
import os
import subprocess
import sys
import threading
import time
import urllib.request

URL = "https://datasets.cellxgene.cziscience.com/5f863718-02a6-46cb-83e7-52be988b915b.h5ad"
OUT = "/dev/shm/hlca_full.h5ad"
TOTAL = 21860171922
N_CHUNKS = 64
WORKERS = 16

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "wb") as f:
    f.truncate(TOTAL)

chunk_size = TOTAL // N_CHUNKS
ranges = []
for i in range(N_CHUNKS):
    s = i * chunk_size
    e = TOTAL - 1 if i == N_CHUNKS - 1 else (i + 1) * chunk_size - 1
    ranges.append((i, s, e))

done_bytes = 0
lock = threading.Lock()
t0 = time.time()

def download_chunk(item):
    global done_bytes
    idx, start, end = item
    expected = end - start + 1
    for attempt in range(12):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                got = 0
                with open(OUT, "r+b") as f:
                    f.seek(start)
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                        with lock:
                            done_bytes += len(buf)
                if got == expected:
                    return idx
                else:
                    with lock:
                        done_bytes -= got
                    raise IOError(f"chunk {idx} short read {got}/{expected}")
        except Exception as ex:
            print(f"[WARN] chunk {idx} attempt {attempt+1} failed: {ex}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chunk {idx} failed permanently")

print(f"[FAST_DL] Starting {WORKERS}-thread Range download ({TOTAL/1e9:.2f} GB) -> {OUT}", flush=True)
last_print = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(download_chunk, r) for r in ranges]
    while True:
        finished = sum(1 for fu in futs if fu.done())
        now = time.time()
        if now - last_print >= 15 or finished == N_CHUNKS:
            pct = 100.0 * done_bytes / TOTAL
            mbps = (done_bytes / 1e6) / max(now - t0, 1e-3)
            print(f"[PROG] {pct:5.1f}% ({done_bytes/1e9:.2f}/{TOTAL/1e9:.2f} GB) | {mbps:.1f} MB/s | chunks {finished}/{N_CHUNKS}", flush=True)
            last_print = now
        if finished == N_CHUNKS:
            break
        time.sleep(3)
    for fu in futs:
        fu.result()

actual = os.path.getsize(OUT)
assert actual == TOTAL, f"size mismatch {actual} != {TOTAL}"
print(f"[DOWNLOAD_OK] {actual} bytes in {time.time()-t0:.1f}s. Running audit_hlca.py...", flush=True)
subprocess.run(
    ["bash", "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion/env.sh", "/cloud/cloud-s3fs/zye/paper2_hlca/audit_hlca.py"],
    check=True,
)
print("[ALL_DONE]", flush=True)
