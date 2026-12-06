"""Download a manageable subset of the Karlsson et al. 77 GHz FMCW radar dataset.

Source: Zenodo record 5845259, "Radar measurements on drones, birds and humans with a
77GHz FMCW sensor" (CC-BY-4.0). The full file is a 1.55 GB pickled numpy object array of
shape (130, 6): one row per measurement, columns = [label, IQ matrix, range, time, split, edge].

Instead of downloading 1.55 GB, this script:
  1. walks the pickle byte stream with HTTP range requests, reading only the small headers
     and skipping the large IQ blobs (the file is never unpickled, so no code from the
     download is ever executed);
  2. builds an index of every measurement (label, number of segments, byte offset);
  3. downloads only the selected scan segments. Each IQ matrix is stored column-major
     (Fortran order), so one segment = 1280 complex128 values = 20 KB of contiguous bytes.

Output: data/raw/karlsson_77ghz/index.json and subset.npz (complex64 IQ + metadata).
Run from the project root:  .venv\\Scripts\\python scripts\\download_data.py
"""
from __future__ import annotations

import json
import pickletools
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

URL = "https://zenodo.org/api/records/5845259/files/data_SAAB_SIRS_77GHz_FMCW.npy/content"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "karlsson_77ghz"
CHUNK = 64 * 1024          # bytes per header range request
BIG = 32 * 1024            # byte blobs larger than this are skipped, not read
SEG_BYTES = 1280 * 16      # one scan segment: 1280 complex128 samples
BLOCK = 20                 # consecutive segments fetched per range request

# How many segments to keep per label (None = all of them). Birds and drones are the
# main classes; the corner reflector is static clutter; humans are kept only as an
# UNSEEN anomaly set (never used to train the classifier).
QUOTA = {
    "seagull": 800, "black-headed gull": 800, "pigeon": None, "raven": None, "heron": None,
    "seagull and black-headed gull": None,
    "D1": 300, "D2": 300, "D3": 300, "D4": 300, "D5": 300, "D6": 300,
    "CR": 800,
    "human_walk": 300, "human_run": 300,
}

COLUMN_DTYPES = ("<f8", "<f8", "u1", "u1")   # range (m), time (s), split (1/2/3), edge (bool)

session = requests.Session()
downloaded = 0
MIN_INTERVAL = 1.1          # seconds between requests: Zenodo rate-limits anonymous clients
_lock = threading.Lock()
_last_request = [0.0]


def resolve_url() -> str:
    r = session.head(URL, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return r.url


def _throttle() -> None:
    """Space requests out (shared across download threads)."""
    with _lock:
        wait = _last_request[0] + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()


def get_range(url: str, start: int, end: int, retries: int = 10) -> bytes:
    """GET bytes [start, end] inclusive, retrying on network errors and rate limits."""
    global downloaded
    for attempt in range(retries):
        _throttle()
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 429:           # rate limited: wait as long as the server asks
                wait = int(r.headers.get("Retry-After", 60)) + 1
                print(f"  rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            if r.status_code != 206:
                raise IOError(f"expected 206 Partial Content, got {r.status_code}")
            data = r.content
            if len(data) != end - start + 1:
                raise IOError("short read")
            downloaded += len(data)
            return data
        except (requests.RequestException, IOError) as e:
            wait = min(60, 2 ** attempt)
            print(f"  range {start}-{end} failed ({e}); retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("download failed after retries")


class RangeFile:
    """Minimal read-only file object over HTTP range requests, with seek()."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0
        self.buf_start, self.buf = 0, b""

    def _ensure(self, n: int) -> None:
        end = self.pos + n
        if self.buf_start <= self.pos and end <= self.buf_start + len(self.buf):
            return
        fetch_end = min(self.size, max(end, self.pos + CHUNK)) - 1
        self.buf_start, self.buf = self.pos, get_range(self.url, self.pos, fetch_end)

    def read(self, n: int) -> bytes:
        self._ensure(n)
        off = self.pos - self.buf_start
        self.pos += n
        return self.buf[off:off + n]

    def readline(self) -> bytes:
        out = b""
        while not out.endswith(b"\n"):
            out += self.read(1)
        return out

    def tell(self) -> int:
        return self.pos

    def seek(self, pos: int) -> None:
        self.pos = pos


LEN_PREFIX = {"bytes1": 1, "bytes4": 4, "bytes8": 8, "unicodestring1": 1,
              "unicodestring4": 4, "unicodestring8": 8, "bytearray8": 8}


def walk(f: RangeFile):
    """Yield (op_name, value_or_(offset,length)) for every pickle opcode, skipping big blobs."""
    while True:
        code = f.read(1).decode("latin-1")
        op = pickletools.code2op[code]
        arg = op.arg
        if arg is None:
            yield op.name, None
        elif arg.name in LEN_PREFIX:
            k = LEN_PREFIX[arg.name]
            n = int.from_bytes(f.read(k), "little")
            if n > BIG:
                yield op.name, ("blob", f.tell(), n)
                f.seek(f.tell() + n)
            else:
                raw = f.read(n)
                yield op.name, raw.decode("utf-8") if "unicode" in arg.name else raw
        else:
            yield op.name, arg.reader(f)
        if op.name == "STOP":
            return


def build_index(url: str, size: int) -> list[dict]:
    """Group opcodes into array elements and decode each row's 6 fields."""
    f = RangeFile(url, size)
    magic = f.read(8)
    assert magic[:6] == b"\x93NUMPY", "not a .npy file"
    hl = struct.unpack("<H", f.read(2))[0] if magic[6] == 1 else struct.unpack("<I", f.read(4))[0]
    f.read(hl)

    memo, last = {}, None
    elements, cur = [], None
    for name, val in walk(f):
        if name in ("BINPUT", "LONG_BINPUT"):
            memo[val] = last
            continue
        if name in ("BINGET", "LONG_BINGET"):
            last = memo.get(val)
            if val == 0:                       # memo 0 = numpy _reconstruct: new element
                cur = {"dtype": None, "data": None}
                elements.append(cur)
            elif isinstance(last, str) and cur is not None and cur["dtype"] is None:
                cur["dtype"] = last            # re-used dtype string such as 'c16'
            continue
        if name in ("BINUNICODE", "SHORT_BINUNICODE"):
            if cur is not None and cur["dtype"] is None:
                cur["dtype"] = val             # first string of an element = its dtype
            last = val
        elif name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8"):
            if cur is not None:
                cur["data"] = val
            last = None
        else:
            last = ("global", val) if name in ("GLOBAL", "STACK_GLOBAL") else val
    return elements


def decode_label(el: dict) -> str:
    """Labels are numpy unicode arrays: UTF-32 little-endian bytes."""
    return el["data"].decode("utf-32-le").rstrip(chr(0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    url = resolve_url()
    size = int(session.head(url, timeout=60).headers["Content-Length"])
    print(f"Remote file: {size / 1e6:.1f} MB")

    idx_path = OUT / "index.json"
    if idx_path.exists():
        rows = json.loads(idx_path.read_text())
        print(f"Index loaded ({len(rows)} measurements)")
    else:
        el_path = OUT / "elements.json"         # cache of the raw walk (expensive to redo)
        if el_path.exists():
            els = json.loads(el_path.read_text())
            for el in els:
                d = el["data"]
                el["data"] = tuple(d) if isinstance(d, list) else bytes.fromhex(d) if d is not None else None
        else:
            print("Mapping the file structure with range requests ...", flush=True)
            els = build_index(url, size)
            el_path.write_text(json.dumps([{"dtype": e["dtype"], "data": list(e["data"]) if isinstance(
                e["data"], tuple) else e["data"].hex() if e["data"] is not None else None} for e in els]))
        print(f"{len(els)} array elements; dtypes of the first row: {[e['dtype'] for e in els[:6]]}")
        assert len(els) % 6 == 0, f"unexpected element count {len(els)}"
        rows = []
        for i in range(0, len(els), 6):
            label = decode_label(els[i])
            kind, off, n = els[i + 1]["data"]
            assert n % SEG_BYTES == 0, "IQ blob is not a whole number of 1280 x complex128 segments"
            n_seg = n // SEG_BYTES
            # The pickle re-uses dtype objects by reference after the first row, so the dtype
            # of each column is taken from its fixed position (see ReadMe.txt) and the byte
            # size is checked against the number of segments.
            vals = []
            for el, dt in zip(els[i + 2:i + 6], COLUMN_DTYPES):   # range, time, split, edge
                d = el["data"]
                if isinstance(d, tuple):
                    d = get_range(url, d[1], d[1] + d[2] - 1)
                assert len(d) == n_seg * np.dtype(dt).itemsize, f"row {i // 6}: size mismatch"
                vals.append(np.frombuffer(d, dtype=dt).astype(float if dt == "<f8" else int).tolist())
            rows.append({"row": i // 6, "label": label, "n_seg": n // SEG_BYTES, "offset": off,
                         "range_m": vals[0], "time_s": vals[1], "split": vals[2], "edge": vals[3]})
        idx_path.write_text(json.dumps(rows))
        print(f"Index built: {len(rows)} measurements, {downloaded / 1e6:.1f} MB read")

    if "--index-only" in sys.argv:
        return 0

    # Choose segments: evenly spread blocks of BLOCK consecutive segments per measurement.
    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    rng = np.random.default_rng(42)
    plan = []                                  # (row, first_seg, count)
    for label, rs in sorted(by_label.items()):
        total = sum(r["n_seg"] for r in rs)
        quota = QUOTA.get(label, 0)
        want = total if quota is None else min(quota, total)
        for r in rs:
            k = int(round(want * r["n_seg"] / total))      # proportional per measurement
            n_blocks = max(1, int(np.ceil(k / BLOCK))) if k else 0
            starts = np.linspace(0, max(0, r["n_seg"] - BLOCK), n_blocks).astype(int) if n_blocks else []
            segs = sorted({g for s in starts for g in range(s, min(s + BLOCK, r["n_seg"]))})
            # merge the wanted segment indices into non-overlapping runs of <= BLOCK segments
            run = []
            for g in segs + [None]:
                if run and (g is None or g != run[-1] + 1 or len(run) == BLOCK):
                    plan.append((r["row"], run[0], len(run)))
                    run = []
                if g is not None:
                    run.append(g)
        print(f"  {label:<32} {total:>6} segments available, keeping ~{want}")

    row_by_id = {r["row"]: r for r in rows}

    def fetch(p):
        row, s, c = p
        r = row_by_id[row]
        start = r["offset"] + s * SEG_BYTES
        raw = get_range(url, start, start + c * SEG_BYTES - 1)
        iq = np.frombuffer(raw, dtype="<c16").reshape(c, 1280).astype(np.complex64)
        return row, s, iq

    print(f"Downloading {len(plan)} blocks (~{len(plan) * BLOCK * SEG_BYTES / 1e6:.0f} MB) ...", flush=True)
    iq_list, meta = [], []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i, (row, s, iq) in enumerate(ex.map(fetch, plan), 1):
            r = row_by_id[row]
            for j in range(iq.shape[0]):
                g = s + j
                iq_list.append(iq[j])
                meta.append((r["label"], row, g, r["time_s"][g], r["range_m"][g],
                             int(r["split"][g]), int(r["edge"][g])))
            if i % 25 == 0:
                print(f"  {i}/{len(plan)} blocks, {downloaded / 1e6:.0f} MB so far", flush=True)

    labels, rws, segs, times, ranges, splits, edges = map(np.array, zip(*meta))
    np.savez_compressed(OUT / "subset.npz", iq=np.stack(iq_list), label=labels, row=rws, seg=segs,
                        time_s=times, range_m=ranges, split=splits, edge=edges)
    print(f"Saved {len(iq_list)} segments to {OUT / 'subset.npz'}; total downloaded {downloaded / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
