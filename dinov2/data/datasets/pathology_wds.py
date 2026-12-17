# Pathology tile dataset (per-slide .tar shards of JPEG tiles) for DINOv2 SSL pre-training.
#
# Shards are uncompressed tars as written by the tiling scripts: per tile a "<key>.jpg"
# and a "<key>.json" member. This is a map-style dataset, so DINOv2's SHARDED_INFINITE
# sampler and DataLoader work unchanged. Only __len__, get_image_data() and get_target()
# are implemented; decoding and transforms come from ExtendedVisionDataset.
#
# INDEX: three numpy arrays, one entry per tile (shard id int32, data offset int64, size
# int32; 16 bytes per tile, about 2.8 GB for TCGA's 172.7M tiles), plus the list of
# shard paths. Built once from the manifest (build_manifest.py: one JSON line per tile
# with shard, name, offset, size), or by walking tar headers when there is no manifest.
# Cached as .npy files and memory-mapped, so every rank and DataLoader worker on a node
# shares one copy through the page cache. The previous index, a Python list of
# (shard_id, name) tuples, cost about 25-30 GB per process and grew in every forked
# worker as reference counting touched its pages.
#
# READ: one os.pread(fd, size, offset) per tile; each worker keeps a small LRU of open
# file descriptors. The previous read path, tarfile.open + extractfile(name), parsed every
# header in the tar for every tile: 546 ms per tile vs 1.4 us measured (LOGS 2026-12-01).
#
# Shards missing on this node (multi-node, each node holding a subset) are dropped at
# load time, so one index serves any subset of the shards.

import glob
import json
import logging
import os
import shutil
import tarfile
import time
from collections import OrderedDict
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from .extended import ExtendedVisionDataset

logger = logging.getLogger("dinov2")
INDEX_CACHE_VERSION = 3
DEFAULT_MAX_OPEN_HANDLES = 64
JPEG_SOI = b"\xff\xd8\xff"


def get_local_rank_info():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1)))
    return local_rank, local_world


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------
def raw_scan_jpgs(shard: str) -> Optional[List[Tuple[int, int]]]:
    """(data offset, size) of every .jpg member, by walking the 512-byte ustar headers.

    Returns None for archives the walk can't handle (GNU long names, PAX headers,
    unparseable sizes); the caller then falls back to tarfile.
    """
    out = []
    with open(shard, "rb") as f:
        while True:
            hdr = f.read(512)
            if len(hdr) < 512 or hdr[:1] == b"\x00":
                break
            raw_name = hdr[0:100].split(b"\x00", 1)[0]
            if raw_name == b"././@LongLink" or hdr[156:157] in (b"L", b"K", b"x", b"g"):
                return None
            size_field = hdr[124:136].split(b"\x00", 1)[0].strip()
            try:
                size = int(size_field, 8) if size_field else 0
            except ValueError:
                return None
            offset = f.tell()
            if raw_name.endswith(b".jpg"):
                out.append((offset, size))
            f.seek(offset + ((size + 511) // 512) * 512)
    return out


def scan_jpgs(shard: str) -> List[Tuple[int, int]]:
    try:
        out = raw_scan_jpgs(shard)
        if out is not None:
            return out
    except Exception as e:  # noqa: BLE001
        logger.warning(f"PathologyWDS: raw scan failed on {shard} ({e}); using tarfile")
    try:
        with tarfile.open(shard, "r") as tar:
            return [(m.offset_data, m.size) for m in tar.getmembers() if m.isfile() and m.name.endswith(".jpg")]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"PathologyWDS: skipping unreadable shard {shard}: {e}")
        return []


def parse_manifest(path: str) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """(shard names, shard id, offset, size) from a JSONL manifest. Fields other than
    shard / offset / size (e.g. name) are ignored. Uses pyarrow's streaming JSON reader
    when available (multi-threaded), else the json module."""
    t0 = time.time()
    shards: dict = {}
    parts = []
    try:
        import pyarrow as pa
        import pyarrow.json as pj

        schema = pa.schema([("shard", pa.string()), ("offset", pa.int64()), ("size", pa.int64())])
        reader = pj.open_json(
            path,
            read_options=pj.ReadOptions(block_size=1 << 26),
            parse_options=pj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"),
        )
        for batch in reader:
            cols = {n: batch.column(n) for n in ("shard", "offset", "size")}
            for n, c in cols.items():
                if c.null_count:
                    raise ValueError(f"manifest {path}: {c.null_count} line(s) without {n!r}")
            enc = cols["shard"].dictionary_encode()
            local = np.array([shards.setdefault(s, len(shards)) for s in enc.dictionary.to_pylist()], np.int32)
            parts.append(
                (
                    local[enc.indices.to_numpy(zero_copy_only=False)],
                    cols["offset"].to_numpy(),
                    cols["size"].to_numpy(),
                )
            )
    except ImportError:
        sid_buf, off_buf, size_buf = [], [], []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sid_buf.append(shards.setdefault(rec["shard"], len(shards)))
                off_buf.append(rec["offset"])
                size_buf.append(rec["size"])
        parts.append((np.array(sid_buf, np.int32), np.array(off_buf, np.int64), np.array(size_buf, np.int64)))

    if parts:
        sid = np.concatenate([p[0] for p in parts]).astype(np.int32, copy=False)
        off = np.concatenate([p[1] for p in parts]).astype(np.int64, copy=False)
        size = np.concatenate([p[2] for p in parts])
    else:
        sid, off, size = np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.int64)
    if len(size) and (size.min() <= 0 or size.max() >= 2**31 or off.min() < 0):
        raise ValueError(f"manifest {path}: offset/size out of range")
    names = [None] * len(shards)
    for s, i in shards.items():
        names[i] = s
    logger.info(f"PathologyWDS: parsed {len(sid):,d} manifest lines, {len(names):,d} shards in {time.time() - t0:.0f}s")
    return names, sid, off, size.astype(np.int32)


def scan_shards(paths: List[str], workers: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(shard id, offset, size) for every .jpg in `paths`, in a thread pool."""
    from concurrent.futures import ThreadPoolExecutor

    t0, last = time.time(), time.time()
    results = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for k, (i, r) in enumerate(ex.map(lambda i: (i, scan_jpgs(paths[i])), range(len(paths))), 1):
            results[i] = r
            if time.time() - last > 30 or k == len(paths):
                last = time.time()
                logger.info(f"PathologyWDS: scanned {k:,d}/{len(paths):,d} shards ({time.time() - t0:.0f}s)")
    counts = np.array([len(r) for r in results], np.int64)
    sid = np.repeat(np.arange(len(paths), dtype=np.int32), counts)
    flat = [t for r in results for t in r]
    off = np.array([t[0] for t in flat], np.int64)
    size = np.array([t[1] for t in flat], np.int32)
    return sid, off, size


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class PathologyWDS(ExtendedVisionDataset):
    """Map-style dataset over a directory of per-slide .tar shards.

    Args:
        root: directory containing the tar shards
        manifest: JSONL manifest (absolute, or relative to root) with shard, offset, size
            per tile. Without it, the shards matching `wildcard` are scanned.
        wildcard: glob selecting shards when there is no manifest. Default "*.tar"
        transform: DINOv2 image transform
        backend: "pread", the only read path (the old "tarfile" / "mmap" ones are gone)
        cache_index: keep the index as .npy files next to the manifest (or in root) and
            memory-map it. Without the cache every rank builds its own copy in memory.
        max_open_handles: per-worker LRU cap on open shard file descriptors
        num_workers: threads for scanning shards (no-manifest index build only)
    """

    def __init__(
        self,
        *,
        root: str,
        wildcard: str = "*.tar",
        transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        backend: str = "pread",
        cache_index: bool = True,
        max_open_handles: int = DEFAULT_MAX_OPEN_HANDLES,
        num_workers: int = 16,
        manifest: Optional[str] = None,
    ) -> None:
        super().__init__(root=root, transform=transform, target_transform=target_transform)
        if backend != "pread":
            raise ValueError(
                f"PathologyWDS: backend {backend!r} was removed; tiles are read with os.pread at "
                f"their index offsets (backend='pread')"
            )
        self.root = os.path.abspath(root)
        self.wildcard = wildcard
        self.cache_index = cache_index if not isinstance(cache_index, str) else cache_index.lower() != "false"
        self.max_open_handles = max(1, int(max_open_handles))
        self.num_workers = max(1, int(num_workers))
        self.manifest = None
        if manifest is not None:
            self.manifest = manifest if os.path.isabs(manifest) else os.path.join(self.root, manifest)

        self._fds: "OrderedDict[int, int]" = OrderedDict()
        self._fd_pid: Optional[int] = None
        self._index_dir: Optional[str] = None  # set when the arrays are memory-mapped from it

        t0 = time.time()
        self._load_index()
        if len(self._tile_shard) == 0:
            raise RuntimeError(f"PathologyWDS: no tiles found under {self.root}")
        self._check_sample()
        logger.info(
            f"PathologyWDS: {len(self._tile_shard):,d} tiles across {len(self._shards):,d} shards "
            f"(index ready in {time.time() - t0:.0f}s"
            + (", memory-mapped)" if self._index_dir else ", in memory)")
        )

    # ---------------- index ----------------
    def _cache_dir(self) -> str:
        if self.manifest is not None:
            return self.manifest + ".index"
        safe = self.wildcard.replace("*", "star").replace("/", "_").replace(".", "")
        return os.path.join(self.root, f".pathology_wds_index_{safe}")

    def _source_key(self) -> dict:
        """What the cached index was built from; a mismatch means rebuild."""
        if self.manifest is not None:
            st = os.stat(self.manifest)
            return {"manifest": self.manifest, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        shards = sorted(glob.glob(os.path.join(self.root, self.wildcard)))
        return {
            "glob": os.path.join(self.root, self.wildcard),
            "shards": [os.path.basename(s) for s in shards],
            "sizes": [os.path.getsize(s) for s in shards],
        }

    def _build(self):
        if self.manifest is not None:
            logger.info(f"PathologyWDS: building index from manifest {self.manifest}")
            names, sid, off, size = parse_manifest(self.manifest)
        else:
            paths = sorted(glob.glob(os.path.join(self.root, self.wildcard)))
            logger.info(f"PathologyWDS: scanning {len(paths):,d} shard(s) to build the index")
            names = [os.path.basename(p) for p in paths]
            sid, off, size = scan_shards(paths, self.num_workers)
        return names, sid, off, size

    def _write_cache(self, cache_dir, key, names, sid, off, size) -> bool:
        tmp = f"{cache_dir}.tmp.{os.getpid()}"
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            np.save(os.path.join(tmp, "shard.npy"), sid)
            np.save(os.path.join(tmp, "offset.npy"), off)
            np.save(os.path.join(tmp, "size.npy"), size)
            with open(os.path.join(tmp, "shards.json"), "w") as f:
                json.dump(names, f)
            with open(os.path.join(tmp, "meta.json"), "w") as f:
                json.dump({"version": INDEX_CACHE_VERSION, "n_tiles": int(len(sid)), "source": key}, f)
            shutil.rmtree(cache_dir, ignore_errors=True)
            os.replace(tmp, cache_dir)  # readers wait for the complete directory
            logger.info(f"PathologyWDS: wrote index cache {cache_dir}")
            return True
        except OSError as e:
            logger.warning(f"PathologyWDS: could not write index cache {cache_dir} ({e})")
            shutil.rmtree(tmp, ignore_errors=True)
            return False

    def _read_cache(self, cache_dir, key):
        try:
            with open(os.path.join(cache_dir, "meta.json")) as f:
                meta = json.load(f)
            if meta.get("version") != INDEX_CACHE_VERSION or meta.get("source") != key:
                return None
            with open(os.path.join(cache_dir, "shards.json")) as f:
                names = json.load(f)
            arrs = [np.load(os.path.join(cache_dir, f"{n}.npy"), mmap_mode="r") for n in ("shard", "offset", "size")]
            if any(len(a) != meta["n_tiles"] for a in arrs):
                return None
            return (names, *arrs)
        except (OSError, ValueError, KeyError):
            return None

    def _load_index(self) -> None:
        key = self._source_key()
        cache_dir = self._cache_dir()
        got = self._read_cache(cache_dir, key) if self.cache_index else None
        if got is None and self.cache_index:
            local_rank, local_world = get_local_rank_info()
            if local_rank == 0:
                built = self._build()
                if self._write_cache(cache_dir, key, *built):
                    got = self._read_cache(cache_dir, key)
                if got is None:
                    got = built
            else:
                t0 = time.time()
                while got is None and time.time() - t0 < 7200:
                    time.sleep(2.0)
                    got = self._read_cache(cache_dir, key)
                if got is None:
                    logger.warning(f"PathologyWDS: local rank {local_rank}: no index cache after 2 h; building")
                    got = self._build()
                else:
                    logger.info(f"PathologyWDS: local rank {local_rank}: loaded index (waited {time.time() - t0:.0f}s)")
        elif got is None:
            got = self._build()
        names, sid, off, size = got
        self._index_dir = cache_dir if isinstance(sid, np.memmap) else None

        # drop tiles whose shard is not on this node
        present = np.array([os.path.exists(os.path.join(self.root, n)) for n in names], bool)
        if not present.all():
            keep = present[np.asarray(sid)]
            logger.info(
                f"PathologyWDS: {int((~present).sum()):,d} of {len(names):,d} shards not under {self.root}; "
                f"{int((~keep).sum()):,d} tiles skipped"
            )
            idx = np.flatnonzero(keep)
            sid, off, size = np.asarray(sid)[idx], np.asarray(off)[idx], np.asarray(size)[idx]
            self._index_dir = None  # filtered copy lives in memory
        self._shards = [os.path.join(self.root, n) for n in names]
        self._tile_shard, self._tile_off, self._tile_size = sid, off, size

    def _check_sample(self, k: int = 16) -> None:
        """A few tiles must start with a JPEG marker and lie inside their shard, which
        catches a manifest whose offsets point at tar headers instead of member data."""
        rng = np.random.default_rng(0)
        for i in rng.choice(len(self._tile_shard), size=min(k, len(self._tile_shard)), replace=False):
            s, off, n = int(self._tile_shard[i]), int(self._tile_off[i]), int(self._tile_size[i])
            path = self._shards[s]
            if off + n > os.path.getsize(path):
                raise RuntimeError(f"PathologyWDS: tile {i} ({off}+{n}) runs past the end of {path}")
            head = os.pread(self._fd(s), 3, off)
            if head != JPEG_SOI:
                raise RuntimeError(
                    f"PathologyWDS: tile {i} at offset {off} of {path} starts with {head!r}, not a JPEG "
                    f"marker; the index offsets must be member data offsets (tarfile offset_data)"
                )

    # ---------------- reads ----------------
    def _fd(self, shard_id: int) -> int:
        pid = os.getpid()
        if self._fd_pid != pid:  # forked worker: never share descriptors with the parent
            self._fds, self._fd_pid = OrderedDict(), pid
        fd = self._fds.get(shard_id)
        if fd is not None:
            self._fds.move_to_end(shard_id)
            return fd
        while len(self._fds) >= self.max_open_handles:
            _, old = self._fds.popitem(last=False)
            try:
                os.close(old)
            except OSError:
                pass
        fd = os.open(self._shards[shard_id], os.O_RDONLY)
        self._fds[shard_id] = fd
        return fd

    def __getstate__(self):
        # descriptors are per process; memory-mapped arrays are reopened rather than
        # pickled (pickling a memmap copies the whole array into every worker)
        state = self.__dict__.copy()
        state["_fds"], state["_fd_pid"] = OrderedDict(), None
        if self._index_dir is not None:
            for k in ("_tile_shard", "_tile_off", "_tile_size"):
                state[k] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._index_dir is not None and self._tile_shard is None:
            self._tile_shard, self._tile_off, self._tile_size = (
                np.load(os.path.join(self._index_dir, f"{n}.npy"), mmap_mode="r") for n in ("shard", "offset", "size")
            )

    def __len__(self) -> int:
        return len(self._tile_shard)

    def get_image_data(self, index: int) -> bytes:
        s, off, n = int(self._tile_shard[index]), int(self._tile_off[index]), int(self._tile_size[index])
        data = os.pread(self._fd(s), n, off)
        if len(data) != n:
            raise IOError(f"PathologyWDS: short read {len(data)}/{n} bytes at {off} in {self._shards[s]}")
        return data

    def get_target(self, index: int) -> Any:
        """dummy (SSL)"""
        return 0


if __name__ == "__main__":
    # Build the index cache ahead of a training job (otherwise local rank 0 builds it at
    # startup while the other ranks wait):
    #   python -m dinov2.data.datasets.pathology_wds --root TILES [--manifest manifest.jsonl]
    import argparse

    ap = argparse.ArgumentParser(description="build the PathologyWDS index cache")
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--wildcard", default="*.tar")
    ap.add_argument("--num-workers", type=int, default=16)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ds = PathologyWDS(root=a.root, manifest=a.manifest, wildcard=a.wildcard, num_workers=a.num_workers)
    print(f"{len(ds):,d} tiles, {len(ds._shards):,d} shards, index dir {ds._index_dir}")
