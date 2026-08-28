# Pathology Webdataset (.tar of tiles) for DINOv2 SSL pre-training
#
# Assumes data files are uncompressed .tar of tiles per WSI, containing paired members "<key>.jpg", "<key>.json" as produced by original
# tiling script. This class builds a flat index of (shard_path, jpg_member_name) across all shards (standard map-style dataset). This is to
# make use of the DINOv2 SHARDED_INFINITE sampler and DataLoader
#
# We only implement __len__, get_target() and get_image_data(), decoding and transform are inherited from ExtendedVisionDataset

import glob
import tarfile
import logging
import time
import os
import pickle

from collections import OrderedDict
from typing import Any, Callable, Optional

from .extended import ExtendedVisionDataset

logger = logging.getLogger("dinov2")
INDEX_CACHE_VERSION = 2
DEFAULT_MAX_OPEN_HANDLES = 64


def get_local_rank_info():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1)))
    return local_rank, local_world


class PathologyWDS(ExtendedVisionDataset):
    """
    Map-style dataset over a directory of per-slide .tar shards

    Args:
        root: directory containing the tar shards
        wildcard: glob selecting shards. Default "*.tar"
        transform: DINOv2 image transform
        backend: "tarfile" or "mmap", stdlib or wids MMIndexedTar
        cache_index: flag to cache index locally for performance
        max_open_handles: per worker LRU cap for open shard readers

    """

    def __init__(
        self,
        *,
        root: str,
        wildcard: str = "*.tar",
        transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        backend: str = "tarfile",
        cache_index: bool = True,
        max_open_handles: int = DEFAULT_MAX_OPEN_HANDLES,
        num_workers: int = 16,
        manifest: Optional[str] = None,
    ) -> None:
        super().__init__(root=root, transform=transform, target_transform=target_transform)
        if backend not in ["tarfile", "mmap"]:
            raise ValueError(f"Backed must be one of 'tarfile' or 'mmap', got {backend!r}")
        self.root = root
        self.wildcard = wildcard
        self.backend = backend
        self.cache_index = cache_index
        self.max_open_handles = max(1, int(max_open_handles))
        self.num_workers = max(1, int(num_workers))
        self.manifest = manifest

        self._handles: "OrderedDict[int, Any]" = OrderedDict()
        self._handle_pid: Optional[int] = None

        self._shards: list = []
        self._index: list = []

        if self.manifest is not None:
            self._load_from_manifest()
        else:
            self._build_or_load_index()
        if len(self._index) == 0:
            raise RuntimeError(f"PathologyWDS: no tiles found under {root}/{wildcard}")
        logger.info(
            f"PathologyWDS[{self.backend}]: {len(self._index):,d} tiles"
            f"across {len(self._shards):,d} shards ({wildcard})"
        )

    # index things

    def _load_from_manifest(self) -> None:
        import json

        path = self.manifest
        if not os.path.isabs(path):
            path = os.path.join(self.root, path)
        logger.info(f"Pathology WDS: loading index from manifest {path}")

        shard_ids: dict = {}
        present: dict = {}
        self._shards = []
        self._index = []
        skipped_missing = 0

        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                base = rec["shard"]
                if base not in present:
                    present[base] = os.path.exists(os.path.join(self.root, base))
                if not present[base]:
                    skipped_missing += 1
                    continue
                sid = shard_ids.get(base)
                if sid is None:
                    sid = len(self._shards)
                    shard_ids[base] = sid
                    self._shards.append(os.path.join(self.root, base))
                self._index.append((sid, rec["name"]))

        logger.info(
            f"PathologyWDS: manifest gave {len(self._index):,d} tiles across "
            f"{len(self._shards):,d} shards present under {self.root}"
            + (f" ({skipped_missing:,d} tiles skipped: shard not on this node)" if skipped_missing else "")
        )

    def _index_cache_path(self) -> str:
        safe = self.wildcard.replace("*", "star").replace("/", "_").replace(".", "")
        print(f"index cache path: {os.path.join(self.root, f".pathology_wds_index_{safe}.pkl")}")
        return os.path.join(self.root, f".pathology_wds_index_{safe}.pkl")

    def _load_cache(self):
        cache_path = self._index_cache_path()
        if not (self.cache_index and os.path.exists(cache_path)):
            return None
        try:
            with open(cache_path, "rb") as f:
                payload = pickle.load(f)
            if (
                isinstance(payload, dict)
                and payload.get("version") == INDEX_CACHE_VERSION
                and isinstance(payload.get("shards"), list)
                and isinstance(payload.get("index"), list)
            ):
                return payload["shards"], payload["index"]
            logger.warning(f"PathologyWDS: index cache {cache_path} incompatible(version/format); rebuilding")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"PathologyWDS: failed to load index cache ({e}); rebuilding")
        return None

    @staticmethod
    def _scan_shard(args):
        shard_id, shard = args
        try:
            names = PathologyWDS._raw_scan_names(shard)
            if names is not None:
                return shard_id, names
        except Exception as e:  # noqa: BLE001
            logger.warning(f"PathologyWDS: raw scan failed on {shard} ({e}); using tarfile")
        # fallback: robust but slow
        try:
            with tarfile.open(shard, "r") as tar:
                names = [n for n in tar.getnames() if n.endswith(".jpg")]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"PathologyWDS: skipping unreadable shard {shard}: {e}")
            names = []
        return shard_id, names

    @staticmethod
    def _raw_scan_names(shard):
        """faster that tar.getmembers() and tar.getname() by just walking the ustart headers to get the .jpg member names"""
        names = []
        with open(shard, "rb") as f:
            while True:
                hdr = f.read(512)
                if len(hdr) < 512 or hdr[:1] == b"\x00":
                    break
                raw_name = hdr[0:100].split(b"\x00", 1)[0]
                # GNU long-name / PAX extension entries -> bail to tarfile
                if raw_name in (b"././@LongLink",) or hdr[156:157] in (b"L", b"K", b"x", b"g"):
                    return None
                name = raw_name.decode("utf-8", "replace")
                size_field = hdr[124:136].split(b"\x00", 1)[0].strip()
                try:
                    size = int(size_field, 8) if size_field else 0
                except ValueError:
                    return None  # unparseable size -> fall back
                offset_data = f.tell()
                if name.endswith(".jpg"):
                    names.append(name)
                f.seek(offset_data + ((size + 511) // 512) * 512)
        return names

    def _build_index(self):
        shards = sorted(glob.glob(os.path.join(self.root, self.wildcard)))
        logger.info(
            f"PathologyWDS: scanning {len(shards)} shard(s) with " f"{self.num_workers} worker(s) to build index..."
        )
        index = []
        if self.num_workers > 1 and len(shards) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                for shard_id, names in ex.map(self._scan_shard, enumerate(shards)):
                    for name in names:
                        index.append((shard_id, name))
        else:
            for shard_id, shard in enumerate(shards):
                _, names = self._scan_shard((shard_id, shard))
                for name in names:
                    index.append((shard_id, name))
        return shards, index

    def _write_cache(self, shards, index):
        if not self.cache_index:
            return
        cache_path = self._index_cache_path()
        try:
            tmp = cache_path + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                pickle.dump(
                    {"version": INDEX_CACHE_VERSION, "shards": shards, "index": index},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp, cache_path)
            logger.info(f"PathologyWDS: wrote index cache to {cache_path}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Path0logyWDS: could not write index cache {e}")

    def _build_or_load_index(self) -> None:
        # valid cache exists so just load it
        cached = self._load_cache()
        if cached is not None:
            self._shards, self._index = cached
            logger.info(f"PathologyWDS: loaded cached index ({len(self._index):,d} tiles)")
            return

        # no cache yet, index is built per node. each nodes owns its local shard and its local cache
        # index is built in the local_rank 0
        local_rank, local_world = get_local_rank_info()

        if local_world <= 1:
            shards, index = self._build_index()
            self._write_cache(shards, index)
            self._shards, self._index = shards, index
            return

        cache_path = self._index_cache_path()
        if local_rank == 0:
            shards, index = self._build_index()
            self._write_cache(shards, index)
            self._shards, self._index = shards, index
        else:
            if not self._cache_index:
                self._shards, self._index = self._build_index()
                return
            waited = 0.0
            poll, timeout = 2.0, 3600.00
            while not os.path.exists(cache_path):
                time.sleep(poll)
                waited += poll
                if waited >= timeout:
                    logger.warning(
                        f"PathologWDS: local_rank {local_rank} timed out waiting for " f"{cache_path}; building locally"
                    )
                    self._shards, self._index = self._build_index()
                    return
            time.sleep(1.0)
            cached = self._load_cache()
            if cached is None:
                logger.warning(f"PathologyWDS: local_rank {local_rank} could not load node cache: building locally")
                self._shards, self._index = self._build_index()
            else:
                self._shards, self._index = cached
                logger.info(
                    f"PathologyWDS: local_rank {local_rank} loaded index from node-local cache "
                    f"(waited {waited:.0f}s)"
                )

        # cache_path = self._index_cache_path()
        # if self.cache_index and os.path.exists(cache_path):
        #     # load cache if available
        #     try:
        #         with open(cache_path, "rb") as f:
        #             self._shards, self._index = pickle.load(f)
        #         logger.info(f"PathologyWDS: loaded cached index from {cache_path}")
        #         return
        #     except Exception as e:
        #         logger.warning(f"PathologWDS: failed to load index cache ({e}); rebuilding")

        # shards = sorted(glob.glob(os.path.join(self.root, self.wildcard)))
        # logger.info(f"PathologyWDS: scanning {len(shards)} shard(s) to build index ...")

        # self._shards = shards
        # self._index = []
        # for shard_id, shard in enumerate(self._shards):
        #     try:
        #         with tarfile.open(shard, "r") as tar:
        #             for name in tar.getnames():
        #                 if name.endswith(".jpg"):
        #                     self._index.append((shard_id, name))
        #     except Exception as e:
        #         logger.warning(f"PathologyWDS: skipping unreadable shard {shard}: {e}")

        # # if you just built the index then cache it
        # if self.cache_index:
        #     try:
        #         payload = {
        #             "version": INDEX_CACHE_VERSION,
        #             "shards": self._shards,
        #             "index": self._index,
        #         }
        #         with open(cache_path, "wb") as f:
        #             pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        #         logger.info(f"PathologyWDS: wrote index cache to {cache_path}")
        #     except Exception as e:
        #         logger.warning(f"PathologyWDS: could not write index cachce({e})")

    def _reset_handles_if_forked(self) -> None:
        pid = os.getpid()
        if self._handle_pid != pid:
            self._handles = OrderedDict()
            self._handle_pid = pid

    def _evict_if_needed(self, keep_shard_id: int) -> None:
        while len(self._handles) > self.max_open_handles:
            evicted = False
            for sid in list(self._handles.keys()):
                if sid == keep_shard_id:
                    continue
                old = self._handles.pop(sid)
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
                evicted = True
                break
            if not evicted:
                break

    def _get_handle(self, shard_id: int):
        # try to get handle if created
        self._reset_handles_if_forked()
        handle = self._handles.get(shard_id)
        if handle is not None:
            self._handles.move_to_end(shard_id)
            return handle
        else:
            # if not then retrieve from shards
            shard_path = self._shards[shard_id]
            if self.backend == "tarfile":
                handle = tarfile.open(shard_path, "r")
            else:
                from wids.wids_mmtar import MMIndexedTar

                handle = MMIndexedTar(shard_path, verbose=False)

            if handle is None:
                raise RuntimeError(f"PathologyWDS: {self.backend} reader returned None for {shard_path}")
        self._handles[shard_id] = handle
        self._evict_if_needed(keep_shard_id=shard_id)
        return handle

    # vision dataset required funcs
    def __len__(self) -> int:
        return len(self._index)

    def get_image_data(self, index: int) -> bytes:
        shard_id, member = self._index[index]
        handle = self._get_handle(shard_id)
        if self.backend == "tarfile":
            f = handle.extractfile(member)
            if f is None:
                raise RuntimeError(f"PathologyWDS: could not extract {member} from {self._shards[shard_id]}")
            return f.read()
        else:
            _name, data = handle.get_by_name(member)
            return bytes(data)

    def get_target(self, index: int) -> Any:
        """dummy for now (SSL)"""
        return 0


"""
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# debug stuff for index building:
# single shard scan
python -c "
import time
from dinov2.data.datasets.pathology_wds import PathologyWDS
import glob
shard = sorted(glob.glob('/opt/gpudata/tcga-primary-tumor-dx-tiles/*.tar'))[0]
print('scanning', shard)
t = time.time()
names = PathologyWDS._raw_scan_names(shard)
print(f'{len(names) if names else 0} jpgs in {time.time()-t:.2f}s (None={names is None})')
"
# all shards
python -c "
import glob, time
from dinov2.data.datasets.pathology_wds import PathologyWDS
for s in sorted(glob.glob('/opt/gpudata/tcga-primary-tumor-dx-tiles/*.tar')):
    t=time.time(); n=PathologyWDS._raw_scan_names(s)
    dt=time.time()-t
    if dt > 1.0 or n is None: print('SLOW/BAD:', s, dt, 'None' if n is None else len(n))
print('done scanning all')
"

# cold storage
TCGA-ZU-A8S4-01Z-00-DX1_90E3AC43-66E2-41E6-8253-487B95B4D7C9.tar
python3 -c "
import time, glob, os
shards = sorted(glob.glob('/opt/gpudata/tcga-primary-tumor-dx-tiles/*.tar'))
s = shards[150]  # middle, likely cold
# s = glob.glob("/opt/gpudata/tcga-primary-tumor-dx-tiles/TCGA-ZU-A8S4-01Z-00-DX1_90E3AC43-66E2-41E6-8253-487B95B4D7C9.tar")
t=time.time(); fd=open(s,'rb'); print(f'open: {time.time()-t:.3f}s')
t=time.time(); h=fd.read(512); print(f'read 512B: {time.time()-t:.3f}s')
t=time.time(); fd.seek(0,2); sz=fd.tell(); print(f'seek-to-end (size={sz/1e6:.0f}MB): {time.time()-t:.3f}s')
fd.close()
"

python3 -c "
import time, glob
from dinov2.data.datasets.pathology_wds import PathologyWDS
s = sorted(glob.glob('/opt/gpudata/tcga-primary-tumor-dx-tiles/*.tar'))[5000]
t=time.time(); n=PathologyWDS._raw_scan_names(s); print(f'{len(n) if n else n} names in {time.time()-t:.3f}s')
"

python3 -c "
import cProfile, pstats, glob, time, io
shards = sorted(glob.glob('/opt/gpudata/tcga-primary-tumor-dx-tiles/*.tar'))
s = shards[5000]

# raw inline copy of the scan so cProfile sees the lines
def scan(path):
    names=[]
    with open(path,'rb') as f:
        while True:
            hdr=f.read(512)
            if len(hdr)<512 or hdr[:1]==b'\x00': break
            raw=hdr[0:100].split(b'\x00',1)[0]
            name=raw.decode('utf-8','replace')
            size=int(hdr[124:136].split(b'\x00',1)[0].strip() or b'0',8)
            off=f.tell()
            if name.endswith('.jpg'): names.append(name)
            f.seek(off+((size+511)//512)*512)
    return names

# count how many members total (jpg + json + maybe others?)
def count_all(path):
    n=0; kinds={}
    with open(path,'rb') as f:
        while True:
            hdr=f.read(512)
            if len(hdr)<512 or hdr[:1]==b'\x00': break
            name=hdr[0:100].split(b'\x00',1)[0].decode('utf-8','replace')
            size=int(hdr[124:136].split(b'\x00',1)[0].strip() or b'0',8)
            typ=hdr[156:157]
            kinds[typ]=kinds.get(typ,0)+1
            n+=1
            f.seek(f.tell()+((size+511)//512)*512)
    return n, kinds

t=time.time(); total,kinds=count_all(s); print(f'TOTAL members: {total} in {time.time()-t:.2f}s, typeflags={kinds}')
cProfile.run('scan(s)','/tmp/prof.out')
p=pstats.Stats('/tmp/prof.out'); p.sort_stats('cumulative'); p.print_stats(12)
"
"""
