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
import os
import pickle

from collections import OrderedDict
from typing import Any, Callable, Optional
from extended import ExtendedVisionDataset

logger = logging.getLogger("dinov2")
DEFAULT_MAX_OPEN_HANDLES = 64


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
        backend: str = "tarfile" | "mmap",
        cache_index: bool = True,
        max_open_handles: int = DEFAULT_MAX_OPEN_HANDLES,
    ) -> None:
        if backend not in ["tarfile", "mmap"]:
            raise ValueError(f"Backed must be one of 'tarfile' or 'mmap', got {backend!r}")
        self.root = root
        self.wildcard = wildcard
        self.backend = backend
        self.cache_index = (cache_index,)
        self.max_open_handles = int(max_open_handles)

        self._handles: "OrderedDict[int, Any]" = OrderedDict()
        self._handle_pid: Optional[int] = None

        self._shards: list = []
        self._index: list = []

        self.build_or_load_index()
        if len(self._index) == 0:
            raise RuntimeError(f"PathologyWDS: no tiles found under {root}/{wildcard}")
        logger.info(
            f"PathologyWDS[{self.backend}]: {len(self._index):,d} tiles"
            f"across {len(self._shards):,d} shards ({wildcard})"
        )

    # index things
    def _index_cache_path(self) -> str:
        safe = self.wildcard.replace("*", "star").replace("/", "_").replace(".", "")
        return os.path.join(self.root, f".pathology_wds_index_{safe}.pkl")

    def _build_or_load_index(self) -> None:
        cache_path = self._index_cache_path()
        if self._cache_index and os.path.exists(cache_path):
            # load cache if available
            try:
                with open(cache_path, "rb") as f:
                    self._shards, self._index = pickle.load(f)
                logger.info(f"PathologyWDS: loaded cached index from {cache_path}")
                return
            except Exception as e:
                logger.warning(f"PathologWDS: failed to load inde cache ({e}); rebuilding")

        shards = sorted(glob.glob(os.path.join(self.root, self.wildcard)))
        logger.info(f"PathologyWDS: scanning {len(shards)} shard(s) to build index ...")

        self._shards = shards
        self._index = []
        for shard_id, shard in enumerate(self._shards):
            try:
                with tarfile.open(shard, "r") as tar:
                    for name in tar.getname():
                        if name.endswith("jpg"):
                            self._index.append((shard_id, name))
            except Exception as e:
                logger.warning(f"PathologyWDS: skipping unreadable shard {shard}: {e}")

        # if you just built the index then cache it
        if self.cache_index:
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump((self._shards, self._index), f, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(f"PathologyWDS: wrote index cache to {cache_path}")
            except Exception as e:
                logger.warning(f"PathologyWDS: could not write index cachce({e})")

    def _reset_handles_if_forked(self) -> None:
        pid = os.getpid()
        if self._handle_pid != pid:
            self._handles = OrderedDict()
            self._handle_pid = pid

    def _evict_if_needed(self) -> None:
        while len(self._handles) > self.max_open_handles:
            _, old = self._handles.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass

    def _get_handle(self, shard_id: int):
        self._reset_handles_if_forked()
        handle = self._handles.get(shard_id)
        if handle is not None:
            self._handles.move_to_end(shard_id)
            return handle

        shard_path = self._shards[shard_id]
        if self.backend == "tarfile":
            handle = tarfile.open(shard_path, "r")
        else:
            from wids.wids_mmtar import MMIndexedTar

            handle = MMIndexedTar(shard_path, verbose=False)

        self._handles[shard_id] = handle
        self._evict_if_needed()
        return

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
