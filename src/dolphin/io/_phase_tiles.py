"""Share decoded linked SLCs across interferogram pairs in one mosaic run."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from threading import Lock
from xml.etree import ElementTree

import numpy as np
from osgeo import gdal

from dolphin._native import dolphin_core


def _sources(ds: gdal.Dataset) -> tuple[str, str] | None:
    """Recognize Dolphin's simple, full-resolution, conjugate-product VRT."""
    if ds.GetDriver().ShortName != "VRT" or ds.RasterCount != 1:
        return None
    xml = ds.GetMetadata("xml:VRT")
    if not xml:
        return None
    band = ElementTree.fromstring(xml[0]).find("VRTRasterBand")
    if (
        band is None
        or band.get("dataType") != "CFloat32"
        or band.get("subClass") != "VRTDerivedRasterBand"
        or band.findtext("PixelFunctionType") != "cmul"
        or sorted(child.tag for child in band if child.tag != "NoDataValue")
        != ["PixelFunctionType", "SimpleSource", "SimpleSource"]
    ):
        return None
    paths = []
    for source in band.findall("SimpleSource"):
        # Cropping, scaling, resampling, masks and subdatasets must go
        # through GDAL. Its exported XML includes the default SourceBand.
        if (
            source.attrib
            or [c.tag for c in source] != ["SourceFilename", "SourceBand"]
            or source.findtext("SourceBand") != "1"
            or source[0].get("relativeToVRT") != "0"
        ):
            return None
        name = source[0].text
        if not name or not name.endswith(".slc.tif") or not Path(name).is_absolute():
            return None
        paths.append(name)
    return paths[0], paths[1]


class _Tile:
    def __init__(self, size: int):
        self.size = size
        self.lock = Lock()
        self.array: np.ndarray | None = None

    def load(self, path: str, height: int, width: int) -> np.ndarray | None:
        # A new reference is often requested simultaneously by three date
        # pairs. Hold only this tile's lock during I/O. Never share GDAL
        # dataset handles across threads.
        with self.lock:
            if self.array is None:
                ds = gdal.Open(path)
                if (
                    ds.RasterCount != 1
                    or ds.RasterYSize != height
                    or ds.RasterXSize != width
                    or ds.GetRasterBand(1).DataType != gdal.GDT_CFloat32
                ):
                    return None
                data = ds.ReadAsArray()
                data.flags.writeable = False
                self.array = data
            return self.array


class PhaseTileCache:
    """Retain up to `max_bytes` of source SLCs across merge workers.

    This cache lives for one call to `merge_by_date`. Evict the least
    recently used tile first. An in-flight pair can still hold a reference
    to an evicted array until its conjugate product is complete.
    """

    def __init__(self, max_bytes: int):
        self._limit = max_bytes
        self._size = 0
        self._lock = Lock()
        self._tiles: OrderedDict[tuple[str, int, int], _Tile] = OrderedDict()

    def _load(self, path: str, height: int, width: int) -> np.ndarray | None:
        key = path, height, width
        with self._lock:
            if key in self._tiles:
                self._tiles.move_to_end(key)
            else:
                size = height * width * np.dtype("complex64").itemsize
                while self._tiles and self._size + size > self._limit:
                    self._size -= self._tiles.popitem(last=False)[1].size
                self._tiles[key] = _Tile(size)
                self._size += size
            tile = self._tiles[key]
        return tile.load(*key)

    def read(self, ds: gdal.Dataset) -> np.ndarray:
        """Compute a simple `cmul` or read the VRT with its original semantics."""
        height, width = ds.RasterYSize, ds.RasterXSize
        sources = _sources(ds)
        if sources and height * width * np.dtype("complex64").itemsize <= self._limit:
            ref, sec = (self._load(path, height, width) for path in sources)
            if ref is not None and sec is not None:
                return dolphin_core().conjugate_product(ref, sec)
        return ds.ReadAsArray()
