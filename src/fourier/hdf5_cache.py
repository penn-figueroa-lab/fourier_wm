"""Worker-local HDF5 handles and bounded decompressed-image chunk caches."""
import os
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import h5py
import numpy as np


class VirtualRows:
    """Read simple episode-concatenated VDS rows with a bounded source LRU.

    HDF5 otherwise keeps every mapped episode dataset open inside the VDS.
    Each compressed source then owns a chunk cache, so randomly visiting
    thousands of episodes can exhaust RAM despite a small VDS cache.
    Unsupported layouts retain the original reader rather than reinterpret it.
    """
    max_sources = 8
    source_cache_bytes = 8 * 1024 * 1024

    def __init__(self, dataset):
        self.shape, self.dtype = dataset.shape, dataset.dtype
        self.mappings = []
        for mapping in dataset.virtual_sources():
            lo, hi = mapping.vspace.get_select_bounds()
            if (mapping.vspace.get_select_npoints() != np.prod(np.subtract(hi, lo) + 1)
                    or any(lo[1:]) or tuple(hi[1:]) != tuple(n - 1 for n in self.shape[1:])):
                raise ValueError('VDS is not a contiguous row concatenation')
            # VP2 maps the whole source dataset, using H5S_ALL for src_space.
            # Other source selections are deliberately left to HDF5.
            if mapping.src_space.get_select_type() != h5py.h5s.SEL_ALL:
                raise ValueError('VDS source is not selected in full')
            path = Path(mapping.file_name)
            path = Path(dataset.file.filename) if str(path) == '.' else path
            if not path.is_absolute():path = Path(dataset.file.filename).parent / path
            self.mappings.append((int(lo[0]), int(hi[0])+1, path, mapping.dset_name))
        self.mappings.sort(key=lambda item:item[0])
        if not self.mappings or [m[0] for m in self.mappings] != [0]+[m[1] for m in self.mappings[:-1]] or self.mappings[-1][1] != self.shape[0]:
            raise ValueError('VDS contains gaps or overlaps')
        self.starts = [m[0] for m in self.mappings]
        self.handles = OrderedDict()

    def close(self):
        for file, dataset in self.handles.values():
            dataset.id.close();file.close()
        self.handles.clear()

    def __del__(self):
        try:self.close()
        except Exception:pass

    def __getitem__(self, index):
        if isinstance(index, slice):
            indices = range(*index.indices(self.shape[0]))
            return np.stack([self[i] for i in indices]) if indices else np.empty((0,*self.shape[1:]),dtype=self.dtype)
        if not isinstance(index, (int, np.integer)):
            return np.stack([self[int(i)] for i in index])
        if index < 0:index += self.shape[0]
        if not 0 <= index < self.shape[0]:raise IndexError(index)
        number = bisect_right(self.starts, index)-1
        start, stop, path, name = self.mappings[number]
        if number not in self.handles:
            if len(self.handles) >= self.max_sources:
                _, (file, dataset) = self.handles.popitem(last=False)
                dataset.id.close();file.close()
            file = h5py.File(path,'r',rdcc_nbytes=self.source_cache_bytes)
            access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
            access.set_chunk_cache(1009,self.source_cache_bytes,.75)
            try:
                dataset = h5py.Dataset(h5py.h5d.open(file.id,name.encode(),dapl=access))
                if dataset.shape != (stop-start,*self.shape[1:]) or dataset.dtype != self.dtype:
                    raise ValueError('VDS source shape or dtype differs')
            except BaseException:
                file.close();raise
            self.handles[number] = (file,dataset)
        self.handles.move_to_end(number)
        return self.handles[number][1][index-start]


class ColumnCache:
    """Execution cache only; sample indices and stored values are unchanged."""
    cache_bytes = 64 * 1024 * 1024

    def __getstate__(self):
        # Live h5py handles cannot be pickled or shared across worker processes.
        state=self.__dict__.copy()
        state.pop('_column_handles',None);state.pop('_column_owner',None)
        state.pop('_column_files',None)
        return state

    def column_source(self, raw, key):
        if key in raw._cache:return raw._cache[key]
        owner=(os.getpid(),raw.h5_file.id.id)
        if self.__dict__.get('_column_owner')!=owner:
            self._column_handles={};self._column_files={};self._column_owner=owner
        if key not in self._column_handles:
            access=h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
            # Set the dataset access property explicitly: pixels may be an
            # external link, whose target file has a different file-access cache.
            access.set_chunk_cache(1009,self.cache_bytes,.75)
            source=raw.h5_file;name=key
            link=source.get(key,getlink=True)
            if isinstance(link,h5py.ExternalLink):
                target=Path(source.filename).parent/link.filename
                self._column_files[key]=h5py.File(target,'r',rdcc_nbytes=self.cache_bytes)
                source=self._column_files[key];name=link.path
            self._column_handles[key]=h5py.Dataset(h5py.h5d.open(
                source.id,name.encode(),dapl=access))
            dataset = self._column_handles[key]
            if dataset.is_virtual:
                try:bounded = VirtualRows(dataset)
                except ValueError:pass
                else:
                    dataset.id.close()
                    self._column_handles[key] = bounded
        return self._column_handles[key]
