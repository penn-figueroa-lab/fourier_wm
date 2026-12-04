"""Read selected images while preserving upstream samples and dense commands."""

import numpy as np
import torch
from stable_worldmodel.data.dataset import Dataset
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
from .hdf5_cache import ColumnCache


def load_dataset(name, **kwargs):
    """Keep upstream resolution, metadata, caches, and image values intact."""
    import stable_worldmodel as swm

    raw = swm.data.load_dataset(name, **kwargs)
    if isinstance(raw, HDF5Dataset):
        return SelectedFrameDataset(raw)
    from stable_worldmodel.data.formats.lance import LanceDataset

    # Specialized Lance subclasses (e.g. video blobs) own their decoding path.
    return SelectedLanceDataset(raw) if type(raw) is LanceDataset else raw


class SelectedFrameDataset(ColumnCache, Dataset):
    """Proxy with upstream clip indexing and worker-local HDF5 handles.

    Only image reads change. Actions stay dense; other columns keep upstream
    slicing. Explicit image indices are episode-relative and may repeat for
    causal history padding. They do not change the action/proprioception span.
    """

    def __init__(self, raw):
        self.raw = raw

    def __getattr__(self, name):
        # Pickle may query attributes before restoring the wrapped reader.
        raw = self.__dict__.get("raw")
        if raw is None:
            raise AttributeError(name)
        return getattr(raw, name)

    @property
    def column_names(self):
        return self.raw.column_names

    @property
    def transform(self):
        return self.raw.transform

    @transform.setter
    def transform(self, value):
        self.raw.transform = value

    def _load_slice(self, ep_idx, start, end, *, pixel_indices=None):
        raw = self.raw
        raw._open()
        offset = int(raw.offsets[ep_idx])
        begin, finish = offset + start, offset + end
        steps = {}
        for col in raw.column_names:
            source = self.column_source(raw, col)
            if col == "pixels" and (pixel_indices is not None or raw.frameskip > 1):
                indices = (
                    range(start, end, raw.frameskip) if pixel_indices is None else pixel_indices
                )
                # Individual rows outperform HDF5 strided hyperslabs on the
                # released compressed datasets. Never use source[::frameskip].
                rows = [source[offset + int(i)] for i in indices]
                data = np.stack(rows) if rows else source[begin:begin]
            else:
                data = source[begin:finish]
                if col != "action":
                    data = data[:: raw.frameskip]
            if data.dtype == np.object_ or data.dtype.kind in ("S", "U"):
                value = data[0] if len(data) else b""
                steps[col] = value.decode() if isinstance(value, bytes) else value
            else:
                steps[col] = torch.from_numpy(data)
                if data.ndim == 4 and data.shape[-1] in (1, 3):
                    steps[col] = steps[col].permute(0, 3, 1, 2)
        return self.transform(steps) if self.transform else steps

    def get_col_data(self, col):
        return self.raw.get_col_data(col)

    def get_dim(self, col):
        return self.raw.get_dim(col)

    def get_row_data(self, row_idx):
        return self.raw.get_row_data(row_idx)

    def merge_col(self, source, target, dim=-1):
        return self.raw.merge_col(source, target, dim)


class SelectedLanceDataset(SelectedFrameDataset):
    """Batch Lance requests and decode only requested image rows, once each.

    Numeric columns retain the full requested span, including current-step
    proprioception and every command. Transforms still run in sample order.
    The wrapped reader owns storage handles and its existing pickle behavior.
    """

    def _load_slice(self, ep_idx, start, end, *, pixel_indices=None):
        return self._load_slices([(ep_idx, start, end, pixel_indices)])[0]

    def _load_slices(self, requests):
        if not requests:
            return []
        raw = self.raw
        spans = []
        for ep, start, end, pixels in requests:
            offset = int(raw.offsets[ep])
            pixels = range(start, end, raw.frameskip) if pixels is None else pixels
            spans.append((offset + start, offset + end, [offset + int(i) for i in pixels]))
        image_rows = sorted({i for _, _, rows in spans for i in rows})
        numeric_rows = sorted({i for start, end, _ in spans for i in range(start, end)})
        image_pos = {row: i for i, row in enumerate(image_rows)}
        numeric_pos = {row: i for i, row in enumerate(numeric_rows)}
        fetched = {}
        for images, rows in [(True, image_rows), (False, numeric_rows)]:
            columns = [k for k in raw._keys if k not in raw._cache and (k in raw.image_columns) == images]
            if columns and rows:
                raw._ensure_open()
                batch = raw._perm.select_columns(columns).__getitems__(rows)
                fetched.update((key, raw._extract_column(batch, key)) for key in columns)
        decoded = {}
        numeric = {}
        for key in raw._keys:
            if key in raw.image_columns:
                blobs = ([raw._cache[key][i] for i in image_rows]
                         if key in raw._cache else fetched.get(key, []))
                decoded[key] = raw._decode_images(blobs)
            elif key not in raw._cache and numeric_rows:
                values = fetched[key]
                numeric[key] = values if isinstance(values, np.ndarray) else raw._pylist_to_numpy(values, key)
        results = []
        for start, end, pixels in spans:
            values = {}
            for key in raw._keys:
                if key in decoded:
                    values[key] = decoded[key][[image_pos[i] for i in pixels]]
                elif key in raw._cache:
                    values[key] = raw._process_col(key, None, start, end)
                else:
                    data = numeric[key][[numeric_pos[i] for i in range(start, end)]]
                    values[key] = raw._prepare_numeric_tensor(data, downsample=key != "action")
            results.append(raw.transform(values) if raw.transform else values)
        return results

    def __getitems__(self, indices):
        requests = [(ep, start, start + self.span, None) for ep, start in
                    (self.clip_indices[i] for i in indices)]
        results = self._load_slices(requests)
        for values in results:
            if "action" in values:
                values["action"] = values["action"].reshape(self.num_steps, -1)
        return results
