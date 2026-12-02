"""Read a cache segment item (.pt zip written by torch.save) without torch.

Only the requested tensors of ``labels.state`` are materialized, and ``load_meta`` reads the
non-tensor metadata (provenance, layout, ...) without touching any tensor storage, so video
latents are never read.
"""

import io
import pickle
import zipfile

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
    "HalfStorage": np.float16,
    "BFloat16Storage": None,
}


class _Storage:
    __slots__ = ("key", "dtype")

    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class _Lazy:
    """Placeholder for a tensor; materialized only when requested."""

    __slots__ = ("storage", "offset", "size", "stride")

    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = (
            storage,
            offset,
            tuple(size),
            tuple(stride),
        )


def _rebuild(storage, offset, size, stride, *args):
    return _Lazy(storage, offset, size, stride)


class _StorageType:
    def __init__(self, name):
        self.name = name


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if module == "torch" and name in (
            "float32",
            "float64",
            "int64",
            "bool",
            "bfloat16",
            "float16",
            "int32",
            "uint8",
        ):
            return name
        if module == "collections" and name == "OrderedDict":
            import collections

            return collections.OrderedDict
        if module.startswith("torch"):
            return lambda *a, **k: None
        return super().find_class(module, name)

    def persistent_load(self, pid):
        kind, stype, key, location, numel = pid[:5]
        name = stype.name if isinstance(stype, _StorageType) else str(stype)
        return _Storage(key, _DTYPES.get(name))


def _materialize(z, prefix, lazy):
    st = lazy.storage
    if st.dtype is None:
        raise ValueError("unsupported dtype")
    buf = z.read(f"{prefix}/data/{st.key}")
    flat = np.frombuffer(buf, dtype=st.dtype)
    item = flat.itemsize
    return np.lib.stride_tricks.as_strided(
        flat[lazy.offset :], shape=lazy.size, strides=tuple(s * item for s in lazy.stride)
    ).copy()


STATE_KEYS = (
    "values",
    "mask",
    "seconds",
    "row_valid",
    "hold_age_s",
    "hold_age_ns",
    "source_seconds",
)


def load_state(path):
    """labels.state arrays: values, mask, seconds, row_valid, hold age or source seconds."""
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        prefix = pkl.rsplit("/", 1)[0]
        obj = _Unpickler(io.BytesIO(z.read(pkl))).load()
        S = obj["labels"]["state"]
        out = {
            k: _materialize(z, prefix, S[k])
            for k in STATE_KEYS
            if k in S and isinstance(S[k], _Lazy)
        }
        out["row_clock"] = S.get("row_clock")
        return out


def load_meta(path):
    """Non-tensor metadata of an item (provenance, layout, metadata); no tensor storage is read."""
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        obj = _Unpickler(io.BytesIO(z.read(pkl))).load()
    return {k: obj.get(k) for k in ("provenance", "layout", "metadata", "segment_id", "episode_id")}
