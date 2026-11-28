"""Open the numeric and Unicode arrays in a token archive read-only.

np.savez stores uncompressed .npy members. Mapping their payloads in place lets
Windows workers share the OS file cache without making a private copy per worker.
"""
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def open_arrays(path, keys=None):
    arrays = {}
    with open(path, "rb") as raw, ZipFile(raw) as archive:
        for info in archive.infolist():
            key = Path(info.filename).stem
            if not info.filename.endswith(".npy") or (keys is not None and key not in keys):
                continue
            with archive.open(info) as member:
                if info.compress_type != ZIP_STORED:
                    arrays[key] = np.lib.format.read_array(member, allow_pickle=False)
                    arrays[key].flags.writeable = False
                    continue
                version = np.lib.format.read_magic(member)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                if reader is None:
                    raise ValueError(f"Unsupported NPY version {version} in {path}: {key}")
                shape, fortran, dtype = reader(member)
                header_size = member.tell()
            if dtype.hasobject or header_size + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != info.file_size:
                raise ValueError(f"Invalid array payload in {path}: {key}")
            # The local ZIP header can contain a ZIP64 extra different from the central directory's.
            raw.seek(info.header_offset + 26)
            name_size, extra_size = struct.unpack("<HH", raw.read(4))
            offset = info.header_offset + 30 + name_size + extra_size + header_size
            if header_size == info.file_size:
                arrays[key] = np.empty(shape, dtype=dtype)
                arrays[key].flags.writeable = False
            else:
                arrays[key] = np.memmap(path, mode="r", dtype=dtype, shape=shape, offset=offset,
                                        order="F" if fortran else "C")
    return arrays
