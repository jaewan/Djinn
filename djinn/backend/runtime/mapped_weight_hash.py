"""Optional bounded reads while hashing CPU file-mapped weights.

MADV_PAGEOUT preserves contents, including private dirty pages (which may need
swap). It is a best-effort kernel request, not a physical-memory reservation.
The ordinary RSS/availability/swap guard must still qualify the whole load.
MADV_DONTNEED is deliberately never used: it can discard private modifications.
See https://man7.org/linux/man-pages/man2/madvise.2.html .
"""
import ctypes
import mmap
import os
import sys

from .host_source_provenance import read_process_mappings

ENV = "DJINN_HASH_MAPPED_PAGEOUT"
CHUNK_BYTES = 64 * 1024**2


def _pageout(start, length):
    if sys.platform != "linux":
        raise RuntimeError("HOST_HASH_PAGEOUT_UNAVAILABLE: Linux MADV_PAGEOUT required")
    libc = ctypes.CDLL(None, use_errno=True)
    advise = libc.madvise
    advise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    advise.restype = ctypes.c_int
    # Python builds against older headers may omit this Linux UAPI constant.
    # An older kernel refuses the request with EINVAL; never substitute another
    # advice. Linux asm-generic/mman-common.h defines MADV_PAGEOUT as 21.
    if advise(start, length, getattr(mmap, "MADV_PAGEOUT", 21)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, "HOST_HASH_PAGEOUT_FAILED: " + os.strerror(error))


class MappedWeightHasher:
    """Hash the same bytes, then advise only whole pages of live mapped views."""

    def __init__(self):
        self.enabled = os.environ.get(ENV, "0") == "1"
        self.mappings = read_process_mappings() if self.enabled else ()
        self.advised_bytes = 0
        self.advised_calls = 0
        self.mapped_bytes = 0

    def update(self, hasher, raw):
        size = raw.numel()
        start = raw.data_ptr()
        mapping = None
        if self.enabled and raw.device.type == "cpu" and raw.is_contiguous() and not raw.is_pinned():
            mapping = next((m for m in self.mappings
                            if m["start"] <= start < start + size <= m["end"]
                            and m["inode"] and m["path"].startswith("/")
                            and not m["path"].startswith(("/dev/", "/memfd:"))
                            and m["permissions"].endswith("p")), None)
        if mapping is None:
            hasher.update(raw.numpy().data)
            return
        self.mapped_bytes += size
        page = mmap.PAGESIZE
        for offset in range(0, size, CHUNK_BYTES):
            end = min(size, offset + CHUNK_BYTES)
            # raw is retained by the caller through the advice. Hashing a
            # buffer view preserves the existing digest without a bytes copy.
            hasher.update(raw[offset:end].numpy().data)
            lo = ((start + offset + page - 1) // page) * page
            hi = ((start + end) // page) * page
            if hi > lo:
                _pageout(lo, hi - lo)
                self.advised_bytes += hi - lo
                self.advised_calls += 1
