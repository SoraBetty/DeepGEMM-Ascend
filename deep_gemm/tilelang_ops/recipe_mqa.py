# SPDX-License-Identifier: Apache-2.0
"""Decode request IDs and per-query visible lengths for Recipe LI."""

from .. import _C
import tilelang
from tilelang.ascend import language as T


@tilelang.jit
def query_metadata_tl(position_dtype, slot_dtype, capacity1, capacity2):
    rows = T.dynamic("rows")
    batch = T.dynamic("batch")
    cores = _C.get_num_sms() * 2
    threads = 32

    @T.prim_func
    def query_metadata(
        positions: T.Tensor((rows,), position_dtype),
        cu: T.Tensor((batch + 1,), T.int32),
        cache1: T.Tensor((batch,), T.int32),
        cache2: T.Tensor((batch,), T.int32),
        source_slots: T.Tensor((rows,), slot_dtype),
        requests: T.Tensor((rows,), T.int32),
        lengths1: T.Tensor((rows,), T.int32),
        lengths2: T.Tensor((rows,), T.int32),
        slots: T.Tensor((rows,), T.int32),
    ):
        with T.Kernel(cores) as core:
            for tile in T.serial(T.ceildiv(rows, cores * threads)):
                with T.SimtVF(threads=threads):
                    row = (tile * cores + core) * threads + T.get_thread_binding()
                    if row < rows:
                        lo = T.alloc_var(T.int32, init=0)
                        hi = T.alloc_var(T.int32, init=batch)
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if cu[mid + 1] <= row:
                                lo = mid + 1
                            else:
                                hi = mid
                        # A zero-length padded tail must never shorten the previous request.
                        requests[row] = lo
                        lengths1[row] = 0
                        lengths2[row] = 0
                        slots[row] = -1
                        if lo < batch:
                            end = T.max(T.cast(positions[row], T.int32) + 1, 0)
                            lengths1[row] = T.max(0, T.min(T.min(end, cache1[lo]), capacity1))
                            lengths2[row] = T.max(0, T.min(T.min(end // 2, cache2[lo]), capacity2))
                            slots[row] = T.cast(source_slots[row], T.int32)
    return query_metadata
