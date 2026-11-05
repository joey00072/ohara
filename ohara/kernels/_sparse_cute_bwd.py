# dQ epilogue adapted from flash-attn's FlashAttentionBackwardSm100 (BSD-3-Clause).
# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
# Copyright (c) 2022, the respective flash-attn contributors. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
# AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""FA4's warp-specialized backward, with independent dQ partials instead of atomics."""

from functools import partial
from typing import Callable

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr, pipeline
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from flash_attn.cute import copy_utils
from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100
from flash_attn.cute.pipeline import PipelineAsync
from flash_attn.cute.mask import AttentionMask
from flash_attn.cute.utils import AuxData


@dsl_user_op
def _store_bulk(src: cute.Pointer, dst: cute.Pointer, size: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [dst.llvm_ptr, src.toint(loc=loc, ip=ip).ir_value(), Int32(size).ir_value()],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;", "l,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class _UnionBackward(FlashAttentionBackwardSm100):
    def __init__(self, q_rows, mask, two_cta=True):
        super().__init__(128, 128, is_causal=False, is_local=False, qhead_per_kvhead=1,
                         tile_m=128, tile_n=128, cluster_size=2 if two_cta else 1,
                         use_2cta_instrs=two_cta, deterministic=False, spt=False,
                         mask_mod=mask, has_aux_tensors=True)
        self.partial_stride = tround(q_rows, 128) * 128

    def _generate_attention_mask_cls(self, window_size_left, window_size_right):
        return partial(_UnionMask, self.tile_m, self.tile_n * self.cta_group_size,
                       swap_AB=True, window_size_left=None, window_size_right=None,
                       qhead_per_kvhead_packgqa=1)

    @cute.jit
    def dQacc_reduce(
        self, mdQaccum: cute.Tensor, sdQaccum: cute.Tensor, thr_mma_dQ: cute.ThrMma,
        tdQtdQ: cute.Tensor, pipeline_dQ: PipelineAsync,
        dQaccum_empty_mbar_ptr: cute.Pointer | None, block_info,
        SeqlenInfoCls: Callable, TileSchedulerCls: Callable, mdQ_semaphore,
        blocksparse_tensors=None,
    ):
        threads = cute.arch.WARP_SIZE * len(self.reduce_warp_ids)
        tidx = cute.arch.thread_idx()[0] % threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx() % len(self.reduce_warp_ids))
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.dQ_reduce_ncol_t2r)), Float32)
        load = tcgen05.make_tmem_copy(atom, tdQtdQ).get_slice(tidx)
        source = load.partition_S(tdQtdQ)
        coords = thr_mma_dQ.partition_C(cute.make_identity_tensor(self.mma_tiler_dsk[:2]))
        shape = load.partition_D(coords).shape
        stage_offset = (self.dQaccum_reduce_stage // self.cta_group_size * rank
                        if const_expr(self.use_2cta_instrs) else 0)
        store = copy_utils.tiled_copy_1d(cutlass.BFloat16, threads, num_copy_elems=4).get_slice(tidx)
        sdQaccum = cute.make_tensor(cute.recast_ptr(sdQaccum.iterator, dtype=cutlass.BFloat16), sdQaccum.layout)
        smem = store.partition_D(sdQaccum)
        consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.sdQaccum_stage)
        scheduler = TileSchedulerCls()
        tile = scheduler.initial_work_tile_info()
        while tile.is_valid_tile:
            n_block, head, batch, _ = tile.tile_idx
            key_tile = n_block // self.cta_group_size
            seqlen = SeqlenInfoCls(batch)
            first, last = block_info.get_m_block_min_max(seqlen, key_tile)
            # One disjoint BF16 output region per (union block, key tile). CTA pairs
            # own disjoint column ranges of the same partial. No floating-point atomics.
            base = mdQaccum[None, head, batch]
            base = cute.make_tensor(cute.recast_ptr(base.iterator, dtype=cutlass.BFloat16), cute.make_layout((base.shape[0] * 2,)))
            dst = cute.domain_offset((key_tile * self.partial_stride,), base)
            flat = cute.local_tile(dst, (self.tile_m * self.tile_hdim,), (None,))
            tiled = cute.flat_divide(flat, (self.tile_m * self.tile_hdim // self.dQaccum_reduce_stage,))
            for m_block in cutlass.range(first, last, unroll=1):
                pipeline_dQ.consumer_wait(consumer)
                values = cute.make_rmem_tensor(shape, Float32)
                cute.copy(load, source, values)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    pipeline_dQ.consumer_release(consumer)
                consumer.advance()
                converted = cute.make_fragment_like(values, cutlass.BFloat16)
                converted.store(values.load().to(cutlass.BFloat16))
                view = cute.make_tensor(converted.iterator, (
                    self.dQ_reduce_ncol,
                    self.tile_hdim // self.cta_group_size // self.dQ_reduce_ncol))
                for stage in cutlass.range_constexpr(cute.size(view, mode=[1])):
                    smem_idx = producer.index
                    smem_part = smem[None, None, smem_idx]
                    rmem_part = cute.make_tensor(view[None, stage].iterator, smem_part.shape)
                    cute.copy(store, rmem_part, smem_part)
                    cute.arch.fence_view_async_shared()
                    self.reduce_sync_barrier.arrive_and_wait()
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            _store_bulk(sdQaccum[None, smem_idx].iterator,
                                        tiled[None, stage + stage_offset, m_block].iterator,
                                        self.tma_copy_bytes['dQ'] // 2)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(self.sdQaccum_stage - 1, read=True)
                    self.reduce_sync_barrier.arrive_and_wait()
                    producer.advance()
                if const_expr(dQaccum_empty_mbar_ptr is not None):
                    if warp_idx == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    self.reduce_sync_barrier.arrive_and_wait()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(dQaccum_empty_mbar_ptr)
            if warp_idx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            self.reduce_sync_barrier.arrive_and_wait()
            scheduler.advance_to_next_work()
            tile = scheduler.get_current_work()


def tround(value, multiple):
    return (value + multiple - 1) // multiple * multiple


_EMPTY_AUX = AuxData()


class _UnionMask(AttentionMask):
    @cute.jit
    def apply_mask_sm100_transposed(
        self, acc_S: cute.Tensor, tScS_t2r: cute.Tensor, t0ScS_t2r: cute.Tensor,
        m_block: Int32, n_block: Int32, mask_seqlen: cutlass.Constexpr,
        mask_causal: cutlass.Constexpr, mask_local: cutlass.Constexpr,
        mask_mod: cutlass.Constexpr = None, batch_idx: Int32 = None, head_idx: Int32 = None,
        aux_data: AuxData = _EMPTY_AUX, fastdiv_mods=(None, None),
        is_full_block: bool = False, check_m_boundary: bool = True,
    ):
        for i in cutlass.range_constexpr(cute.size(tScS_t2r.shape)):
            key = tScS_t2r[i][0] + n_block * self.tile_n
            query = tScS_t2r[i][1] + m_block * self.tile_m
            bits = aux_data.tensors[0][batch_idx, key]
            keep = (((bits >> (query // 14)) & 1) != 0) & (key < self.seqlen_k) & (query < self.seqlen_q)
            acc_S[i] = acc_S[i] if keep else -Float32.inf
