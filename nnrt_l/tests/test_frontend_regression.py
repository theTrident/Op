"""Frontend AST regression tests for nnrt_l.

These tests encode expected frontend behavior for current GEMM-related
patterns. They are intended to be red until the corresponding frontend
issues are fixed.
"""

import os
import re
from pathlib import Path
from types import SimpleNamespace


ROOT_DIR = Path(__file__).resolve().parents[3]
os.environ.setdefault("AGOPS_DEBUG_MODE", "1")
os.environ.setdefault("USE_NNRTL", "1")
os.environ.setdefault("DB500_ROOT", str(ROOT_DIR))
os.environ.setdefault("DB500_CONFIG_ROOT", str(ROOT_DIR / "AGOPS" / "config"))

from AGOPS import nnrt_l as l
from AGOPS.nnrt_l.ir.pass_manager import PassManager
from AGOPS.nnrt_l.ir.printer import IRPrinter
from AGOPS.nnrt_l.transform import (
    CoreDimMaterializePass,
    TensorTypeLoweringPass,
    LoadStoreLoweringPass,
    VectorOpLoweringPass,
    GemmOpLoweringPass,
    NocCommLoweringPass,
    DMAStrideComputePass,
)
from AGOPS.nnrt_l.examples.gemm import FullCollectGemmTask


def _make_arg_tensor(shape, addr):
    return SimpleNamespace(shape=list(shape), addr=addr, dtype="fp16")


def _compile_to_ir(task, *args):
    result = task.compute(*args, _backend="ir")
    return IRPrinter().print(result.module)


def _compile_to_core_dim_ir(task, *args):
    result = task.compute(*args, _backend="ir")
    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.run(result.module)
    return IRPrinter().print(result.module)


def _compile_to_tensor_type_ir(task, *args):
    result = task.compute(*args, _backend="ir")
    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.run(result.module)
    return IRPrinter().print(result.module)


def _compile_to_load_store_ir(task, *args):
    result = task.compute(*args, _backend="ir")
    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.add_pass(LoadStoreLoweringPass())
    pm.run(result.module)
    return IRPrinter().print(result.module)


def _compile_to_dma_stride_ir(task, *args):
    result = task.compute(*args, _backend="ir")
    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.add_pass(LoadStoreLoweringPass())
    pm.add_pass(VectorOpLoweringPass())
    pm.add_pass(GemmOpLoweringPass())
    pm.add_pass(NocCommLoweringPass())
    pm.add_pass(DMAStrideComputePass())
    pm.run(result.module)
    return IRPrinter().print(result.module)


class _MemberBuiltinTask:
    @l.function
    def compute(self, x, y):
        with l.parallel([x, y], axis=[0, 0]) as t:
            reshaped = t[0].reshape((1, 4, 8))
            l.load(273, reshaped)


class _TupleSliceTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            sliced = t[:, 0:1]
            l.load(1024, sliced)


class _BoolOpStaticRangeTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            for k in l.static_range(1):
                if k == 0 and k == 0:
                    l.load(111, t)
                else:
                    l.load(222, t)


class _SynchronizeHeadIdTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            loaded = l.load(333, t)
            l.synchronize(loaded, sb=1, wb=2, head_id=6, inter_sb=3)


class _SynchronizeInterBarrierOnLoadTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            loaded = l.load(555, t)
            l.synchronize(loaded, sb=1, wb=2, inter_sb=3, inter_wb=4)


class _CopyDynamicAddrTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            loaded = l.load(444, t)
            l.copy(0 + l.get_tile_id() * 128, loaded)


class _MakeTensorViewCoreAxisTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            with l.core_parallel([t[0]], axis=[1]) as c:
                l.make_tensor_view(
                    addr=0x1000,
                    shape=[8, 16, 16],
                    core_axis=1,
                )


class _MakeTensorViewSplitAxisTask:
    @l.function
    def compute(self, x):
        with l.parallel([x], axis=[0]) as t:
            with l.core_parallel([t[0]], axis=[1]) as c:
                l.make_tensor_view(
                    addr=0x2000,
                    shape=[260, 16, 16],
                    core_axis=0,
                    split_from_axis=1,
                )


def test_member_builtin_reshape_on_parallel_value():
    ir_text = _compile_to_ir(
        _MemberBuiltinTask(),
        _make_arg_tensor((52, 4, 8), 0x200000),
        _make_arg_tensor((52, 4, 8), 0x300000),
    )
    assert "nnrt.reshape" in ir_text
    assert "nnrt.load" in ir_text


def test_tuple_slice_subscript_on_ir_value():
    ir_text = _compile_to_ir(
        _TupleSliceTask(),
        _make_arg_tensor((52, 2, 4), 0x240000),
    )
    assert "nnrt.subview" in ir_text
    assert "nnrt.load" in ir_text


def test_boolop_static_condition_selects_true_branch():
    ir_text = _compile_to_ir(
        _BoolOpStaticRangeTask(),
        _make_arg_tensor((52, 2, 4), 0x280000),
    )
    assert "l2_addr = 111" in ir_text
    assert "l2_addr = 222" not in ir_text


def test_synchronize_accepts_head_id_kwarg():
    ir_text = _compile_to_ir(
        _SynchronizeHeadIdTask(),
        _make_arg_tensor((52, 2, 4), 0x2C0000),
    )
    assert "nnrt.synchronize" in ir_text


def test_copy_dynamic_addr_uses_reverse_op_fallback():
    ir_text = _compile_to_ir(
        _CopyDynamicAddrTask(),
        _make_arg_tensor((52, 2, 4), 0x300000),
    )
    assert "nnrt.copy" in ir_text
    assert "NotImplemented" not in ir_text


def test_make_tensor_view_core_axis_is_materialized_at_requested_axis():
    ir_text = _compile_to_core_dim_ir(
        _MakeTensorViewCoreAxisTask(),
        _make_arg_tensor((52, 64, 16, 16), 0x310000),
    )
    assert "nnrt.make_tensor_view() addr = 4096, shape = [8, 16, 16], core_axis = 1" in ir_text
    assert "tensor<8x4x16x16>" in ir_text
    assert "stride = [256x0x16x1]" in ir_text


def test_make_tensor_view_split_from_axis_is_lowered_to_core_map_metadata():
    ir_text = _compile_to_tensor_type_ir(
        _MakeTensorViewSplitAxisTask(),
        _make_arg_tensor((52, 64, 16, 16), 0x320000),
    )
    assert "core_map={axis=0, num=4, ids=[0,1,2,3], split_logical=1, split_explicit=2}" in ir_text


def test_load_store_lowering_keeps_inter_barrier_on_klrdma():
    ir_text = _compile_to_load_store_ir(
        _SynchronizeInterBarrierOnLoadTask(),
        _make_arg_tensor((52, 2, 4), 0x330000),
    )
    assert "kl.rdma" in ir_text
    assert "inter_sb = [3]" in ir_text
    assert "inter_wb = [4]" in ir_text


def test_wdma_src_stride_remap_on_normal_store_keeps_rdma_unchanged():
    ir_text = _compile_to_dma_stride_ir(
        FullCollectGemmTask(),
        _make_arg_tensor((52, 1, 128, 16), 0x5000000),
        _make_arg_tensor((52, 1, 1, 10, 1, 16, 16), 0x1000000),
        _make_arg_tensor((52, 10, 128, 16), 0x6000000),
    )

    # Store-side WDMA (L2 -> TCM) should preserve kh as len2/str2 on L2 gather.
    assert re.search(
        r"kl\.wdma\(.*kl\.tensor<10x4x16x16> @ l2:0x18000, core_map=\{axis=1, .*"
        r"-> kl\.tensor<1x10x1x4x16x16> @ tcm:0x0.*"
        r"src_strides = \[\[4, 4, 10, 1\], \[1, 2048, 4, 0\]\]",
        ir_text,
    )

    # RDMA dst_strides should remain unchanged by this fix.
    assert re.search(
        r"kl\.rdma\(.*dst_strides = \[\[4, 4, 1, 1\], \[1, 2048, 0, 0\]\]",
        ir_text,
    )
