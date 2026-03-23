"""Unit tests for GEMM shape restoration in AGOPS backend."""

import pytest

from AGOPS.nnrt_l.codegen import AgopsBackend
from AGOPS.nnrt_l.ir.kl.types import CoreMapping, KlTensorType, MemoryLocation


def _make_kl_type(shape, core_axis=0, core_num=4, split_logical=1, split_explicit=2):
    return KlTensorType(
        shape=shape,
        dtype=0,
        loc=MemoryLocation.L2,
        addr=0,
        core_map=CoreMapping(
            axis=core_axis,
            core_num=core_num,
            split_logical_axis=split_logical,
            split_explicit_axis=split_explicit,
        ),
    )


def test_restore_gemm_shape_merges_core_to_split_source_axis():
    backend = AgopsBackend()
    kl_type = _make_kl_type(shape=(4, 260, 16, 16), core_axis=0, split_logical=1, split_explicit=2)
    tensor = backend._kl_tensor_to_shtensor(kl_type)

    restored = backend._restore_gemm_tensor_shape(tensor, kl_type, tensor_role="A")

    assert restored.shape == (260, 64, 16)


def test_restore_gemm_shape_raises_when_split_metadata_missing():
    backend = AgopsBackend()
    kl_type = _make_kl_type(
        shape=(4, 260, 16, 16),
        core_axis=0,
        split_logical=None,
        split_explicit=None,
    )
    tensor = backend._kl_tensor_to_shtensor(kl_type)

    with pytest.raises(ValueError, match="requires split metadata"):
        backend._restore_gemm_tensor_shape(tensor, kl_type, tensor_role="A")


def test_restore_gemm_shape_merges_core_when_core_axis_is_not_zero():
    backend = AgopsBackend()
    # Explicit core axis at 1: logical (1, 64, 16) -> explicit (1, 4, 16, 16)
    kl_type = _make_kl_type(
        shape=(1, 4, 16, 16),
        core_axis=1,
        core_num=4,
        split_logical=1,
        split_explicit=2,
    )
    tensor = backend._kl_tensor_to_shtensor(kl_type)

    restored = backend._restore_gemm_tensor_shape(tensor, kl_type, tensor_role="A")

    assert restored.shape == (1, 64, 16)


def test_restore_gemm_shape_raises_when_split_metadata_inconsistent():
    backend = AgopsBackend()
    kl_type = _make_kl_type(
        shape=(4, 260, 16, 16),
        core_axis=0,
        split_logical=1,
        split_explicit=1,
    )
    tensor = backend._kl_tensor_to_shtensor(kl_type)

    with pytest.raises(ValueError, match="split metadata mismatch"):
        backend._restore_gemm_tensor_shape(tensor, kl_type, tensor_role="A")
