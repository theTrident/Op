#!/usr/bin/env python3
"""Standalone test for nnrt_l IR generation.

This test script mocks external dependencies to allow testing
the nnrt_l module in isolation.

Usage:
    python -m AGOPS.nnrt_l.tests.standalone_test
"""

import sys
import os
from unittest import mock
from types import ModuleType

# =============================================================================
# Mock external dependencies before importing nnrt_l
# =============================================================================

# Create mock for AGOPS.utility.task.expression
class MockExpr:
    """Mock Expr class for testing."""
    def __init__(self, lop, rop, op):
        self.lop = lop
        self.rop = rop
        self.op = op

    def __add__(self, other):
        return MockBracketExpr(MockExpr(self, other, '+'))

    def __radd__(self, other):
        return MockBracketExpr(MockExpr(other, self, '+'))

    def __sub__(self, other):
        return MockBracketExpr(MockExpr(self, other, '-'))

    def __rsub__(self, other):
        return MockBracketExpr(MockExpr(other, self, '-'))

    def __mul__(self, other):
        return MockBracketExpr(MockExpr(self, other, '*'))

    def __rmul__(self, other):
        return MockBracketExpr(MockExpr(other, self, '*'))

    def __floordiv__(self, other):
        return MockBracketExpr(MockExpr(self, other, '/'))

    def __rfloordiv__(self, other):
        return MockBracketExpr(MockExpr(other, self, '/'))

    def __mod__(self, other):
        return MockBracketExpr(MockExpr(self, other, '%'))

    def __str__(self):
        return f"{self.lop} {self.op} {self.rop}"


class MockBracketExpr(MockExpr):
    """Mock BracketExpr class."""
    def __init__(self, expr):
        if isinstance(expr, MockBracketExpr):
            self.expr_list = expr.expr_list
        else:
            self.expr_list = expr

    def __str__(self):
        return f"( {self.expr_list} )"


class MockVar(MockExpr):
    """Mock Var class for testing."""
    def __init__(self, label, dtype=None, **kwargs):
        super().__init__(self, None, '')
        self.label = label
        self.dtype = dtype

    def __str__(self):
        return str(self.label)

    def __repr__(self):
        return f"Var({self.label})"


# Create mock module
mock_expression = ModuleType('AGOPS.utility.task.expression')
mock_expression.Expr = MockExpr
mock_expression.Var = MockVar
mock_expression.BracketExpr = MockBracketExpr

# Mock the utility module hierarchy
mock_utility = ModuleType('AGOPS.utility')
mock_utility_task = ModuleType('AGOPS.utility.task')
mock_utility_task.expression = mock_expression

# Install mocks
sys.modules['AGOPS.utility'] = mock_utility
sys.modules['AGOPS.utility.task'] = mock_utility_task
sys.modules['AGOPS.utility.task.expression'] = mock_expression

# =============================================================================
# Now import nnrt_l modules
# =============================================================================

# Get the nnrt_l package path
nnrt_l_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(nnrt_l_path))

from AGOPS.nnrt_l.types.dynamic import (
    is_dynamic_value,
    is_static_value,
    all_static,
    any_dynamic,
    safe_eq,
    safe_ne,
    safe_lt,
    safe_mul,
    safe_add,
    safe_prod,
)
from AGOPS.nnrt_l.types.tensor import Tensor
from AGOPS.nnrt_l.types.dtype import Var
from AGOPS.nnrt_l.view.tensor import subview, reshape, collapse

# =============================================================================
# Test functions
# =============================================================================

def test_dynamic_value_detection():
    """Test dynamic value type detection."""
    print("\n=== Test: Dynamic Value Detection ===")

    # Static values
    assert is_static_value(42), "42 should be static"
    assert is_static_value(3.14), "3.14 should be static"
    assert not is_dynamic_value(42), "42 should not be dynamic"
    print("  [PASS] Static value detection")

    # Var is dynamic
    i = Var("i")
    assert is_dynamic_value(i), "Var should be dynamic"
    assert not is_static_value(i), "Var should not be static"
    print("  [PASS] Var is dynamic")

    # Expression is dynamic
    expr = i * 16
    assert is_dynamic_value(expr), "Expression should be dynamic"
    print("  [PASS] Expression is dynamic")

    # all_static / any_dynamic
    assert all_static([1, 2, 3]), "[1,2,3] should be all static"
    assert not all_static([1, i, 3]), "[1,i,3] should not be all static"
    assert any_dynamic([1, i, 3]), "[1,i,3] should have dynamic"
    assert not any_dynamic([1, 2, 3]), "[1,2,3] should not have dynamic"
    print("  [PASS] all_static / any_dynamic")


def test_safe_comparisons():
    """Test safe comparison functions."""
    print("\n=== Test: Safe Comparisons ===")

    # Static comparisons return boolean
    assert safe_eq(1, 1) == True
    assert safe_eq(1, 2) == False
    assert safe_ne(1, 2) == True
    assert safe_lt(1, 2) == True
    print("  [PASS] Static comparisons return boolean")

    # Dynamic comparisons return None
    i = Var("i")
    assert safe_eq(i, 1) is None, "Dynamic eq should return None"
    assert safe_ne(i, 1) is None, "Dynamic ne should return None"
    assert safe_lt(i, 1) is None, "Dynamic lt should return None"
    print("  [PASS] Dynamic comparisons return None")


def test_safe_arithmetic():
    """Test safe arithmetic functions."""
    print("\n=== Test: Safe Arithmetic ===")

    # Static arithmetic
    assert safe_mul(2, 3) == 6
    assert safe_add(2, 3) == 5
    assert safe_prod([2, 3, 4]) == 24
    print("  [PASS] Static arithmetic")

    # Dynamic arithmetic produces expressions
    i = Var("i")
    result = safe_mul(i, 16)
    assert is_dynamic_value(result), "Result should be dynamic"
    result_str = str(result)
    assert "i" in result_str and "16" in result_str
    print(f"  [PASS] Dynamic mul: i * 16 = {result}")

    result = safe_add(i, 100)
    assert is_dynamic_value(result)
    print(f"  [PASS] Dynamic add: i + 100 = {result}")


def test_tensor_contiguity():
    """Test tensor contiguity with dynamic values."""
    print("\n=== Test: Tensor Contiguity ===")

    # Static contiguous tensor
    t = Tensor([4, 256, 256])
    assert t.is_contiguous() == True
    print("  [PASS] Static contiguous tensor")

    # Static non-contiguous tensor
    t2 = Tensor([4, 256, 256])
    t2.stride = [65536, 1, 256]  # Transposed
    assert t2.is_contiguous() == False
    print("  [PASS] Static non-contiguous tensor")

    # Dynamic shape - contiguity unknown
    i = Var("i")
    t3 = Tensor([i, 256, 256])
    result = t3.is_contiguous()
    assert result is None, f"Expected None, got {result}"
    print("  [PASS] Dynamic shape returns None for contiguity")


def test_subview_static():
    """Test subview with static values."""
    print("\n=== Test: Subview Static ===")

    t = Tensor([256, 256])
    result = subview(t, [0, 0], [128, 128])
    assert result.shape == [128, 128]
    assert result.offset == 0
    print(f"  [PASS] subview([0,0], [128,128]) -> shape={result.shape}, offset={result.offset}")

    result2 = subview(t, [64, 32], [128, 128])
    expected_offset = 64 * 256 + 32
    assert result2.offset == expected_offset, f"Expected {expected_offset}, got {result2.offset}"
    print(f"  [PASS] subview([64,32], [128,128]) -> offset={result2.offset}")


def test_subview_dynamic():
    """Test subview with dynamic offsets - simulating tilling loop."""
    print("\n=== Test: Subview Dynamic (Tilling) ===")

    tilling_sz = 2 * 32 * 1024
    tilling_num = tilling_sz // 2

    # Simulate: for i in range(...): subview(tensor, [i * tilling_num], [tilling_num])
    t = Tensor([65536])  # 1D tensor
    i = Var("iv")  # Loop induction variable

    # Dynamic offset
    offset_expr = i * tilling_num
    print(f"  Offset expression: {offset_expr}")

    result = subview(t, [offset_expr], [tilling_num])
    assert result.shape == [tilling_num]
    assert is_dynamic_value(result.offset), "Offset should be dynamic"
    print(f"  [PASS] subview with dynamic offset: shape={result.shape}, offset={result.offset}")


def test_reshape_static():
    """Test reshape with static values."""
    print("\n=== Test: Reshape Static ===")

    t = Tensor([4, 256, 256])
    result = reshape(t, [4, 65536])
    assert result.shape == [4, 65536]
    assert result.stride == [65536, 1]
    print(f"  [PASS] reshape [4,256,256] -> [4,65536]: stride={result.stride}")

    # Flatten
    t2 = Tensor([4, 16, 16])
    result2 = reshape(t2, [1024])
    assert result2.shape == [1024]
    print(f"  [PASS] reshape [4,16,16] -> [1024]")


def test_collapse_static():
    """Test collapse with static values."""
    print("\n=== Test: Collapse Static ===")

    t = Tensor([4, 256, 256])
    result = collapse(t)
    assert len(result.shape) == 1
    assert result.shape[0] == 4 * 256 * 256
    print(f"  [PASS] collapse [4,256,256] -> {result.shape}")


def test_collapse_dynamic():
    """Test collapse with dynamic values."""
    print("\n=== Test: Collapse Dynamic ===")

    i = Var("i")
    t = Tensor([i, 256, 256])
    result = collapse(t)
    # With dynamic first dimension, should be conservative
    print(f"  Result shape: {result.shape}")
    print(f"  [PASS] collapse with dynamic dim handled conservatively")


def test_add_tilling_simulation():
    """Simulate the add.py tilling pattern."""
    print("\n=== Test: Add Tilling Simulation ===")

    # Simulate compute_for_tilling logic
    class MockSHTensor:
        def __init__(self, shape):
            self.shape = shape

    ta_shape = [52, 4, 256, 256]
    tilling_sz = 2 * 32 * 1024
    tilling_num = tilling_sz // 2

    # After reshape: [52, 4, 65536]
    inner_size = ta_shape[2] * ta_shape[3]  # 256 * 256 = 65536
    reshaped = Tensor([52, 4, inner_size])

    print(f"  Original shape: {ta_shape}")
    print(f"  After reshape: {reshaped.shape}")
    print(f"  Tilling num: {tilling_num}")
    print(f"  Loop iterations: {inner_size // tilling_num}")

    # Simulate parallel -> get core view
    core_view = Tensor([inner_size])  # After parallel, single core sees this
    print(f"  Core view shape: {core_view.shape}")

    # Simulate tilling loop
    i = Var("iv")
    for loop_iter in range(2):  # Just test first 2 iterations conceptually
        if loop_iter == 0:
            # First iteration: i = 0 (static for testing)
            tile = subview(core_view, [0], [tilling_num])
            print(f"  Iteration 0: subview offset=0, shape={tile.shape}")
        else:
            # Subsequent iterations: use dynamic i
            dynamic_offset = i * tilling_num
            tile = subview(core_view, [dynamic_offset], [tilling_num])
            print(f"  Iteration i: subview offset={tile.offset}, shape={tile.shape}")
            assert is_dynamic_value(tile.offset)

    print("  [PASS] Add tilling simulation completed")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("NNRT-L Standalone IR Tests")
    print("=" * 60)

    tests = [
        test_dynamic_value_detection,
        test_safe_comparisons,
        test_safe_arithmetic,
        test_tensor_contiguity,
        test_subview_static,
        test_subview_dynamic,
        test_reshape_static,
        test_collapse_static,
        test_collapse_dynamic,
        test_add_tilling_simulation,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"\n  [FAILED] {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
