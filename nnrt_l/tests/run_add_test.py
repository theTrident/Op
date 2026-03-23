#!/usr/bin/env python3
"""Run Add example with mocked dependencies.

This script sets up the necessary mocks to run the Add example
without requiring numpy or other heavy dependencies.

Focus: Test IR generation only (no backend codegen).
"""

import sys
import os
from types import ModuleType

# =============================================================================
# Mock external dependencies before any AGOPS imports
# =============================================================================

# Mock numpy
class MockNumpyModule:
    """Minimal numpy mock."""
    class ndarray:
        pass

    @staticmethod
    def prod(x):
        result = 1
        for i in x:
            result *= i
        return result

    @staticmethod
    def array(x):
        return x

mock_numpy = MockNumpyModule()
sys.modules['numpy'] = mock_numpy

# Create mock for AGOPS.utility.task.expression
class MockExpr:
    """Mock Expr class."""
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
        return MockBracketExpr(MockExpr(self, other, '//'))

    def __rfloordiv__(self, other):
        return MockBracketExpr(MockExpr(other, self, '//'))

    def __truediv__(self, other):
        return MockBracketExpr(MockExpr(self, other, '/'))

    def __rtruediv__(self, other):
        return MockBracketExpr(MockExpr(other, self, '/'))

    def __mod__(self, other):
        return MockBracketExpr(MockExpr(self, other, '%'))

    def __rmod__(self, other):
        return MockBracketExpr(MockExpr(other, self, '%'))

    def __str__(self):
        return f"{self.lop} {self.op} {self.rop}"


class MockBracketExpr(MockExpr):
    """Mock BracketExpr class."""
    def __init__(self, expr):
        if isinstance(expr, MockBracketExpr):
            self.expr_list = expr.expr_list
        else:
            self.expr_list = expr
        self.lop = expr.lop if isinstance(expr, MockExpr) else expr
        self.rop = expr.rop if isinstance(expr, MockExpr) else None
        self.op = expr.op if isinstance(expr, MockExpr) else ''

    def __str__(self):
        return f"( {self.expr_list} )"


class MockVar(MockExpr):
    """Mock Var class."""
    def __init__(self, label=None, dtype=None, **kwargs):
        # Handle both positional and keyword arguments
        if label is None and 'name' in kwargs:
            label = kwargs.pop('name')
        super().__init__(self, None, '')
        self.label = label
        self.dtype = dtype
        # Additional attributes that might be accessed
        self.slot_id = kwargs.get('slot_id')
        self.region = kwargs.get('region')
        self.offset = kwargs.get('offset')

    def __str__(self):
        return str(self.label)

    def __repr__(self):
        return f"Var({self.label})"

    def __hash__(self):
        return hash((self.label, self.dtype))

    def __eq__(self, other):
        return MockBracketExpr(MockExpr(self, other, '=='))

    def __ne__(self, other):
        return MockBracketExpr(MockExpr(self, other, '!='))

    def __lt__(self, other):
        return MockBracketExpr(MockExpr(self, other, '<'))

    def __le__(self, other):
        return MockBracketExpr(MockExpr(self, other, '<='))

    def __gt__(self, other):
        return MockBracketExpr(MockExpr(self, other, '>'))

    def __ge__(self, other):
        return MockBracketExpr(MockExpr(self, other, '>='))


# Create mock utility modules
def create_mock_utility():
    """Create the entire AGOPS.utility mock hierarchy."""
    # expression module
    expression = ModuleType('AGOPS.utility.task.expression')
    expression.Expr = MockExpr
    expression.Var = MockVar
    expression.BracketExpr = MockBracketExpr

    # task module
    task = ModuleType('AGOPS.utility.task')
    task.expression = expression

    # Mock hardware_info
    hardware_info = ModuleType('AGOPS.utility.hardware_info')
    hardware_info.Region2ScalarOffset = {}

    # data.common module
    data_common = ModuleType('AGOPS.utility.data.common')
    data_common.prod = lambda x: eval('*'.join(map(str, x))) if x else 1
    data_common.fp8_to_fp32 = lambda x: x
    data_common.gen_round_times = lambda x: x
    data_common.find_largest_divisor = lambda x, y: 1
    data_common.ceil = lambda x, y: (x + y - 1) // y
    data_common.floor = lambda x, y: x // y
    data_common.is_in_same_group = lambda x, y: True

    # data.shape_norm module
    shape_norm = ModuleType('AGOPS.utility.data.shape_norm')
    shape_norm.gen_shape = lambda x: x
    shape_norm.is_dynamic_shape = lambda x: False
    shape_norm.broadcast_canonicalization = lambda x, y: (x, y)
    shape_norm.check_broadcast_state = lambda x, y: True
    shape_norm.is_broadcast = lambda x: False
    shape_norm.trans_merge_same_state = lambda x: x

    # data module
    data = ModuleType('AGOPS.utility.data')
    data.common = data_common
    data.shape_norm = shape_norm

    # utility module
    utility = ModuleType('AGOPS.utility')
    utility.task = task
    utility.data = data
    utility.hardware_info = hardware_info

    # common module (from utility)
    common = ModuleType('AGOPS.utility.common')

    # Install all mocks
    sys.modules['AGOPS.utility'] = utility
    sys.modules['AGOPS.utility.task'] = task
    sys.modules['AGOPS.utility.task.expression'] = expression
    sys.modules['AGOPS.utility.data'] = data
    sys.modules['AGOPS.utility.data.common'] = data_common
    sys.modules['AGOPS.utility.data.shape_norm'] = shape_norm
    sys.modules['AGOPS.utility.hardware_info'] = hardware_info
    sys.modules['AGOPS.utility.common'] = common

create_mock_utility()

# =============================================================================
# Mock codegen module to skip backend dependencies
# =============================================================================

# Create mock codegen module
mock_codegen = ModuleType('AGOPS.nnrt_l.codegen')

class MockCodeGenerator:
    def __init__(self, backend=None):
        self.backend = backend
    def generate(self, module):
        return None

class MockAgopsBackend:
    pass

class MockNumpyBackend:
    pass

mock_codegen.CodeGenerator = MockCodeGenerator
mock_codegen.AgopsBackend = MockAgopsBackend
mock_codegen.NumpyBackend = MockNumpyBackend

sys.modules['AGOPS.nnrt_l.codegen'] = mock_codegen

# =============================================================================
# Now import and run the Add example
# =============================================================================

# Ensure the project root is in path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("=" * 60)
print("Running Add Example with Tilling")
print("=" * 60)

import math
from AGOPS import nnrt_l as l

# User-defined SHTensor class
class SHTensor:
    """User's shared tensor type."""
    _counter = 0

    def __init__(self, shape, name=None, addr=0, dtype="fp16"):
        self.shape = shape
        self.addr = addr
        self.dtype = dtype
        if name is None:
            SHTensor._counter += 1
            self.name = f"t{SHTensor._counter}"
        else:
            self.name = name


class AddTask:
    """A simple element-wise addition task."""

    def __init__(self):
        pass

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute element-wise addition: TC = TA + TB."""
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                l_a = l.load(0, c[0])
                l_b = l.load(2 * 32 * 1024, c[1])
                l.synchronize(l_b, sb=1, wb=-1)
                l_c = l.add(4 * 32 * 1024, l_a, l_b)
                l.synchronize(l_c, sb=2, wb=1)
                res = l.store(l_c, 4 * 32 * 1024, c[2])
                l.synchronize(res, sb=15, wb=2)

    @l.function
    def compute_for_tilling(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute with tilling for large tensors."""
        tilling_sz = 2 * 32 * 1024  # 2 Group
        tilling_num = tilling_sz // 2
        ta = l.reshape(TA, [52, 4, math.prod(TA.shape[2:])])
        tb = l.reshape(TB, [52, 4, math.prod(TB.shape[2:])])
        tc = l.reshape(TC, [52, 4, math.prod(TC.shape[2:])])
        with l.parallel([ta, tb, tc], axis=[0, 0, 0]) as t:
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                l.synchronize(None, sb=15, wb=0)
                for i in range(ta.shape[2] // tilling_num):
                    tile_a = l.subview(c[0], [i * tilling_num], [tilling_num])
                    tile_b = l.subview(c[1], [i * tilling_num], [tilling_num])
                    tile_c = l.subview(c[2], [i * tilling_num], [tilling_num])

                    l_a = l.load(0, tile_a)
                    l_b = l.load(2 * 32 * 1024, tile_b)
                    l.synchronize(l_a, sb=-1, wb=15)
                    l.synchronize(l_b, sb=1, wb=-1)
                    l_c = l.add(4 * 32 * 1024, l_a, l_b)
                    l.synchronize(l_c, sb=2, wb=1)
                    res = l.store(l_c, 4 * 32 * 1024, tile_c)
                    l.synchronize(res, sb=15, wb=2)

                if ta.shape[2] % tilling_num != 0:
                    offset = (ta.shape[2] // tilling_num) * tilling_num
                    rem_num = ta.shape[2] % tilling_num
                    tile_a = l.subview(c[0], [offset], [rem_num])
                    tile_b = l.subview(c[1], [offset], [rem_num])
                    tile_c = l.subview(c[2], [offset], [rem_num])

                    l_a = l.load(0, tile_a)
                    l_b = l.load(2 * 32 * 1024, tile_b)
                    l.synchronize(l_a, sb=-1, wb=15)
                    l.synchronize(l_b, sb=1, wb=-1)
                    l_c = l.add(4 * 32 * 1024, l_a, l_b)
                    l.synchronize(l_c, sb=2, wb=1)
                    res = l.store(l_c, 4 * 32 * 1024, tile_c)
                    l.synchronize(res, sb=15, wb=2)

    @l.function
    def compute_with_if(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute with conditional execution based on loop variable."""
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                for i in range(2):
                    # Dynamic if based on loop variable
                    # Each branch is self-contained
                    if i == 0:
                        # First iteration: full compute path
                        l_a = l.load(0, c[0])
                        l_b = l.load(2 * 32 * 1024, c[1])
                        l.synchronize(l_b, sb=1, wb=-1)
                        l_c = l.add(4 * 32 * 1024, l_a, l_b)
                        l.synchronize(l_c, sb=2, wb=1)
                        res = l.store(l_c, 4 * 32 * 1024, c[2])
                        l.synchronize(res, sb=15, wb=2)
                    else:
                        # Other iterations: different offsets
                        l_a = l.load(8 * 32 * 1024, c[0])
                        l_b = l.load(10 * 32 * 1024, c[1])
                        l.synchronize(l_b, sb=1, wb=-1)
                        l_c = l.add(12 * 32 * 1024, l_a, l_b)
                        l.synchronize(l_c, sb=2, wb=1)
                        res = l.store(l_c, 12 * 32 * 1024, c[2])
                        l.synchronize(res, sb=15, wb=2)

    def generate_with_if(self):
        """Generate IR for if test version."""
        ta = SHTensor([52, 4, 16, 256])
        tb = SHTensor([52, 4, 16, 256])
        tc = SHTensor([52, 4, 16, 256])
        print("\nGenerating IR for compute_with_if...")
        job = self.compute_with_if(ta, tb, tc)
        return job

    def generate_for_tilling(self):
        """Generate IR for tilling version."""
        ta = SHTensor([52, 4, 256, 256])
        tb = SHTensor([52, 4, 256, 256])
        tc = SHTensor([52, 4, 256, 256])
        print("\nGenerating IR for compute_for_tilling...")
        job = self.compute_for_tilling(ta, tb, tc)
        return job

    def generate(self):
        """Generate IR for simple version."""
        ta = SHTensor([52, 4, 16, 256])
        tb = SHTensor([52, 4, 16, 256])
        tc = SHTensor([52, 4, 16, 256])
        print("\nGenerating IR for compute...")
        job = self.compute(ta, tb, tc)
        return job


def read_generated_ir(name):
    """Read the generated IR file."""
    filename = f"{name}.mlir"
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            return f.read()
    return None


if __name__ == "__main__":
    task = AddTask()
    success_count = 0
    fail_count = 0

    print("\n--- Testing Simple Compute ---")
    try:
        result = task.generate()
        ir_content = read_generated_ir("compute")
        if ir_content:
            print("\n[SUCCESS] Simple compute IR generated")
            print("\nGenerated IR:")
            print(ir_content)
            success_count += 1
        else:
            print("\n[WARNING] IR file not found")
    except Exception as e:
        print(f"\n[FAILED] Simple compute: {e}")
        import traceback
        traceback.print_exc()
        fail_count += 1

    print("\n" + "=" * 60)
    print("\n--- Testing Compute with Tilling ---")
    try:
        result = task.generate_for_tilling()
        ir_content = read_generated_ir("compute_for_tilling")
        if ir_content:
            print("\n[SUCCESS] Tilling compute IR generated")
            print("\nGenerated IR:")
            print(ir_content)
            success_count += 1
        else:
            print("\n[WARNING] IR file not found")
    except Exception as e:
        print(f"\n[FAILED] Tilling compute: {e}")
        import traceback
        traceback.print_exc()
        fail_count += 1

    print("\n" + "=" * 60)
    print("\n--- Testing Compute with If ---")
    try:
        result = task.generate_with_if()
        ir_content = read_generated_ir("compute_with_if")
        if ir_content:
            print("\n[SUCCESS] If compute IR generated")
            print("\nGenerated IR:")
            print(ir_content)
            success_count += 1
        else:
            print("\n[WARNING] IR file not found")
    except Exception as e:
        print(f"\n[FAILED] If compute: {e}")
        import traceback
        traceback.print_exc()
        fail_count += 1

    print("\n" + "=" * 60)
    print(f"Test completed! Success: {success_count}, Failed: {fail_count}")

    # Cleanup generated files
    for f in ["compute.mlir", "compute_for_tilling.mlir", "compute_with_if.mlir"]:
        if os.path.exists(f):
            os.remove(f)
