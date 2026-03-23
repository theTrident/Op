"""Example: Element-wise Addition Task.

This example demonstrates how to use NNRT-L to define a simple
element-wise addition operation on tensors.
"""

import math
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor, SHType, BufferType

class AddTask:
    """A simple element-wise addition task."""

    def __init__(self):
        pass

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute element-wise addition: TC = TA + TB."""
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:  # tile view: (4, 256, 256)
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c: # core view: (256, 256)
                l_a = l.load(0, c[0])
                l_b = l.load(2 * 32 * 1024, c[1])
                l.synchronize(l_b, sb=1, wb=-1)
                l_c = l.add(4 * 32 * 1024, l_a, l_b)
                l.synchronize(l_c, sb=2, wb=1)
                res = l.store(l_c, 4 * 32 * 1024, c[2])
                l.synchronize(res, sb=15, wb=2)

    @l.function
    def compute_for_tilling(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        tilling_sz = 2 * 32 * 1024 # 2 Group
        tilling_num = tilling_sz // 2
        ta = l.reshape(TA, [52, 4, math.prod(TA.shape[2:])])
        tb = l.reshape(TB, [52, 4, math.prod(TB.shape[2:])])
        tc = l.reshape(TC, [52, 4, math.prod(TC.shape[2:])])
        with l.parallel([ta, tb, tc], axis=[0, 0, 0]) as t:  # tile view: (4, 256 * 256)
            # After core_parallel (new semantic - preserve size=1 dim):
            # c[0], c[1], c[2]: (1, 65536) - core dim preserved as size=1
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                l.synchronize(None, sb=15)
                for i in range(ta.shape[2] // tilling_num):
                    # subview needs 2D offsets/sizes to match tensor rank
                    tile_a = l.subview(c[0], [0, i * tilling_num], [1, tilling_num])
                    tile_b = l.subview(c[1], [0, i * tilling_num], [1, tilling_num])
                    tile_c = l.subview(c[2], [0, i * tilling_num], [1, tilling_num])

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
                    # subview needs 2D offsets/sizes to match tensor rank
                    tile_a = l.subview(c[0], [0, offset], [1, rem_num])
                    tile_b = l.subview(c[1], [0, offset], [1, rem_num])
                    tile_c = l.subview(c[2], [0, offset], [1, rem_num])

                    l_a = l.load(0, tile_a)
                    l_b = l.load(2 * 32 * 1024, tile_b)
                    l.synchronize(l_a, sb=-1, wb=15)
                    l.synchronize(l_b, sb=1, wb=-1)
                    l_c = l.add(4 * 32 * 1024, l_a, l_b)
                    l.synchronize(l_c, sb=2, wb=1)
                    res = l.store(l_c, 4 * 32 * 1024, tile_c)
                    l.synchronize(res, sb=15, wb=2)

    def generate_for_tilling(self, backend='ir'):
        """Generate the IR for tilling version.

        Args:
            backend: Backend to use - "ir" (default, IR only), "agops", "numpy", or "all"
        """
        shape = (52, 4, 256, 256)
        ta = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='ta')
        tb = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tb')
        tc = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tc')
        return self.compute_for_tilling(ta, tb, tc, _backend=backend)


    def generate(self, backend='ir'):
        """Generate the IR for this task.

        Args:
            backend: Backend to use - "ir" (default, IR only), "agops", "numpy", or "all"
        """
        shape = (52, 4, 16, 256)
        ta = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='ta')
        tb = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tb')
        tc = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tc')
        return self.compute(ta, tb, tc, _backend=backend)


if __name__ == "__main__":
    task = AddTask()
    print("=== Add Task with tilling ===")
    result = task.generate_for_tilling()
    result.dump_ir('add_tilling.mlir')
    print("Generated Add tilling IR: add_tilling.mlir")
