from typing import List

from AGOPS.operator_compiler.kernel.vector.helper.l1_block import L1Block
from AGOPS.utility import Expr


class Tilling(object):
    def __init__(self, input_block: List[L1Block], output_block: L1Block) -> None:
        self.inputs = input_block
        self.result = output_block

    def alloc_block(self): ...

    def tilling(self): ...


class VVVTilling(Tilling):
    def __init__(self, inputs: List[L1Block], result: L1Block, attrs: dict) -> None:
        super().__init__(inputs, result)
        self.attrs = attrs

        self.l = inputs[0]
        self.r = inputs[1]
        self.o = result

    def _ck_broad_cast(): ...

    def _ck_dynamic(self, shape):
        for i in shape:
            if isinstance(i, Expr):
                return True
        return False

    def tilling(self):
        if "softmax_pipe" in self.attrs:
            ...
        elif "broadcast" in self.attrs:
            self.broadcast_mode()
        else:
            ...

    def broadcast_mode(self):

        def m_packed():
            nbank = self.o.bank_num
            m = self.l.shape[-2]
            n = self.l.shape[-1]
            _width = self.l.l2_ele_width
            _r_width = self.r.l2_ele_width
            _o_width = self.o.l2_ele_width
            max_m = nbank * 256 // n
            align_max_m = max(max_m // 16, 1) * 16
            if self._ck_dynamic(self.l.shape):
                c_m = 16
                self.l.layout = (c_m, 1)
                self.l.length = (m + 15) // 16 * 16 * (n // 16)
                self.l.strides = [
                    [16 * _width // 32, c_m, n // 16, (m + (c_m - 1)) // c_m],
                    [1, n * _width // 32, 16 * _width // 32, c_m * n * _width // 32],
                ]

                self.r.layout = (1, 1)
                self.r.length = n // 16 * ((m + (c_m - 1)) // c_m)
                self.r.strides = [
                    [16 * _r_width // 32, (n // 16), (m + (c_m - 1)) // c_m, 1],
                    [1, 0, 16 * _r_width // 32, 0],
                ]
                # self.r.strides=None
                self.o.layout = self.l.layout
                self.o.length = self.l.length
                # output strides: independently computed with _o_width, stride unit always 32B
                self.o.strides = [
                    [16 * _o_width // 32, c_m, n // 16, (m + (c_m - 1)) // c_m],
                    [
                        1,
                        n * _o_width // 32,
                        16 * _o_width // 32,
                        c_m * n * _o_width // 32,
                    ],
                ]
            else:
                if max_m < 16 and m * n > nbank * 256:  # need tile n. tile n to 16
                    c_m = min(16, m)  # m maybe less than 16
                    self.l.layout = (c_m, 1)
                    self.l.length = (m + 15) // 16 * 16 * (n // 16)
                    self.l.strides = [
                        [16 * _width // 32, c_m, n // 16, (m + (c_m - 1)) // c_m],
                        [
                            1,
                            n * _width // 32,
                            16 * _width // 32,
                            c_m * n * _width // 32,
                        ],
                    ]

                    if m < 16:
                        self.r.layout = (1, 1)
                        self.r.length = 1
                        self.r.strides = None
                    else:
                        self.r.layout = (1, 1)
                        # self.r.length = (m + 15) // 16 * 16 * (n // 16)
                        self.r.length = n // 16 * ((m + (c_m - 1)) // 16)
                        self.r.strides = [
                            [16 * _r_width // 32, (n // 16), (m + (c_m - 1)) // 16, 1],
                            [1, 0, 16 * _r_width // 32, 0],
                        ]

                    self.o.layout = self.l.layout
                    self.o.length = self.l.length
                    # output strides: independently computed with _o_width, stride unit always 32B
                    self.o.strides = [
                        [16 * _o_width // 32, c_m, n // 16, (m + (c_m - 1)) // c_m],
                        [
                            1,
                            n * _o_width // 32,
                            16 * _o_width // 32,
                            c_m * n * _o_width // 32,
                        ],
                    ]
                else:
                    self.l.layout = (min(m, align_max_m), n // 16)
                    self.l.length = m
                    self.r.layout = (1, (min(align_max_m, m) + 15) // 16)
                    self.r.length = m // 16
                    self.o.layout = self.l.layout
                    self.o.length = self.l.length

        if self.attrs["broadcast"] == "n":
            ...
        elif self.attrs["broadcast"] == "m_packed":
            m_packed()
        else:
            raise NotImplementedError
