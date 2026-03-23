from typing import List
from AGOPS.operator_compiler.base.sh_kernel import SHKernel


class ExecPipe(object):

    def __init__(self):
        self.exec_pipe: List[SHKernel] = []

    def append(self, k: SHKernel):
        self.exec_pipe.append(k)
