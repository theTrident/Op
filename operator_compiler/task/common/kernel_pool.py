from AGOPS.operator_compiler.kernel import *
from AGOPS.utility import NodeType, L2
from AGOPS.operator_compiler.task.common import KernelAdapter


class KernelPool(object):

    def __init__(self) -> None:
        self.map_of_kernel = {
            NodeType.Gemm: GemmKernel,
            NodeType.ReduceMax: ReduceMaxKernel,
            NodeType.MulsAdd: MulsAddKernel,
            NodeType.SoftMax: SoftmaxKernel,
            NodeType.Add: AddKernel,
            'Mul': MulKernel,
            'RDMA': KlRDMA,
            'DLT': KlDLT,
            'TDMA': KlTDMA,
            'WDMA': KlWDMA,
            'p1': SoftmaxP1Kernel,
            'SubExp': SubExpKernel,
            'ReduceSum': ReduceSumKernel,
            'UpdateGlobalMax': UpdateGlobalMaxKernel,
            'MulAdd': MulAddKernel,
            'AddMul': AddMulKernel,
            'Div': DivKernel,
            'Max': MaxKernel,
            'Muls': MulsKernel,
            'DivMuls': DivMulsKernel,
            'VVV': VVVKernel,
            'VSV': VSVKernel,
        }
        self.ka = KernelAdapter()

    def gen_base_kernel(self, node_type, ten_list, cores=L2.CORE_NUM, name='', attrs={}):
        kn = self.map_of_kernel[node_type](name)
        kn.construct(ten_list[:-1], [ten_list[-1]], attrs)
        kn.set_core_id([core_id for core_id in range(cores)])
        return kn

    def gen_kernel(self, node_type, tensor_list, cores=L2.CORE_NUM, name="", attrs={}):
        return self.gen_base_kernel(node_type, tensor_list, cores, name=name, attrs=attrs)
