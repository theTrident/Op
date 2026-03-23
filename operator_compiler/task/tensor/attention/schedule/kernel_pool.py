from AGOPS.operator_compiler.kernel import *
from AGOPS.utility import L2
from AGOPS.utility import NodeType


class KernelPool(object):

    def __init__(self, tensor_gen) -> None:
        self.tensor_gen = tensor_gen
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
        }

    def gen_base_kernel(self, node_type, ten_list, cores, name='', attrs={}):
        kn = self.map_of_kernel[node_type](name)
        kn.construct(ten_list[:-1], [ten_list[-1]], attrs)
        kn.set_core_id([core_id for core_id in range(cores)])
        return kn

    def gen_kernel(self, node_type, tensor_list, cores=L2.CORE_NUM, name="", attrs={}):
        return self.gen_base_kernel(node_type, tensor_list, cores, name=name, attrs=attrs)

    def set_barrier(self, kn, sbarrier, wbarrier, intro_sbarrier=None, intro_wbarrier=None, addr_id=None, noc_gather=False):
        kn.set_sbarrier(sbarrier)
        kn.set_wbarrier(wbarrier)
        if intro_sbarrier:
            kn.set_inter_sbarrier(intro_sbarrier)
            kn.set_head_addr_id(addr_id)
            kn.tensor_out_list[0].inter_addr_id = addr_id
        if intro_wbarrier:
            kn.set_inter_wbarrier(intro_wbarrier)
            kn.set_head_addr_id(addr_id)
            kn.tensor_in_list[0].inter_addr_id = addr_id
        if noc_gather:
            kn.set_head_addr_id(addr_id)
            kn.tensor_out_list[0].inter_addr_id = addr_id

    def set_kn_attrs(self, kernel, attrs):
        kernel.attrs = attrs

    def update_kernel_attribute(self, kernel, attrs):
        kernel.attrs.update(attrs)
