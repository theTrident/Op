from AGOPS.utility import SHTensor, BufferType, ParallelDataMap, SHType


class TensorGenerator():

    def __init__(self) -> None:
        self.c16 = 16

    def gen_tcm_tensor(self, tensor: SHTensor, shape=None, addr_generator=None, strides=None, addr=0, dtype=None, loc=BufferType.TCM):
        tcm_tensor = tensor.clone(name='',
                                  dtype=tensor.dtype if (dtype == None) else dtype,
                                  addr_generator=addr_generator,
                                  addr=tensor.addr if (addr == None) else addr,
                                  loc=loc,
                                  shape=tensor.shape if (shape == None) else shape,
                                  strides=strides)
        return tcm_tensor

    def gen_l2_tensor(self, tensor: SHTensor, addr, shape: tuple, core_map: ParallelDataMap, strides=None, dtype=None, buffer_type=BufferType.L2):
        return tensor.clone(name='',
                            dtype=tensor.dtype if (dtype == None) else dtype,
                            shape=shape,
                            addr=addr,
                            loc=buffer_type,
                            core_map=core_map,
                            strides=strides)

    def gen_scalar_tensor(self, tensor, scalar):
        scalar = tensor.clone(name='', dtype=SHType.fp32, scalar=scalar, shape=(1,), core_map=None, strides=None)
        return scalar

    def gen_weight_tensor(self, tensor, weight_shape: tuple, dtype=None):
        weight = tensor.clone(name='',
                              shape=weight_shape,
                              addr=0,
                              loc=BufferType.Weight,
                              core_map=None,
                              strides=None,
                              dtype=tensor.dtype if (dtype == None) else dtype)
        return weight
