from abc import abstractclassmethod
from AGOPS.utility import L2, SHType, Var, ParallelDataMap
from AGOPS.operator_compiler.task.common import TensorGenerator, AddrGeneratorProxy, TensorInfo, ListDictWrapper


class BaseL1Allocator(object):

    def __init__(self) -> None:
        pass


class VectorL1Allocator(BaseL1Allocator):

    def __init__(self) -> None:
        super().__init__()


class TensorMaker(object):

    def __init__(self) -> None:
        self.addr_generator_proxy = AddrGeneratorProxy()
        self.tensor_generator = TensorGenerator()

    def make_l2_feature_tensor(self, sh_tensor, addr, dtype=None):
        core_map = ParallelDataMap(-2, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        shape = sh_tensor.shape[-3:]
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map, dtype=dtype)

    def get_addrgenerator(self, tensor_info: TensorInfo):
        addr_generator = self.addr_generator_proxy.gen_addr_generator(tensor_info)
        return addr_generator

    def make_tcm_feature_tensor(self, sh_tensor, generator):
        shape = sh_tensor.shape[-3:]
        if generator != None:
            addr = 0
        else:
            addr = sh_tensor.addr
        return self.tensor_generator.gen_tcm_tensor(sh_tensor, shape=shape, addr_generator=generator, addr=addr)

    def make_tcm_weight_tensor(self, sh_tensor, generator, addr=None):
        shape = sh_tensor.shape[-4:]
        if addr == None:
            addr = sh_tensor.addr
        return self.tensor_generator.gen_tcm_tensor(sh_tensor, shape=shape, addr_generator=generator, addr=addr)

    def make_tcm_mk_tensor(self, sh_tensor, generator, axis: int = 1):
        shape = sh_tensor.shape[axis:]
        if generator != None:
            addr = 0
        else:
            addr = sh_tensor.addr
        return self.tensor_generator.gen_tcm_tensor(sh_tensor, shape=shape, addr_generator=generator, addr=addr)

    
    def make_tcm_kmk_tensor(self, sh_tensor, generator, axis: int = 1):
        shape = sh_tensor.shape[axis:]
        if shape[-1] < 64:
            shape = [*shape]
            scale = 64 // shape[-1]
            shape[-2] = shape[-2] // scale
            shape[-1] = shape[-1] * scale
            shape = tuple(shape)
        if generator != None:
            addr = 0
        else:
            addr = sh_tensor.addr
        return self.tensor_generator.gen_tcm_tensor(sh_tensor, shape=shape, addr_generator=generator, addr=addr)


    def make_l2_mk_tensor(self, sh_tensor, addr, dtype=None, axis: int = 1, core_map_axis: int = 0, single_core: bool = False):
        shape = sh_tensor.shape[axis:]
        core_map = None if single_core else ParallelDataMap(core_map_axis, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map, dtype=dtype)

    def make_l2_kmk_tensor(self, sh_tensor, addr, dtype=None, axis: int = 1, core_map_axis: int = 0):
        shape = sh_tensor.shape[axis:]
        if shape[-1] < 64:
            shape = [*shape]
            scale = 64 // shape[-1]
            shape[-2] = shape[-2] // scale
            shape[-1] = shape[-1] * scale
            shape = tuple(shape)
        core_map = ParallelDataMap(core_map_axis, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map, dtype=dtype)


    def make_l2_scalar_tensor(self, sh_tensor, scalar):
        return self.tensor_generator.gen_scalar_tensor(sh_tensor, scalar)

    def make_l2_m1_tensor(self, sh_tensor, addr, dtype=None, axis: int = 1, core_map_axis: int = 0, is_tile_n: bool = True,
                          single_core: bool = False):
        shape = sh_tensor.shape[axis:]
        core_map = None
        if not single_core and not is_tile_n:
            core_map = ParallelDataMap(core_map_axis, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map, dtype=dtype)


    def make_l2_m_tensor(self, sh_tensor, addr, dtype=None, axis: int = 1, core_map_axis: int = 0, is_tile_n: bool = False):
        shape = sh_tensor.shape[axis:]
        core_map = None
        if is_tile_n:
            core_map = ParallelDataMap(core_map_axis, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map, dtype=dtype)


    def make_tcm_elewise_tensor(self, sh_tensor, generator):
        shape = sh_tensor.shape
        if generator != None:
            addr = 0
        else:
            addr = sh_tensor.addr
        return self.tensor_generator.gen_tcm_tensor(sh_tensor, shape=shape, addr_generator=generator, addr=addr)

    def make_l2_elewise_tensor(self, sh_tensor, addr, dtype=None):
        shape = sh_tensor.shape
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        if dtype == None:
            dtype = sh_tensor.dtype
        return self.tensor_generator.gen_l2_tensor(sh_tensor, addr, shape, core_map=core_map, dtype=dtype)


class BaseL2Alloctor(object):

    def __init__(self, op_info) -> None:
        self.op_info = op_info
        self.l2_map = dict()

    def group_addr(self, group_id):
        return int(L2.L2_GROUP_SIZE * group_id)

    @abstractclassmethod
    def alloc_memory(self, dag, tiling_units, use_double_buffer: bool = False):
        ...


class BMML2Alloctor(BaseL2Alloctor):

    def __init__(self, op_info) -> None:
        super().__init__(op_info)

    def alloc_memory(self, dag, tiling_units, use_double_buffer: bool = False):
        if not use_double_buffer:
            self.l2_map['i_feature_addr'] = self.group_addr(0)
            self.l2_map['o_feature_addr'] = self.group_addr(4)
        return self.l2_map


class AllGatherL2Alloctor(BaseL2Alloctor):

    def __init__(self, op_info) -> None:
        super().__init__(op_info)

    def alloc_memory(self, dag, tiling_units, use_double_buffer: bool = False):
        self.l2_map['i_feature'] = self.group_addr(0)

        self.l2_map['o_feature'] = self.group_addr(4)

        self.l2_map['noc_i_odd'] = self.l2_map['o_feature']
        self.l2_map['noc_o_odd'] = self.group_addr(6)

        self.l2_map['noc_i_even'] = self.group_addr(0)
        self.l2_map['noc_o_even'] = self.group_addr(2)

        self.l2_map['add_a_odd'] = self.l2_map['noc_i_odd']
        self.l2_map['add_b_odd'] = self.l2_map['noc_o_odd']
        self.l2_map['add_o_odd'] = self.l2_map['noc_i_even']

        self.l2_map['add_a_even'] = self.l2_map['noc_i_even']
        self.l2_map['add_b_even'] = self.l2_map['noc_o_even']
        self.l2_map['add_o_even'] = self.l2_map['noc_i_odd']

        self.l2_map['store_i_odd'] = self.l2_map['add_o_odd']
        self.l2_map['store_i_even'] = self.l2_map['add_o_even']
        return self.l2_map


class RDMsL2Alloctor(BaseL2Alloctor):

    def __init__(self, op_info) -> None:
        super().__init__(op_info)

    def alloc_memory(self, dag, tilling_units, use_double_buffer: bool = False):
        if not use_double_buffer:
            self.l2_map['input'] = self.group_addr(0)
            self.l2_map['rds'] = self.group_addr(2)
            self.l2_map['div_muls'] = self.group_addr(4)
        return self.l2_map


class VVVL2Alloctor(BaseL2Alloctor):

    def __init__(self, op_info) -> None:
        super().__init__(op_info)

    def alloc_memory(self, dag, tiling_units, use_double_buffer: bool = False):
        if not use_double_buffer:
            self.l2_map['in0'] = self.group_addr(0)
            self.l2_map['in1'] = self.group_addr(2)
            self.l2_map['out'] = self.group_addr(4)
        return self.l2_map


class VSVL2Alloctor(BaseL2Alloctor):

    def __init__(self, op_info) -> None:
        super().__init__(op_info)

    def alloc_memory(self, dag, tiling_units, use_double_buffer: bool = False):
        if not use_double_buffer:
            self.l2_map['in'] = self.group_addr(0)
            self.l2_map['out'] = self.group_addr(4)
        return self.l2_map


class BaseMemoryMapping(object):

    def __init__(self, op_info, tensor_infos, dag) -> None:
        self.op_info = op_info
        self.tensor_infos = tensor_infos
        self.dag = dag
        self.l2_alloc = {}
        self.tensor_proxy = TensorMaker()

    def generate_addr_generators(self):
        res = []
        for tensor_info in self.tensor_infos:
            addr_generator = self.tensor_proxy.get_addrgenerator(tensor_info)
            res.append(addr_generator)
        return res

    @abstractclassmethod
    def run(self, tiling_units):
        ...


class BMMMemoryMapping(BaseMemoryMapping):

    def __init__(self, op_info, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)
        self.l2_alloctor = BMML2Alloctor(op_info)

    def set_wt_addr(self, tcm_weight_tensor):
        head_no = Var('head_no', dtype=SHType)
        size = tcm_weight_tensor.size
        tcm_weight_tensor.addr = tcm_weight_tensor.addr + head_no * size
        return tcm_weight_tensor

    def gen_tensor_list(self, l2_map, addr_gens):
        '''in_feature loc, gemm, store input'''
        tcm_feature = self.tensor_proxy.make_tcm_feature_tensor(self.op_info.i_list[0], addr_gens[0])
        load_feature = self.tensor_proxy.make_l2_feature_tensor(self.op_info.i_list[0], l2_map['i_feature_addr'])
        kn0_tensor_list = ListDictWrapper({}, tcm_feature, load_feature)

        matmul_i_feature = self.tensor_proxy.make_l2_feature_tensor(self.op_info.i_list[0], l2_map['i_feature_addr'])
        matmul_weight = self.tensor_proxy.make_tcm_weight_tensor(self.op_info.i_list[1], addr_gens[1])
        matmul_weight = self.set_wt_addr(matmul_weight)
        matmul_o_feature = self.tensor_proxy.make_l2_feature_tensor(self.op_info.o_list[0], l2_map['o_feature_addr'])
        kn1_tensor_list = ListDictWrapper({}, matmul_i_feature, matmul_weight, matmul_o_feature)

        store_o_feature = self.tensor_proxy.make_l2_feature_tensor(self.op_info.o_list[0], l2_map['o_feature_addr'])
        tcm_o_feature = self.tensor_proxy.make_tcm_feature_tensor(self.op_info.o_list[0], addr_gens[-1])
        kn2_tensor_list = ListDictWrapper({}, store_o_feature, tcm_o_feature)

        res = [kn0_tensor_list, kn1_tensor_list, kn2_tensor_list]
        return res

    def run(self, tiling_units):
        addr_gens = self.generate_addr_generators()
        l2_map = self.l2_alloctor.alloc_memory(self.dag, tiling_units)
        kn_for_tensor_list = self.gen_tensor_list(l2_map, addr_gens)
        return addr_gens, kn_for_tensor_list


class RDMsMemoryMapping(BaseMemoryMapping):

    def __init__(self, op_info, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)
        self.l2_alloctor = RDMsL2Alloctor(op_info)

    def gen_tensor_list(self, l2_map, addr_gens):
        '''in rds div_muls out'''
        tcm_in = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[0], addr_gens[0])
        l2_in = self.tensor_proxy.make_l2_mk_tensor(self.op_info.i_list[0], l2_map['input'])
        kn0_tensor_list = [tcm_in, l2_in]

        l2_rds = self.tensor_proxy.make_l2_mk_tensor(self.op_info.i_list[0], l2_map['rds'])
        kn1_tensor_list = [l2_in, l2_rds]

        scalar = self.tensor_proxy.make_l2_scalar_tensor(self.op_info.i_list[0], self.op_info.scalar)
        l2_div_muls = self.tensor_proxy.make_l2_mk_tensor(self.op_info.o_list[0], l2_map['div_muls'])
        kn2_tensor_list = [l2_in, l2_rds, scalar, l2_div_muls]

        l2_out = self.tensor_proxy.make_l2_mk_tensor(self.op_info.o_list[0], l2_map['div_muls'])
        tcm_out = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.o_list[0], addr_gens[-1])
        kn3_tensor_list = [l2_out, tcm_out]

        res = [kn0_tensor_list, kn1_tensor_list, kn2_tensor_list, kn3_tensor_list]
        return res

    def run(self, tiling_units):
        addr_gens = self.generate_addr_generators()
        l2_map = self.l2_alloctor.alloc_memory(self.dag, tiling_units)
        kn_for_tensor_list = self.gen_tensor_list(l2_map, addr_gens)
        return addr_gens, kn_for_tensor_list


class VVVMemoryMapping(BaseMemoryMapping):

    def __init__(self, op_info, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)
        self.l2_alloctor = VVVL2Alloctor(op_info)

    def gen_tensor_list(self, l2_map, addr_gens):
        '''in0 in1 out'''
        res = []
        if self.op_info.layout_in0 == 'MK':
            single_core_fallback = bool(getattr(self.op_info, 'single_core_fallback', False))
            core_map_axis = 0 if self.op_info.tile_n is False else 1
            tcm_in0 = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[0], addr_gens[0], axis=0)
            l2_in0 = self.tensor_proxy.make_l2_mk_tensor(
                self.op_info.i_list[0], l2_map['in0'], axis=0, core_map_axis=core_map_axis, single_core=single_core_fallback
            )
            kn0_tensor_list = ListDictWrapper({}, tcm_in0, l2_in0)
            res.append(kn0_tensor_list)
            tcm_in1 = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[1], addr_gens[1], axis=0)
            if self.op_info.layout_in1 == 'MK':
                l2_in1 = self.tensor_proxy.make_l2_mk_tensor(
                    self.op_info.i_list[1], l2_map['in1'], axis=0, core_map_axis=core_map_axis, single_core=single_core_fallback
                )
            elif self.op_info.layout_in1 == 'M1':
                l2_in1 = self.tensor_proxy.make_l2_m1_tensor(self.op_info.i_list[1],
                                                             l2_map['in1'],
                                                             axis=0,
                                                             core_map_axis=core_map_axis,
                                                             is_tile_n=self.op_info.tile_n,
                                                             single_core=single_core_fallback)
            elif self.op_info.layout_in1 == 'M':
                l2_in1 = self.tensor_proxy.make_l2_m_tensor(self.op_info.i_list[1],
                                                             l2_map['in1'],
                                                             axis=0,
                                                             core_map_axis=core_map_axis,
                                                             is_tile_n=self.op_info.tile_n)
            kn1_tensor_list = ListDictWrapper({'tile_n': self.op_info.tile_n}, tcm_in1, l2_in1)
            res.append(kn1_tensor_list)

            l2_out = self.tensor_proxy.make_l2_mk_tensor(
                self.op_info.o_list[0], l2_map['out'], axis=0, core_map_axis=core_map_axis, single_core=single_core_fallback
            )
            kn2_tensor_list = ListDictWrapper({}, l2_in0, l2_in1, l2_out)
            res.append(kn2_tensor_list)

            tcm_out = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.o_list[0], addr_gens[-1], axis=0)
            kn3_tensor_list = ListDictWrapper({}, l2_out, tcm_out)
            res.append(kn3_tensor_list)

        elif self.op_info.layout_in0 == 'ELEMENT_WISE':
            core_map_axis = 0
            tcm_in0 = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[0], addr_gens[0], axis=0)
            l2_in0 = self.tensor_proxy.make_l2_mk_tensor(self.op_info.i_list[0], l2_map['in0'], axis=0, core_map_axis=core_map_axis)
            kn0_tensor_list = ListDictWrapper({}, tcm_in0, l2_in0)
            res.append(kn0_tensor_list)

            tcm_in1 = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[1], addr_gens[1], axis=0)
            l2_in1 = self.tensor_proxy.make_l2_mk_tensor(self.op_info.i_list[1], l2_map['in1'], axis=0, core_map_axis=core_map_axis)

            kn1_tensor_list = ListDictWrapper({}, tcm_in1, l2_in1)
            res.append(kn1_tensor_list)

            l2_out = self.tensor_proxy.make_l2_mk_tensor(self.op_info.o_list[0], l2_map['out'], axis=0, core_map_axis=core_map_axis)
            
            kn2_tensor_list = ListDictWrapper({}, l2_in0, l2_in1, l2_out)
            res.append(kn2_tensor_list)

            tcm_out = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.o_list[0], addr_gens[-1], axis=0)
            kn3_tensor_list = ListDictWrapper({}, l2_out, tcm_out)
            res.append(kn3_tensor_list)
        elif self.op_info.layout_in0 == 'KMM16K16':
            core_map_axis = 0
            l1_core_map_axis = 0
            tcm_in0 = self.tensor_proxy.make_tcm_kmk_tensor(self.op_info.i_list[0], addr_gens[0], axis=1)
            l2_in0 = self.tensor_proxy.make_l2_kmk_tensor(self.op_info.i_list[0], l2_map['in0'], axis=1, core_map_axis=core_map_axis)
            kn0_tensor_list = ListDictWrapper({}, tcm_in0, l2_in0)
            res.append(kn0_tensor_list)
            tcm_in1 = self.tensor_proxy.make_tcm_mk_tensor(self.op_info.i_list[1], addr_gens[1], axis=0)
            l2_in1 = self.tensor_proxy.make_l2_m_tensor(self.op_info.i_list[1],
                                                             l2_map['in1'],
                                                             axis=0,
                                                             core_map_axis=l1_core_map_axis)
            kn1_tensor_list = ListDictWrapper({'tile_n': self.op_info.tile_n}, tcm_in1, l2_in1)
            res.append(kn1_tensor_list)

            l2_out = self.tensor_proxy.make_l2_kmk_tensor(self.op_info.o_list[0], l2_map['out'], axis=1, core_map_axis=core_map_axis)
            if self.op_info.i_list[0].shape[-1] < 64:
                l2_in0_reshape = self.tensor_proxy.make_l2_mk_tensor(self.op_info.i_list[0], l2_map['in0'], axis=1, core_map_axis=core_map_axis)
                l2_out_reshape = self.tensor_proxy.make_l2_mk_tensor(self.op_info.o_list[0], l2_map['out'], axis=1, core_map_axis=core_map_axis)
            else:
                l2_in0_reshape = l2_in0
                l2_out_reshape = l2_out
            l2_in1_reshape = self.tensor_proxy.make_l2_m_tensor(self.op_info.i_list[1],
                                                             l2_map['in1'],
                                                             axis=1,
                                                             core_map_axis=l1_core_map_axis)
            kn2_tensor_list = ListDictWrapper({}, l2_in0_reshape, l2_in1_reshape, l2_out_reshape)
            res.append(kn2_tensor_list)

            tcm_out = self.tensor_proxy.make_tcm_kmk_tensor(self.op_info.o_list[0], addr_gens[-1],axis=1)
            kn3_tensor_list = ListDictWrapper({}, l2_out, tcm_out)
            res.append(kn3_tensor_list)


        #TODO other layout

        return res

    def run(self, tiling_units):
        addr_gens = self.generate_addr_generators()
        l2_map = self.l2_alloctor.alloc_memory(self.dag, tiling_units)
        kn_for_tensor_list = self.gen_tensor_list(l2_map, addr_gens)
        return addr_gens, kn_for_tensor_list


class VSVMemoryMapping(BaseMemoryMapping):

    def __init__(self, op_info, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)
        self.l2_alloctor = VSVL2Alloctor(op_info)

    def gen_tensor_list(self, l2_map, addr_gens):
        '''in scalar out'''
        res = []
        tcm_in = self.tensor_proxy.make_tcm_elewise_tensor(self.op_info.i_list[0], addr_gens[0])
        l2_in = self.tensor_proxy.make_l2_elewise_tensor(self.op_info.i_list[0], l2_map['in'])
        kn0_tensor_list = ListDictWrapper({}, tcm_in, l2_in)
        res.append(kn0_tensor_list)

        scalar = self.tensor_proxy.make_l2_scalar_tensor(self.op_info.i_list[0], self.op_info.scalar)
        l2_out = self.tensor_proxy.make_l2_elewise_tensor(self.op_info.o_list[0], l2_map['out'])
        kn1_tensor_list = ListDictWrapper({}, l2_in, scalar, l2_out)
        res.append(kn1_tensor_list)

        tcm_out = self.tensor_proxy.make_tcm_elewise_tensor(self.op_info.o_list[0], addr_gens[-1])
        kn2_tensor_list = ListDictWrapper({}, l2_out, tcm_out)
        res.append(kn2_tensor_list)

        return res

    def run(self, tiling_units):
        addr_gens = self.generate_addr_generators()
        l2_map = self.l2_alloctor.alloc_memory(self.dag, tiling_units)
        kn_for_tensor_list = self.gen_tensor_list(l2_map, addr_gens)
        return addr_gens, kn_for_tensor_list
