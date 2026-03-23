from abc import ABC, abstractmethod
from typing import Type, Set, ClassVar, Callable, Dict, Any
from enum import Enum, auto
from functools import wraps
from AGOPS.utility import SHTensor, ParallelDataMap, BufferType, SHType, Var, Expr, L2, ParallelDataMap, gen_round_times
from AGOPS.operator_compiler.kernel import *
from AGOPS.operator_compiler.task.tensor.attention.helper.common import SplitMode
from AGOPS.operator_compiler.task.tensor.attention.helper import KernelAdapter


def create_data_map(core_idx, cores):
    return ParallelDataMap(core_idx, cores, list(range(cores)))


class L2BufferManager():

    def __init__(self) -> None:
        self.k16 = 16
        self.n16 = 16

    def gen_tcm_tensor(self, tensor, name, shape, addr_generator, strides, addr=0, dtype=None, loc=BufferType.TCM):
        tcm_tensor = tensor.clone(name,
                                  dtype=tensor.dtype if (dtype == None) else dtype,
                                  addr_generator=addr_generator,
                                  addr=addr,
                                  loc=loc,
                                  shape=shape,
                                  strides=strides)
        return tcm_tensor

    def gen_l2_tensor(self, tensor, name, addr, shape, core_map, strides=None, dtype=None):
        return tensor.clone(name,
                            dtype=tensor.dtype if (dtype == None) else dtype,
                            shape=shape,
                            addr=addr,
                            loc=BufferType.L2,
                            core_map=core_map,
                            strides=strides)

    def gen_noc_tensor(self, tensor, name, addr, shape, core_map, strides=None, dtype=None):
        return tensor.clone(name,
                            dtype=tensor.dtype if (dtype == None) else dtype,
                            shape=shape,
                            addr=addr,
                            loc=BufferType.NOC_L2,
                            core_map=core_map,
                            strides=strides)

    def gen_scalar_tensor(self, tensor, name, scalar):
        scalar = tensor.clone(name, dtype=SHType.fp32, scalar=scalar, shape=(1,), addr=0, loc=None, core_map=None, strides=None)
        return scalar

    def gen_weight_tensor(self, tensor, name, weight_shape, dtype=None):
        weight = tensor.clone(name,
                              shape=weight_shape,
                              addr=0,
                              loc=BufferType.Weight,
                              core_map=None,
                              strides=None,
                              dtype=tensor.dtype if (dtype == None) else dtype)
        return weight


class ShapeType(Enum):
    """Shape type enumeration"""
    STATIC = auto()  # Static shape
    DYNAMIC = auto()  # Dynamic shape


class BasicArithmetic(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()


class BroadcastMode(Enum):
    NOP = auto()
    M_PACKED = auto()
    N = auto()


class KernelType(Enum):
    """Kernel type enumeration"""
    MATMUL = auto()
    LOAD_Q = auto()
    LOAD_K = auto()
    LOAD_KV_IDX = auto()
    LOAD_V = auto()
    LOAD_MASK = auto()
    LOAD_IDX_MASK = auto()
    ADD_MASK = auto()
    GEN_MASK = auto()
    Arithmetic = auto()
    SOFTMAX = auto()
    MULSADD = auto()
    SUB_EXP = auto()
    REDUCE = auto()
    ADD_SCORE = auto()
    LOAD_LUT = auto()
    TMDA_TRANS_V = auto()
    LOAD_REORDER_Q = auto()
    NOC_REORDER_Q = auto()
    STORE_REORDER_Q = auto()
    LOAD_REORDER_K = auto()
    NOC_REORDER_K = auto()
    STORE_REORDER_K = auto()
    Convert2D3D = auto()
    MUL_ADD = auto()
    ADD_MUL = auto()
    UPDATE_GLOBAL_MAX = auto()
    MAX = auto()
    STORE = auto()
    STORE_NOC = auto()
    NOC_S_CUR = auto()
    LOAD_MASK_ONE_TILE = auto()
    NOC_MASK = auto()
    MV_FEA = auto()
    ADD_MULS = auto()
    TRANSPOSE_V = auto()
    GEN_MASK_NEW = auto()



class BaseKernelTemplate(ABC):
    """Base class for all kernels"""
    REQUIRED_PARAMS: ClassVar[Set[str]] = set()
    OPTIONAL_PARAMS: ClassVar[Set[str]] = set()

    def __init__(self, **kwargs):
        # Merge defaults with provided kwargs
        self.config = {**kwargs}
        self.validate_config()

    def choose_kernel(self, kind):
        if kind == BasicArithmetic.ADD:
            return AddKernel('add')
        elif kind == BasicArithmetic.SUB:
            return SubKernel('sub')
        elif kind == BasicArithmetic.MUL:
            return MulKernel('mul')
        elif kind == BasicArithmetic.DIV:
            return DivKernel('div')

    def generate_broadcast_attrs(self, mode):
        if mode == BroadcastMode.NOP:
            return {}
        elif mode == BroadcastMode.M_PACKED:
            return {'broadcast': 'm_packed'}
        else:
            return {'broadcast': 'n'}

    def validate_config(self) -> None:
        """Validate kernel configuration"""
        all_required_params = self.REQUIRED_PARAMS

        missing_params = all_required_params - set(self.config.keys())
        if missing_params:
            raise ValueError(f"Missing required parameters: {missing_params}")

        unknown_params = set(self.config.keys()) - (all_required_params | self.OPTIONAL_PARAMS)
        if unknown_params:
            raise ValueError(f"Unknown parameters: {unknown_params}")

    @abstractmethod
    def generate_kn(self, i_list, addrs, remap_cell) :
        pass


def kernel_factory(kernel_type: KernelType) -> Callable:
    """Decorator for creating kernel factory functions"""

    def decorator(cls: Type[BaseKernelTemplate]) -> Callable:

        @wraps(cls)
        def wrapper(**kwargs) -> BaseKernelTemplate:
            # Start with base defaults
            default_config = {}
            default_config.update(kwargs)
            return cls(**default_config)

        wrapper.kernel_type = kernel_type
        wrapper.kernel_class = cls
        return wrapper

    return decorator


@kernel_factory(KernelType.MATMUL)
class TCMAutoMatMulTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'n', 'k'}
    OPTIONAL_PARAMS = {'wt_addr', 'o_dtype', 'mm_type'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'o_dtype': SHType.fp32}

    def generate_kn(self, i_list, addr_list, remap_cell):
        q_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        i_shape = (k_pie, self.config['m'], remap_cell.c16)
        n_pie = self.config['n'] // remap_cell.c16
        o_shape = (n_pie, self.config['m'], remap_cell.c16)
        wt_shape = (n_pie, k_pie, remap_cell.c16, remap_cell.c16)
        i_feature = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[0], i_shape, data_map, None)
        if self.config['mm_type'] == 1 or self.config['o_dtype'] == SHType.fp32:
            dst_strides = remap_cell.gen_t2v_strides(self.config['m'], self.config['n'], 4, L2.TENSOR_UNITS)
        else:
            dst_strides = None
        o_feature = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[-1], o_shape, data_map, dst_strides, self.config['o_dtype'])
        wt_addr = self.config['wt_addr']
        wt = L2BufferManager().gen_tcm_tensor(q_ten, '', wt_shape, None, None, wt_addr)
        kn = GemmKernel('mm1')
        kn.construct([i_feature, wt], [o_feature], {})
        return kn


@kernel_factory(KernelType.MATMUL)
class L2AutoMatMulTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'n', 'k', 'need_transpose'}
    OPTIONAL_PARAMS = {'i_idx', 'o_idx'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'i_idx': 0, 'o_idx': 0}

    def generate_kn(self, i_list, addr_list, remap_cell):
        q_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        i_shape = (k_pie, self.config['m'], remap_cell.c16)
        n_pie = self.config['n'] // remap_cell.c16
        o_shape = (n_pie, self.config['m'], remap_cell.c16)
        wt_shape = (n_pie, k_pie, remap_cell.c16, remap_cell.c16)
        i_offset = self.config['i_idx'] * self.config['m'] // L2.CORE_NUM * self.config['k'] * 2
        i_feature = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[0] + i_offset, i_shape, data_map, None)
        if self.config['need_transpose'] == True:
            dst_strides = remap_cell.gen_t2v_strides(self.config['m'], self.config['n'], 4, L2.TENSOR_UNITS)
            o_offset = 0
        else:
            dst_strides = None
            o_offset = self.config['o_idx'] * self.config['m'] // L2.CORE_NUM * self.config['n'] * 4
        o_feature = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[2] + o_offset, o_shape, data_map, dst_strides, SHType.fp32)
        wt = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[1], wt_shape, data_map)
        kn = GemmKernel('matmul')
        kn.construct([i_feature, wt], [o_feature], {})
        return kn


@kernel_factory(KernelType.LOAD_Q)
class LoadQTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b', 'idx'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1, 'idx': 0}

    def generate_kn(self, i_list, addr_list, remap_cell):
        q_ten = i_list[self.config['idx']]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_fea_tcm_strides(self.config['m'], self.config['k'], 1)
        tcm_q = L2BufferManager().gen_tcm_tensor(q_ten, '', shape, remap_cell.addr_gens[self.config['idx']], src_str, 0)
        dst_str = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['k'])
        l2_q = L2BufferManager().gen_l2_tensor(q_ten, '', addr_list[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_q')
        kn.construct([tcm_q], [l2_q], {})
        return kn


@kernel_factory(KernelType.LOAD_KV_IDX)
class LoadKVIdxTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'idx', 'addr'}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[self.config['idx']]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        shape = (self.config['m'], 1)
        tcm_ten = L2BufferManager().gen_tcm_tensor(ten, '', shape, None, None, self.config['addr'])
        l2_ten = L2BufferManager().gen_l2_tensor(ten, '', 0, shape, data_map, None)
        kn = KlRDMA('load_idx')
        kn.construct([tcm_ten], [l2_ten], {})
        return kn


@kernel_factory(KernelType.LOAD_K)
class LoadKTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'page_enable'}

    def generate_kn(self, i_list, addr_list, remap_cell):
        k_ten = i_list[1]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_k_tcm_strides(self.config['m'], self.config['k'], self.config['page_enable'])
        if self.config['page_enable'] == True:
            tcm_k = L2BufferManager().gen_tcm_tensor(k_ten, '', shape, None, src_str, 0)
        else:
            tcm_k = L2BufferManager().gen_tcm_tensor(k_ten, '', shape, remap_cell.addr_gens[1], src_str, 0)
        dst_str = remap_cell.gen_k_l2_strides(self.config['m'], self.config['k'])
        l2_k = L2BufferManager().gen_l2_tensor(k_ten, '', addr_list[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_k')
        kn.construct([tcm_k], [l2_k], {})
        return kn


@kernel_factory(KernelType.LOAD_V)
class LoadVTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'n', 'page_enable', 'layout_kind'}

    def generate_kn(self, i_list, addr_list, remap_cell):
        v_ten = i_list[2]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        k_pie = self.config['n'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_v_tcm_src_strides(self.config['m'], self.config['n'], 1, self.config['page_enable'], self.config['layout_kind'])
        if self.config['page_enable'] == True:
            tcm_v = L2BufferManager().gen_tcm_tensor(v_ten, '', shape, None, src_str, 0)
        else:
            tcm_v = L2BufferManager().gen_tcm_tensor(v_ten, '', shape, remap_cell.addr_gens[2], src_str, 0)
        if self.config['layout_kind'] == True:
            dst_str = remap_cell.gen_v_l2_dst_strides(self.config['m'], self.config['n'])
        else:
            dst_str = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['n'])
        l2_v = L2BufferManager().gen_l2_tensor(v_ten, '', addr_list[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_v')
        kn.construct([tcm_v], [l2_v], {})
        return kn


@kernel_factory(KernelType.STORE)
class StoreTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        o_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['k'])
        dst_str = remap_cell.gen_fea_tcm_strides(self.config['m'], self.config['k'], 1)
        tcm_o = L2BufferManager().gen_tcm_tensor(o_ten, '', shape, remap_cell.addr_gens[-1], dst_str, 0)
        l2_o = L2BufferManager().gen_l2_tensor(o_ten, '', addr_list[-1], shape, data_map, src_str)
        kn = KlWDMA('store')
        kn.construct([l2_o], [tcm_o], {})
        return kn


@kernel_factory(KernelType.STORE_NOC)
class StoreNocTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addrs, remap_cell):
        o_ten = i_list[0]
        var = self.config['m']
        per_tile_head_dim = self.config['k']
        shape = (per_tile_head_dim // remap_cell.c16, var, remap_cell.c16)

        wi_unit = var // 16
        src_str = [[L2.CORE_NUM, wi_unit * per_tile_head_dim // 16, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        data_map = create_data_map(1, L2.CORE_NUM)

        out_len0 = remap_cell.c16 * var * o_ten.ele_bytes // L2.DMA_UNITS
        out_len1 = per_tile_head_dim // 16
        out_str1 = remap_cell.var_list[0] * remap_cell.c16 * o_ten.ele_bytes // L2.DMA_UNITS
        dst_str = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]

        lid = Var('lid', dtype=SHType.int32)
        round_times = int((remap_cell.head_dim // remap_cell.c16) // (self.config['k'] // remap_cell.c16))

        base_addr = ((addrs[-1] // L2.L2_GROUP_SIZE) + (lid % round_times)) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        o_addr = base_addr + (lid % round_times) * (var // L2.CORE_NUM * shape[0] * remap_cell.c16 * o_ten.ele_bytes)
        tcm_o = L2BufferManager().gen_tcm_tensor(o_ten, '', shape, remap_cell.addr_gens[-1], dst_str, 0)
        l2_o = L2BufferManager().gen_l2_tensor(o_ten, '', o_addr, shape, data_map, src_str)
        kn = KlWDMA('store_noc')
        kn.construct([l2_o], [tcm_o], {})
        return kn


@kernel_factory(KernelType.LOAD_MASK)
class LoadMaskTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'idx'}
    OPTIONAL_PARAMS = {'b', }
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[self.config['idx']]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        src_str = remap_cell.gen_mask_tcm_strides(self.config['m'], self.config['k'])
        dst_str = remap_cell.gen_mask_l2_strides(self.config['m'], self.config['k'])
        tcm_mask = L2BufferManager().gen_tcm_tensor(ten, '', shape, remap_cell.addr_gens[self.config['idx']], src_str, 0)
        l2_mask = L2BufferManager().gen_l2_tensor(ten, '', addr_list[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_mask')
        kn.construct([tcm_mask], [l2_mask], {})
        return kn

@kernel_factory(KernelType.LOAD_IDX_MASK)
class LoadIdxMaskTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'idx', 'addr'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[self.config['idx']]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        src_str = remap_cell.gen_mask_tcm_strides(self.config['m'], self.config['k'])
        dst_str = remap_cell.gen_mask_l2_strides(self.config['m'], self.config['k'])
        tcm_mask = L2BufferManager().gen_tcm_tensor(ten, '', shape, None, src_str, addr=self.config['addr'])
        l2_mask = L2BufferManager().gen_l2_tensor(ten, '', addr_list[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_idx_mask')
        kn.construct([tcm_mask], [l2_mask], {})
        return kn
        


@kernel_factory(KernelType.ADD_MASK)
class AddMaskTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'i0_dtype', 'o_dtype'}
    OPTIONAL_PARAMS = {'broadcast_mode'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'broadcast': BroadcastMode.M_PACKED}

    def generate_kn(self, i_list, addr_list, remap_cell):
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        lhs_shape = (self.config['m'], self.config['k'])
        if self.config['broadcast_mode'] == BroadcastMode.M_PACKED:
            rhs_shape = (self.config['m'], 1)
        elif self.config['broadcast_mode'] == BroadcastMode.N:
            rhs_shape = (L2.CORE_NUM, self.config['k'])
        else:
            rhs_shape = (self.config['m'], self.config['k'])
        o_shape = lhs_shape
        ten = i_list[3]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        lhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], lhs_shape, data_map, dtype=self.config['i0_dtype'])
        if self.config['m'] == 1 and isinstance(self.config['m'], int):
            rhs_strides = None
        else:
            rhs_strides = remap_cell.gen_mask_src_strides(self.config['m'], self.config['k'])
        rhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], rhs_shape, data_map, strides=rhs_strides)
        o = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], o_shape, data_map, dtype=self.config['o_dtype'])
        kn = AddKernel('add_mask')
        attrs = self.generate_broadcast_attrs(self.config['broadcast_mode'])
        kn.construct([lhs, rhs], [o], attrs)
        return kn


@kernel_factory(KernelType.Arithmetic)
class ArithmeticTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'i0_dtype', 'o_dtype', 'i1_dtype', 'type'}
    OPTIONAL_PARAMS = {'broadcast_mode'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'broadcast': BroadcastMode.M_PACKED}

    def generate_kn(self, i_list, addr_list, remap_cell):
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        lhs_shape = (self.config['m'], self.config['k'])
        if self.config['broadcast_mode'] == BroadcastMode.M_PACKED:
            rhs_shape = (self.config['m'], 1)
        elif self.config['broadcast_mode'] == BroadcastMode.N:
            rhs_shape = (L2.CORE_NUM, self.config['k'])
        else:
            rhs_shape = (self.config['m'], self.config['k'])
        o_shape = lhs_shape
        ten = i_list[0]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        lhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], lhs_shape, data_map, dtype=self.config['i0_dtype'])
        rhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], rhs_shape, data_map, dtype=self.config['i1_dtype'])
        o = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], o_shape, data_map, dtype=self.config['o_dtype'])
        kn = self.choose_kernel(self.config['type'])
        attrs = self.generate_broadcast_attrs(self.config['broadcast_mode'])
        kn.construct([lhs, rhs], [o], attrs)
        return kn


@kernel_factory(KernelType.MUL_ADD)
class MulAddTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[3]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        shape = (self.config['m'], 1)
        in0 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape, data_map, dtype=SHType.fp32)
        in1 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], shape, data_map, dtype=SHType.fp32)
        in2 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], shape, data_map, dtype=SHType.fp32)
        out = L2BufferManager().gen_l2_tensor(ten, '', addr_list[3], shape, data_map, dtype=SHType.fp32)
        kn = MulAddKernel('mul_add')
        kn.construct([in0, in1, in2], [out], {})
        return kn


@kernel_factory(KernelType.ADD_MUL)
class AddMulTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[3]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        in0 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape, data_map, dtype=SHType.fp32)
        in1 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], shape, data_map, dtype=SHType.fp32)
        in2 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], (self.config['m'], 1), data_map, dtype=SHType.fp32)
        out = L2BufferManager().gen_l2_tensor(ten, '', addr_list[3], shape, data_map, dtype=SHType.fp32)
        kn = AddMulKernel('add_mul')
        kn.construct([in0, in1, in2], [out], {})
        return kn


@kernel_factory(KernelType.UPDATE_GLOBAL_MAX)
class UpdateGlobalMaxTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        shape0 = (self.config['m'], self.config['k'])
        shape1 = (self.config['m'], 1)
        in0 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape0, data_map, dtype=SHType.fp32)
        in1 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], shape1, data_map, dtype=SHType.fp32)
        out = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], shape1, data_map, dtype=SHType.fp32)
        kn = UpdateGlobalMaxKernel('update')
        kn.construct([in0, in1], [out], {})
        return kn


@kernel_factory(KernelType.SUB_EXP)
class SubExpTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'use_vector'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'use_vector': False}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (1, self.config['m'], self.config['k'])
        o = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], shape, data_map)
        if self.config['use_vector']:
            shape = (1, self.config['m'], 1)
            o.dtype = SHType.fp32
        rhs_shape = (1, self.config['m'], 1)
        lhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape, data_map, dtype=SHType.fp32)
        rhs = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], rhs_shape, data_map, dtype=SHType.fp32)
        kn = SubExpKernel('sub_exp')
        kn.construct([lhs, rhs], [o], {})
        return kn


@kernel_factory(KernelType.REDUCE)
class ReduceTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'type'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'type': 'max'}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        i_shape = (self.config['m'], self.config['k'])
        o_shape = (self.config['m'], 1)
        if self.config['type'] == 'max':
            i_dtype = SHType.fp32
            kn = ReduceMaxKernel('reduce_max')
        else:
            i_dtype = ten.dtype
            kn = ReduceSumKernel('reduce_sum')
            
        o_dtype = SHType.fp32
        i_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], i_shape, data_map, dtype=i_dtype)
        o_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], o_shape, data_map, dtype=o_dtype)
        kn.construct([i_ten], [o_ten], {})
        return kn


@kernel_factory(KernelType.MAX)
class MaxTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m'}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        shape = (self.config['m'], 1)
        kn = MaxKernel('max')
        dtype = SHType.fp32
        i0_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape, data_map, None, dtype=dtype)
        i1_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], shape, data_map, None, dtype=dtype)
        o_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[-1], shape, data_map, None, dtype=dtype)
        kn.construct([i0_ten, i1_ten], [o_ten], {})
        return kn


@kernel_factory(KernelType.Convert2D3D)
class Convert2D3DTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'side', 'ele_bytes'}
    OPTIONAL_PARAMS = {'mem_unit'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'mem_unit': L2.DLT_UNITS}

    def generate_kn(self, i_list, addr_list, remap_cell):
        ten = i_list[3]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        m = self.config['m'] // L2.CORE_NUM
        i_shape = (m, self.config['k'])
        o_shape = (self.config['k'] // self.config['mem_unit'], m, self.config['mem_unit'])
        if self.config['ele_bytes'] == 4:
            dtype = SHType.fp32
        else:
            dtype = i_list[0].dtype
        strides = remap_cell.gen_v2t_strides(m, self.config['k'], self.config['ele_bytes'], self.config['mem_unit'])
        if self.config['side'] == 'src':
            i_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], i_shape, data_map, strides, dtype=dtype)
        else:
            i_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], i_shape, data_map, dtype=dtype)
        if self.config['side'] == 'dst':
            o_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], o_shape, data_map, strides, dtype=dtype)
        else:
            o_ten = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], o_shape, data_map, dtype=dtype)

        kn = KlDLT('v2t')
        kn.construct([i_ten], [o_ten], {})
        return kn


@kernel_factory(KernelType.LOAD_REORDER_Q)
class LoadReorderQTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'base_unit'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {
        'b': 1,
    }

    def generate_kn(self, i_list, addr_list, remap_cell, loop_no, batch_no = 1):
        q_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = i_list[0].shape[-3]
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_fea_tcm_strides(self.config['m'], self.config['k'], self.config['b'])
        offset = self.config['base_unit'] * remap_cell.c16 * i_list[0].ele_bytes * loop_no
        offset += remap_cell.var_list[0] * batch_no * remap_cell.c16 * i_list[0].ele_bytes
        tcm_q = L2BufferManager().gen_tcm_tensor(q_ten, '', shape, None, src_str, addr=i_list[0].addr + offset)
        dst_str = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['k'])
        l2_q = L2BufferManager().gen_l2_tensor(q_ten, '', 0, shape, data_map, dst_str)
        kn = KlRDMA('pre_load_q')
        kn.construct([tcm_q], [l2_q], {})
        return kn


@kernel_factory(KernelType.LOAD_REORDER_K)
class LoadReorderKTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'base_unit'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {
        'b': 1,
    }

    def generate_kn(self, i_list, addr_list, remap_cell, loop_no, batch_no = 1):
        ten = i_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = i_list[0].shape[-3]
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_str = remap_cell.gen_fea_tcm_strides(self.config['m'], self.config['k'], self.config['b'])
        offset = self.config['base_unit'] * remap_cell.c16 * i_list[0].ele_bytes * loop_no
        offset += remap_cell.var_list[0] * batch_no * remap_cell.c16 * i_list[0].ele_bytes
        tcm_k = L2BufferManager().gen_tcm_tensor(ten, '', shape, None, src_str, addr=ten.addr + offset)
        dst_str = remap_cell.gen_round_k_l2_dst_strides(self.config['m'], self.config['k'])
        l2_k = L2BufferManager().gen_l2_tensor(ten, '', 0, shape, data_map, dst_str)
        kn = KlRDMA('pre_load_k')
        kn.construct([tcm_k], [l2_k], {})
        return kn


@kernel_factory(KernelType.STORE_REORDER_Q)
class StoreReorderQTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'base_unit'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {
        'b': 1,
    }

    def generate_kn(self, i_list, addr_list, remap_cell, loop_no):
        q_ten = i_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        round_times = gen_round_times(remap_cell.heads)[0] + 1
        offset = self.config['base_unit'] * remap_cell.c16 * i_list[0].ele_bytes * loop_no
        src_str = remap_cell.gen_round_q_l2_strides(self.config['m'], int(self.config['k'] * remap_cell.heads[0]), round_times)
        dst_str = remap_cell.gen_fea_tcm_strides(self.config['m'], self.config['k'], self.config['b'])
        l2_q = L2BufferManager().gen_l2_tensor(q_ten, '', 0, shape, data_map, src_str)
        tcm_q = L2BufferManager().gen_tcm_tensor(q_ten, '', shape, None, dst_str, addr=i_list[1].addr + offset)
        kn = KlWDMA('pre_store_q')
        kn.construct([l2_q], [tcm_q], {})
        return kn


@kernel_factory(KernelType.STORE_REORDER_K)
class StoreReorderKTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'base_unit'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {
        'b': 1,
    }

    def generate_kn(self, i_list, addr_list, remap_cell, loop_no):
        ten = i_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        round_times = gen_round_times(remap_cell.heads)[0] + 1
        base_offset = remap_cell.var_list[0] * self.config['k'] * i_list[0].ele_bytes
        offset = base_offset + self.config['base_unit'] * self.config['k'] * i_list[0].ele_bytes * loop_no
        src_str = remap_cell.gen_round_k_l2_src_strides(self.config['m'], int(self.config['k'] * remap_cell.heads[1]), round_times)
        dst_str = None
        l2_k = L2BufferManager().gen_l2_tensor(ten, '', 0, shape, data_map, src_str)
        tcm_k = L2BufferManager().gen_tcm_tensor(ten, '', shape, None, dst_str, addr=i_list[1].addr + offset)
        kn = KlWDMA('pre_store_k')
        kn.construct([l2_k], [tcm_k], {})
        return kn


@kernel_factory(KernelType.TMDA_TRANS_V)
class ReorderVTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'offset', 'base_unit'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {
        'b': 1,
    }

    def generate_kn(self, i_list, addr_list, remap_cell, batch_no):
        i_ten, o_ten = i_list[0], i_list[1]
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        src_base_offset = remap_cell.c16 * i_list[0].ele_bytes * self.config['offset']
        dst_base_offset = self.config['offset'] * self.config['k'] * i_list[0].ele_bytes
        src_offset = src_base_offset + remap_cell.var_list[1] * batch_no * remap_cell.c16 * i_list[0].ele_bytes
        dst_offset = remap_cell.var_list[1] * remap_cell.head_dim * i_list[1].ele_bytes
        dst_offset += remap_cell.var_list[0] * remap_cell.head_dim * i_list[0].ele_bytes
        dst_offset += dst_base_offset
        src_str = remap_cell.gen_v_tcm_src_strides(self.config['m'], self.config['k'], self.config['b'])
        dst_str = remap_cell.gen_v_tcm_dst_strides(self.config['k'], self.config['offset'], self.config['base_unit'])
        cur_v = L2BufferManager().gen_tcm_tensor(i_ten, '', shape, None, src_str, addr=i_ten.addr + src_offset)
        other_v = L2BufferManager().gen_tcm_tensor(o_ten, '', shape, None, dst_str, addr=o_ten.addr + dst_offset)
        kn = KlTDMA('reorder_v')
        kn.construct([cur_v], [other_v], {})
        return kn


@kernel_factory(KernelType.LOAD_REORDER_Q)
class NocQTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}

    def generate_kn(self, i_list, addr_list, remap_cell, round_times, is_gqa = True):
        q_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // remap_cell.c16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        strides = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['k'])
        if is_gqa:
            src_addr = round_times * L2.L2_GROUP_SIZE
            dst_addr = (round_times + 1) * L2.L2_GROUP_SIZE
        else:
            src_addr = round_times * (L2.L2_GROUP_NUM // (gen_round_times(remap_cell.heads)[0] + 1)) * L2.L2_GROUP_SIZE
            dst_addr = (round_times + 1) * (L2.L2_GROUP_NUM // (gen_round_times(remap_cell.heads)[0] + 1)) * L2.L2_GROUP_SIZE
        cur_q = L2BufferManager().gen_l2_tensor(q_ten, '', src_addr, shape, data_map, strides)
        other_q = L2BufferManager().gen_noc_tensor(q_ten, '', dst_addr, shape, data_map, strides)
        kn = KlWDMA('noc_q')
        kn.construct([cur_q], [other_q], {})
        return kn


@kernel_factory(KernelType.NOC_REORDER_K)
class NocKTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}

    def generate_kn(self, i_list, addr_list, remap_cell, round_times):
        ten = i_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        k_pie = self.config['k'] // 16
        shape = (k_pie, self.config['m'], remap_cell.c16)
        strides = remap_cell.gen_common_l2_dst_strides(self.config['m'], self.config['k'])
        if len(addr_list) == 0:
            src_addr = round_times * (L2.L2_GROUP_NUM // (gen_round_times(remap_cell.heads)[0] + 1)) * L2.L2_GROUP_SIZE
            dst_addr = (round_times + 1) * (L2.L2_GROUP_NUM // (gen_round_times(remap_cell.heads)[0] + 1)) * L2.L2_GROUP_SIZE
        else:
            src_addr = addr_list[0]
            dst_addr = addr_list[-1]
        cur_k = L2BufferManager().gen_l2_tensor(ten, '', src_addr, shape, data_map, strides)
        other_k = L2BufferManager().gen_noc_tensor(ten, '', dst_addr, shape, data_map, strides)
        kn = KlWDMA('noc_k')
        kn.construct([cur_k], [other_k], {})
        return kn


@kernel_factory(KernelType.LOAD_LUT)
class LoadLutTemplate(BaseKernelTemplate):

    def generate_kn(self, i_list, addr_list, remap_cell):
        tcm_ten = i_list[-1].clone("tcm_lut", loc=BufferType.TCM, dtype=SHType.uint8)
        l2_lut = tcm_ten.clone("l2_lut", loc=BufferType.LUT, addr=0, dtype=SHType.uint8)
        kn = KlRDMA('load_muls_lut')
        kn.construct([tcm_ten], [l2_lut], {'rdma_mode': 'broadcast'})
        return kn


@kernel_factory(KernelType.NOC_S_CUR)
class NocSCurTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'n'}
    OPTIONAL_PARAMS = {'b'}

    def generate_kn(self, i_list, addrs, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['n'])
        strides = remap_cell.gen_2d_l2_strides(self.config['m'], self.config['n'], 4)
        S_cur = L2BufferManager().gen_l2_tensor(ten, '', addrs[0], shape, data_map, strides, SHType.fp32)
        other_S_cur = L2BufferManager().gen_noc_tensor(ten, '', addrs[1], shape, data_map, strides, SHType.fp32)
        kn = KlWDMA('noc_S_cur')
        kn.construct([S_cur], [other_S_cur], {})
        return kn


@kernel_factory(KernelType.LOAD_MASK_ONE_TILE)
class LoadMaskOneTileTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addrs, remap_cell):
        m_ten = i_list[3]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        src_str = remap_cell.gen_mask_tcm_strides(self.config['m'], self.config['k'])
        dst_str = remap_cell.gen_mask_l2_strides(self.config['m'], self.config['k'])
        tcm_mask = L2BufferManager().gen_tcm_tensor(m_ten, '', shape, None, src_str, addrs[0])
        l2_mask = L2BufferManager().gen_l2_tensor(m_ten, '', addrs[-1], shape, data_map, dst_str)
        kn = KlRDMA('load_mask_one_tile')
        kn.construct([tcm_mask], [l2_mask], {})
        return kn


@kernel_factory(KernelType.NOC_MASK)
class NocMaskTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}

    def generate_kn(self, i_list, addrs, remap_cell):
        m_ten = i_list[3]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        strides = remap_cell.gen_mask_l2_strides(self.config['m'], self.config['k'])
        cur_m = L2BufferManager().gen_l2_tensor(m_ten, '', addrs[0], shape, data_map, strides)
        other_m = L2BufferManager().gen_noc_tensor(m_ten, '', addrs[0], shape, data_map, strides)
        kn = KlWDMA('noc_mask')
        kn.construct([cur_m], [other_m], {})
        return kn


@kernel_factory(KernelType.MV_FEA)
class MvFeatureTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}

    def generate_kn(self, i_list, addrs, remap_cell):
        q_ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self.config['k']
        round_times = int(1 / remap_cell.heads[0])
        var = self.config['m']
        shape = (pertile_head_dim * (round_times - 1) // 16, var // L2.CORE_NUM, remap_cell.c16)
        if round_times > 1:
            head = int(1 / remap_cell.heads[0]) - 1
            len1 = head
            str1 = L2.L2_GROUP_SIZE // L2.DLT_UNITS
            len0 = pertile_head_dim * var * q_ten.ele_bytes // L2.DLT_UNITS // L2.CORE_NUM
            src_strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        else:
            src_strides = None
        dst_strides = None
        cur_q = L2BufferManager().gen_l2_tensor(q_ten, '', addrs[0], shape, data_map, src_strides)
        dst_addr = var // L2.CORE_NUM * pertile_head_dim * q_ten.ele_bytes
        other_q = L2BufferManager().gen_l2_tensor(q_ten, '', dst_addr, shape, data_map, dst_strides)
        kn = KlDLT('mv_fea')
        kn.construct([cur_q], [other_q], {})
        return kn
    


@kernel_factory(KernelType.ADD_MULS)
class AddMulsTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k', 'scalar'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addr_list, remap_cell) :
        ten = i_list[3]
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        in0 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[0], shape, data_map, dtype=SHType.fp32)
        in1 = L2BufferManager().gen_l2_tensor(ten, '', addr_list[1], shape, data_map, dtype=SHType.fp32)
        in2 = L2BufferManager().gen_scalar_tensor(ten, '', scalar=self.config['scalar'])
        out = L2BufferManager().gen_l2_tensor(ten, '', addr_list[2], shape, data_map, dtype=SHType.fp32)
        kn = AddMulsKernel('add_mul')
        kn.construct([in0, in1, in2], [out], {})
        return kn

@kernel_factory(KernelType.TRANSPOSE_V)
class GenTransposeVTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addrs, remap_cell) :
        ten = i_list[4]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        per_tile_head_dim = self.config['k']
        var = self.config['m']
        shape = (var // 16, per_tile_head_dim // 16, 4, 16)
        len2 = var // 16
        len1 = per_tile_head_dim // 16
        len0 = 8
        str2 = len0
        str1 = len2 * len0
        dst_strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        in_ten = L2BufferManager().gen_l2_tensor(ten, '', addrs[0], shape, data_map)
        out_ten = L2BufferManager().gen_l2_tensor(ten, '', addrs[-1], shape, data_map, dst_strides)
        kn = KlDLT('gen_transpose_V')
        kn.construct([in_ten], [out_ten], {})
        return kn 

@kernel_factory(KernelType.GEN_MASK_NEW)
class GenMaskTemplate(BaseKernelTemplate):
    REQUIRED_PARAMS = {'m', 'k'}
    OPTIONAL_PARAMS = {'b'}
    KERNEL_DEFAULT_CONFIG: ClassVar[Dict[str, Any]] = {'b': 1}

    def generate_kn(self, i_list, addrs, remap_cell):
        ten = i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        shape = (self.config['m'], self.config['k'])
        mask_len = shape[-1]
        local_seq_len = shape[-2]

        valid_length = local_seq_len * mask_len
        
        init_index = 0
        left_index = 0
        right_index = 0 + mask_len - 1

        attrs = {
            'valid_length': valid_length,
            'left_index': left_index,
            'right_index': right_index,
            'init_index': init_index,
        }

        dst_len0 = mask_len * 2 // L2.DMA_UNITS * 4
        dst_len1 =  4
        dst_str1 = L2.L2_SIZE // L2.DMA_UNITS
        dst_len2 = local_seq_len // 16
        dst_str2 = dst_len0
        dst_strides = [[dst_len0, dst_len1, dst_len2, 1], [1, dst_str1, dst_str2, 0]]

        nop = L2BufferManager().gen_l2_tensor(ten, 'nop', addrs[0], shape, data_map, strides=None)
        l2_mask = L2BufferManager().gen_l2_tensor(ten, '', addrs[0], shape, data_map, dst_strides)
        kn = KlTDMA('gen_mask')
        kn.construct([nop], [l2_mask], attrs)
        return kn




class KernelProxy(object):

    def __init__(self, i_list, o_list, remap_cell, attention_type, algorithm, page_enable = False, layout_kind = False) -> None:
        var = i_list[0].shape[-2]
        if isinstance(var, Expr):
            self.shape_mode = ShapeType.DYNAMIC
        else:
            self.shape_mode = ShapeType.STATIC
        self.remap_cell = remap_cell
        self.i_list = i_list
        self.o_list = o_list
        self.type = attention_type
        self.algorithm = algorithm
        self.page_enable = page_enable
        self.layout_kind = layout_kind
        self.ka = KernelAdapter(i_list)

    def set_kn_attrs(self, kernel, attrs):
        kernel.attrs = attrs

    def add_kn_attr(self, kernel, attrs):
        kernel.attrs.update(attrs)

    def intra_sync(self, kn, sbarrier, wbarrier) -> None:
        kn.set_sbarrier(sbarrier)
        kn.set_wbarrier(wbarrier)

    def inter_sync(self, kn, inter_sbarrier, inter_wbarrier, addr_id) -> None:
        kn.set_inter_sbarrier(inter_sbarrier)
        kn.set_inter_wbarrier(inter_wbarrier)
        kn.set_head_addr_id(addr_id)

    def set_inter_addr_id(self, kn, addr_id):
        kn.tensor_out_list[0].inter_addr_id = addr_id

    def load_lut(self, tiling_status, addr_list, sbarriers, wbarriers) :
        load_lut = LoadLutTemplate()
        kn = load_lut.generate_kn(self.i_list, [], self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def load_reorder_q(self, tiling_status, sbarriers, inter_sb, addr_id, loop_no, batch_no) :
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[0] % self.remap_cell.normal_vars[3]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[0])
        load_q = LoadReorderQTemplate(m=var, k=k, b=self.remap_cell.batch, base_unit=self.remap_cell.normal_vars[3])
        kn = load_q.generate_kn(self.i_list, [], self.remap_cell, loop_no, batch_no)
        self.intra_sync(kn, sbarriers, [])
        self.inter_sync(kn, inter_sb, [], addr_id)
        return kn

    def load_q(self, tiling_status, addr_list, sbarriers, wbarriers, k, idx = 0) :
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[0]
        else:
            var = self.remap_cell.remain_vars[0]
        load_q_kn = LoadQTemplate(m=var, k=k, idx=idx)
        kn = load_q_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def load_kv_idx(self, tiling_status, addr_list, sbarriers, idx, addr, offset) :
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[1] // 16
        else:
            var = self.remap_cell.remain_vars[1] // 16
        real_addr = addr + offset * self.remap_cell.normal_vars[1] // 16 * 4
        load_idx_kn = LoadKVIdxTemplate(m=var, idx=idx, addr=real_addr)
        kn = load_idx_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.set_kn_attrs(kn, self.ka.gen_fill_param_attrs())
        self.intra_sync(kn, sbarriers, [])
        return kn

    def load_k(self, tiling_status, addr_list, sbarriers, wbarriers, k, need_idx = True):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[1]
        else:
            var = self.remap_cell.remain_vars[1]
        load_k_kn = LoadKTemplate(m=var, k=k, page_enable=need_idx)
        kn = load_k_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        if self.page_enable and need_idx:
            self.set_kn_attrs(kn, self.ka.gen_gather_attrs(axis=1))
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def load_v(self, tiling_status, addr_list, sbarriers, wbarriers, n, need_idx = True):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[2]
        else:
            var = self.remap_cell.remain_vars[2]
        load_v_kn = LoadVTemplate(m=var, n=n, page_enable=need_idx, layout_kind=self.layout_kind)
        kn = load_v_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        if self.page_enable and need_idx:
            self.set_kn_attrs(kn, self.ka.gen_gather_attrs(axis=1))
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def store(self, tiling_status, addr_list, sbarriers, wbarriers, k) :
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[0]
        else:
            var = self.remap_cell.remain_vars[0]
        store_kn = StoreTemplate(m=var, k=k)
        kn = store_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def store_noc(self, tiling_status, addr_list, sbarriers, wbarriers, k) :
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[0]
        else:
            var = self.remap_cell.remain_vars[0]
        store_kn = StoreNocTemplate(m=var, k=k)
        kn = store_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def load_mask(self, tiling_status, addr_list, sbarriers, wbarriers, idx = 3) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = (self.remap_cell.remain_vars[1] + 63) // 64 * 64
        load_mask_kn = LoadMaskTemplate(m=m, k=k, idx=idx)
        kn = load_mask_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def load_idx_mask(self, tiling_status, addr_list, sbarriers, wbarriers, i, j, idx = 3) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]

        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = (self.remap_cell.remain_vars[1] + 63) // 64 * 64

        real_addr = self.i_list[3].addr + (i * self.remap_cell.normal_vars[0] * self.i_list[3].shape[-1] + j * self.remap_cell.normal_vars[1]) * self.i_list[3].ele_bytes
        load_idx_kn = LoadIdxMaskTemplate(m=m, k=k, idx=idx, addr=real_addr)
        kn = load_idx_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def add_mask(self, tiling_status, addr_list, sbarriers, wbarriers, if_broadcast=False) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        add_mask_kn = AddMaskTemplate(m=m, k=k, broadcast_mode=BroadcastMode.NOP, i0_dtype=SHType.fp32, o_dtype=SHType.fp32)
        kn = add_mask_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        if isinstance(k, Expr):
            self.add_kn_attr(kn, self.ka.gen_var_mul_attrs())
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def add_res(self, tiling_status, addr_list, sbarriers, wbarriers, flag) :
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if isinstance(self.remap_cell.head_dim, int):
            k = self.remap_cell.head_dim if flag else int(self.remap_cell.heads[2] * self.remap_cell.head_dim)
        else:
            k = self.remap_cell.head_dim[0]
        add_kn = ArithmeticTemplate(m=m,
                                    k=k,
                                    broadcast_mode=BroadcastMode.NOP,
                                    i0_dtype=SHType.fp32,
                                    i1_dtype=SHType.fp32,
                                    o_dtype=SHType.fp32,
                                    type=BasicArithmetic.ADD)
        kn = add_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def mul_add(self, tiling_status, addr_list, sbarriers, wbarriers) :
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        mul_add_kn = MulAddTemplate(m=m)
        kn = mul_add_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def add_mul(self, tiling_status, addr_list, sbarriers, wbarriers, flag = False) :
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if isinstance(self.remap_cell.head_dim, int):
            if flag:
                k = self.remap_cell.head_dim
            else:
                k = int(self.remap_cell.heads[2] * self.remap_cell.head_dim)
        else:
            k = self.remap_cell.head_dim[0]
        add_mul_kn = AddMulTemplate(m=m, k=k)
        kn = add_mul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def max(self, tiling_status, addr_list, sbarriers, wbarriers) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        max_kn = MaxTemplate(m=m)
        kn = max_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def update_global_max(self, tiling_status, addr_list, sbarriers, wbarriers) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        up_kn = UpdateGlobalMaxTemplate(m=m, k=k)
        kn = up_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def mul(self, tiling_status, addr_list, sbarriers, wbarriers, flag) :
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if isinstance(self.remap_cell.head_dim, int):
            k = self.remap_cell.head_dim if flag else int(self.remap_cell.heads[2] * self.remap_cell.head_dim)
        else:
            k = self.remap_cell.head_dim[0]
        mul_kn = ArithmeticTemplate(m=m,
                                    k=k,
                                    broadcast_mode=BroadcastMode.M_PACKED,
                                    i0_dtype=SHType.fp32,
                                    i1_dtype=SHType.fp32,
                                    o_dtype=SHType.fp32,
                                    type=BasicArithmetic.MUL)
        kn = mul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        # if isinstance(m, Expr):
        self.add_kn_attr(kn, self.ka.gen_var_mul_attrs())
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def div(self, tiling_status, addr_list, sbarriers, wbarriers, flag) :
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if isinstance(self.remap_cell.head_dim, int):
            k = self.remap_cell.head_dim if flag else int(self.remap_cell.heads[2] * self.remap_cell.head_dim)
        else:
            k = self.remap_cell.head_dim[0]
        
        div_kn = ArithmeticTemplate(m=m,
                                    k=k,
                                    broadcast_mode=BroadcastMode.M_PACKED,
                                    i0_dtype=SHType.fp32,
                                    i1_dtype=SHType.fp32,
                                    o_dtype=self.o_list[0].dtype,
                                    type=BasicArithmetic.DIV)
        kn = div_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def sub_exp(self, tiling_status, addr_list, sbarriers, wbarriers, use_vector=False) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        sub_exp_kn = SubExpTemplate(m=m, k=k, use_vector=use_vector)
        kn = sub_exp_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        if not use_vector:
            self.set_kn_attrs(kn, self.ka.gen_align_attrs())
        return kn

    def reduce(self, tiling_status, addr_list, sbarriers, wbarriers, type) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        reduce_kn = ReduceTemplate(m=m, k=k, type=type)
        kn = reduce_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def vector2tensor(self, tiling_status, addr_list, sbarriers, wbarriers) :
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        v2t_kn = Convert2D3DTemplate(m=m, k=k, mem_unit=L2.DLT_UNITS, side='dst', ele_bytes=2)
        kn = v2t_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def tensor2vector(self, tiling_status, addr_list, barriers, k):
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        t2v_kn = Convert2D3DTemplate(m=m, k=k, mem_unit=L2.DLT_UNITS, side='src', ele_bytes=4)
        kn = t2v_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        if len(barriers[2]) != 0 or len(barriers[3]) != 0:
            self.inter_sync(kn, barriers[2], barriers[3], 0)
        return kn

    def vector2tensor_res(self, tiling_status, addr_list, sbarriers, wbarriers, flag):
        if tiling_status == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if isinstance(self.remap_cell.head_dim, int):
            if not flag:
                k = int(self.remap_cell.heads[0] * self.remap_cell.head_dim)
            else:
                k = self.remap_cell.head_dim
        else:
            k = self.remap_cell.head_dim[0]
        v2t_kn = Convert2D3DTemplate(m=m, k=k, mem_unit=L2.DLT_UNITS, side='dst', ele_bytes=2)
        kn = v2t_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def l2_auto_matmul1(self, tiling_status, addr_list, barrriers, k, i_idx = 0, addr_id = 9, use_lut=True) :
        base_unit = self.remap_cell.normal_vars[1]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        n = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            n = self.remap_cell.remain_vars[1]
        matmul_kn = L2AutoMatMulTemplate(m=m, n=n, k=k, need_transpose=True, i_idx=i_idx, o_idx=0)
        kn = matmul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barrriers[0], barrriers[1])
        if len(barrriers[2]) != 0 or len(barrriers[3]) != 0:
            self.inter_sync(kn, barrriers[2], barrriers[3], addr_id)
        self.set_kn_attrs(kn, self.ka.gen_matmul_1_attrs(False, use_lut))
        return kn

    def l2_auto_matmul2(self, tiling_status, addr_list, barrriers, n, o_idx = 0, need_transpose = False):
        base_unit = self.remap_cell.normal_vars[2]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        k = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            k = self.remap_cell.remain_vars[2]
        matmul_kn = L2AutoMatMulTemplate(m=m, n=n, k=k, need_transpose=need_transpose, i_idx=0, o_idx=o_idx)
        kn = matmul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barrriers[0], barrriers[1])
        if len(barrriers[2]) != 0 or len(barrriers[3]) != 0:
            self.inter_sync(kn, barrriers[2], barrriers[3], 9)
        self.set_kn_attrs(kn, self.ka.gen_matmul_2_attrs(False))
        return kn

    def add_score(self, tiling_status, addr_list, barriers, addr_id = 9):
        base_unit = self.remap_cell.normal_vars[1]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        k = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            k = self.remap_cell.remain_vars[1]
        add_kn = ArithmeticTemplate(m=m,
                                    k=k,
                                    broadcast_mode=BroadcastMode.NOP,
                                    i0_dtype=SHType.fp32,
                                    i1_dtype=SHType.fp32,
                                    o_dtype=SHType.fp32,
                                    type=BasicArithmetic.ADD)
        kn = add_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        if len(barriers[2]) != 0 or len(barriers[3]) != 0:
            self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        return kn

    def tcm_auto_matmul1(self, tiling_status, addr_list, sbarriers, wbarriers, idx=0):
        base_unit = self.remap_cell.normal_vars[1]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        n = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            n = self.remap_cell.remain_vars[1]
        k = self.remap_cell.head_dim
        wt_addr = self.o_list[1].addr + self.remap_cell.var_list[0] * self.remap_cell.head_dim * self.i_list[0].ele_bytes + \
        idx * base_unit * k * self.i_list[1].ele_bytes
        matmul_kn = TCMAutoMatMulTemplate(m=m, n=n, k=k, wt_addr=wt_addr, o_dtype=SHType.fp32, mm_type=1)
        kn = matmul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        self.set_kn_attrs(kn, self.ka.gen_matmul_1_attrs(True, True))
        return kn

    def tcm_auto_matmul2(self, tiling_status, addr_list, sbarriers, wbarriers, o_dtype: SHType, flag, idx=0):
        base_unit = self.remap_cell.normal_vars[2]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        k = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            k = self.remap_cell.remain_vars[2]
        if flag:
            n = self.remap_cell.head_dim
        else:
            n = int(self.remap_cell.heads[2] * self.remap_cell.head_dim)
        wt_addr = self.o_list[1].addr + self.remap_cell.var_list[0] * self.remap_cell.head_dim * self.i_list[0].ele_bytes*2 + \
        idx * base_unit * n * self.i_list[2].ele_bytes
        matmul_kn = TCMAutoMatMulTemplate(m=m, n=n, k=k, wt_addr=wt_addr, o_dtype=o_dtype, mm_type=2)
        kn = matmul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        self.set_kn_attrs(kn, self.ka.gen_matmul_2_attrs(False))
        return kn

    def load_reorder_k(self, tiling_status, sbarriers, inter_sb, addr_id, loop_no, batch_no):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[1] % self.remap_cell.normal_vars[3]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[1])
        load_k = LoadReorderKTemplate(m=var, k=k, b=self.remap_cell.batch, base_unit=self.remap_cell.normal_vars[3])
        kn = load_k.generate_kn(self.i_list, [], self.remap_cell, loop_no, batch_no)
        self.intra_sync(kn, sbarriers, [])
        self.inter_sync(kn, inter_sb, [], addr_id)
        return kn

    def noc_q(self,
              tiling_status,
              sbarriers,
              wbarriers,
              inter_sb,
              inter_wb,
              addr_id,
              round_no,
              last=False,
              is_gqa = True):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[0] % self.remap_cell.normal_vars[3]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[0]) if last == False else self.remap_cell.head_dim
        noc_q = NocQTemplate(m=var, k=k, b=self.remap_cell.batch)
        kn = noc_q.generate_kn(self.i_list, [], self.remap_cell, round_no, is_gqa)
        self.intra_sync(kn, sbarriers, wbarriers)
        self.inter_sync(kn, inter_sb, inter_wb, addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

    def noc_k(self, tiling_status, addr_list, barriers, addr_id, round_no, k = 0):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[1] % self.remap_cell.normal_vars[3]
        if isinstance(self.remap_cell.head_dim, int):
            k = int(self.remap_cell.head_dim * self.remap_cell.heads[1])
        noc_k = NocKTemplate(m=var, k=k, b=self.remap_cell.batch)
        kn = noc_k.generate_kn(self.i_list, addr_list, self.remap_cell, round_no)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

    def noc_v(self, tiling_status, addr_list, barriers, addr_id, round_no):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[4]
        else:
            var = self.remap_cell.var_list[1] % self.remap_cell.normal_vars[4]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[1])
        noc_v = NocKTemplate(m=var, k=k, b=self.remap_cell.batch)
        kn = noc_v.generate_kn(self.i_list, addr_list, self.remap_cell, round_no)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

    def store_reorder_q(self, tiling_status, sbarriers, wbarriers, inter_wb, loop_no):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[0] % self.remap_cell.normal_vars[3]
        k = self.remap_cell.head_dim
        store_q = StoreReorderQTemplate(m=var, k=k, b=self.remap_cell.batch, base_unit=self.remap_cell.normal_vars[3])
        kn = store_q.generate_kn(self.o_list, [], self.remap_cell, loop_no)
        self.intra_sync(kn, sbarriers, wbarriers)
        self.inter_sync(kn, [], inter_wb, 0)
        return kn

    def store_reorder_k(self, tiling_status, sbarriers, wbarriers, inter_wb, loop_no):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[3]
        else:
            var = self.remap_cell.var_list[1] % self.remap_cell.normal_vars[3]
        k = self.remap_cell.head_dim
        store_k = StoreReorderKTemplate(m=var, k=k, b=self.remap_cell.batch, base_unit=self.remap_cell.normal_vars[3])
        kn = store_k.generate_kn(self.o_list, [], self.remap_cell, loop_no)
        self.intra_sync(kn, sbarriers, wbarriers)
        self.inter_sync(kn, [], inter_wb, 0)
        return kn

    def reorder_v(self, tiling_status, sbarriers, wbarriers, batch_no):
        var = (self.remap_cell.var_list[1] // self.remap_cell.normal_vars[2]) * self.remap_cell.normal_vars[2]
        offset = 0
        base_unit = self.remap_cell.normal_vars[2]
        if tiling_status == SplitMode.REMAIN:
            base_unit = self.remap_cell.remain_vars[2]
            var = (self.remap_cell.var_list[1] % self.remap_cell.normal_vars[2])
            offset = (self.remap_cell.var_list[1] // self.remap_cell.normal_vars[2]) * self.remap_cell.normal_vars[2]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[2])
        reorder_v = ReorderVTemplate(m=var, k=k, b=self.remap_cell.batch, offset=offset, base_unit=base_unit)
        kn = reorder_v.generate_kn([self.i_list[2], self.o_list[1]], [], self.remap_cell, batch_no)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn

    def noc_S_cur(self, tiling_status, addr_list, barriers, addr_id):
        base_unit = self.remap_cell.normal_vars[1]
        m = self.remap_cell.normal_vars[0]
        if tiling_status[0] == SplitMode.REMAIN:
            m = self.remap_cell.remain_vars[0]
        n = base_unit
        if tiling_status[1] == SplitMode.REMAIN:
            n = self.remap_cell.remain_vars[1]
        noc_S_cur = NocSCurTemplate(m=m, n=n, b=self.remap_cell.batch)
        kn = noc_S_cur.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

    def add_noc(self, tiling_status, addr_list, barriers, addr_id, flag):
        m = self.remap_cell.normal_vars[0]
        if tiling_status == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        add_kn = ArithmeticTemplate(m=m,
                                    k=k,
                                    broadcast_mode=BroadcastMode.NOP,
                                    i0_dtype=SHType.fp32,
                                    i1_dtype=SHType.fp32,
                                    o_dtype=SHType.fp32,
                                    type=BasicArithmetic.ADD)
        kn = add_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        return kn

    def load_mask_one_tile(self, tiling_status, addr_list, barriers, addr_id):
        m = self.remap_cell.normal_vars[0]
        if tiling_status == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = (self.remap_cell.remain_vars[1] + 63) // 64 * 64
        load_mask_one_tile_kn = LoadMaskOneTileTemplate(m=m, k=k)
        kn = load_mask_one_tile_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        # self.set_inter_addr_id(kn, addr_id)
        return kn

    def noc_mask(self, tiling_status, addr_list, barriers, addr_id):
        m = self.remap_cell.normal_vars[0]
        if tiling_status == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = (self.remap_cell.remain_vars[1] + 63) // 64 * 64
        noc_m = NocMaskTemplate(m=m, k=k)
        kn = noc_m.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

    def add_noc_mask(self, tiling_status, addr_list, barriers, addr_id, if_broadcast=False):
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        add_mask_kn = ArithmeticTemplate(m=m,
                                         k=k,
                                         broadcast_mode=BroadcastMode.NOP,
                                         i0_dtype=SHType.fp32,
                                         i1_dtype=self.i_list[3].dtype,
                                         o_dtype=SHType.fp32,
                                         type=BasicArithmetic.ADD)
        kn = add_mask_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        return kn

    def mv_feature(self, tiling_status, addr_list, barriers, addr_id):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[0]
        else:
            var = self.remap_cell.remain_vars[0]
        k = int(self.remap_cell.head_dim * self.remap_cell.heads[0])
        mv_fea = MvFeatureTemplate(m=var, k=k, b=self.remap_cell.batch)
        kn = mv_fea.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        self.inter_sync(kn, barriers[2], barriers[3], addr_id)
        self.set_inter_addr_id(kn, addr_id)
        return kn

#--------MLFA--about--------------

    def add_muls(self, tiling_status, addr_list, sbarriers, wbarriers, scalar):
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = self.remap_cell.remain_vars[1]
        add_mul_kn = AddMulsTemplate(m=m, k=k, scalar=scalar)
        kn = add_mul_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, sbarriers, wbarriers)
        return kn
    
    def gen_transpose_v(self, tiling_status, addr_list, barriers, k):
        if tiling_status == SplitMode.NORMAL:
            var = self.remap_cell.normal_vars[1]
        else:
            var = self.remap_cell.remain_vars[1]
        transpose_v_kn = GenTransposeVTemplate(m=var, k=k)
        kn = transpose_v_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        return kn

    def gen_mask_kn(self, tiling_status, addr_list, barriers):
        if tiling_status[0] == SplitMode.NORMAL:
            m = self.remap_cell.normal_vars[0]
        else:
            m = self.remap_cell.remain_vars[0]
        if tiling_status[1] == SplitMode.NORMAL:
            k = self.remap_cell.normal_vars[1]
        else:
            k = (self.remap_cell.remain_vars[1] + 63) // 64 * 64

        mask_kn = GenMaskTemplate(m=m, k=k)
        kn = mask_kn.generate_kn(self.i_list, addr_list, self.remap_cell)
        self.intra_sync(kn, barriers[0], barriers[1])
        return kn


