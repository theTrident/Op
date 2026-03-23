from abc import abstractmethod
import numpy as np
from typing import List

from AGOPS.utility import (SHTensor, ConfigRegs, Expr, BracketExpr, DLTConfig, RDMAConfig, WDMAConfig, TDMAConfig, BufferType, L2, ConfigRegister,
                           NodeType)
from sympy import simplify


class SHKernel(object):

    def __init__(self, name: str) -> None:
        # data info and space info.
        self.tensor_in_list: List[SHTensor] = None
        self.tensor_out_list: List[SHTensor] = None
        self.attrs: dict = None
        # sync info
        self.sbarrier: List[int] = []
        self.wbarrier: List[int] = []
        self.head_addr_id: int = 0
        self.inter_sbarrier: List[int] = []
        self.inter_wbarrier: List[int] = []
        # kernel name
        self.name = name
        # the kind of node type.
        self.kind: NodeType = NodeType.NoType
        # is dynamic kernel
        self.template_flag = False
        # execute at which unit
        # self.classification: Unit = None
        # set core engine enable id
        self.core_id: List[int] = []
        self.modify_info: dict = {}
        self.tile_id = 0
        self.strategy = ''

    # def set_classification(self, classification:Unit):
    #     self.classification = classification

    def set_sbarrier(self, barrier: List[int]):
        """Set instruction sync barrier, The range is [0, 15]."""
        # self.__check_barrier(barrier)
        self.sbarrier = barrier

    def set_wbarrier(self, barrier: List[int]):
        """Set wait sync barrier, The range is [0, 15]."""
        # self.__check_barrier(barrier)
        self.wbarrier = barrier

    def set_inter_sbarrier(self, barrier: List[int]):
        """Set tile sync barrier, The range is [0, 15]."""
        self.inter_sbarrier = barrier

    def set_inter_wbarrier(self, barrier: List[int]):
        """Set wait sync barrier, The range is [0, 15]."""
        self.inter_wbarrier = barrier

    def __check_barrier(self, barrier: List[int]):
        for b in barrier:
            assert b > -1, f'barrier must > 0!, got: {b}'
            assert b < 16, f'barrier must < 16!, got: {b}'

    def set_core_id(self, ids: List[int]):
        """Set core engine enable id, The range is [0, 3]."""
        self.core_id = ids

    def set_head_addr_id(self, head_addr_id: int):
        """Set tile addr id cfg head, The range is [0, 15]."""
        self.head_addr_id = head_addr_id

    def set_modify_data(self, modify_data: dict):
        """Set modify data and check modify value."""
        for regs, value in modify_data.items():
            if isinstance(regs, ConfigRegister):
                try:
                    value = simplify(value)
                except:
                    pass
                if isinstance(value, int):
                    assert False, f"Please check modify-regs {regs}"
                modify_data[regs] = value
            elif regs not in ['OP0LEN', 'PARAM']:
                del modify_data[regs]
        self.modify_data = modify_data

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs={}):
        """ Initialize a class of Kernel. every subclass of Kernel need check the parameter is true.
            After Initialize will make arguments as member variable of base class of Kernel.
        """
        for tensor in tensor_in_list + tensor_out_list:
            tensor.shape = tuple([int(dim) if isinstance(dim, np.integer) else dim for dim in tensor.shape])
        self.tensor_in_list = tensor_in_list
        self.tensor_out_list = tensor_out_list
        self.attrs = attrs
        self.process()
        self.parameter_check()
        # self._log_tensors()

    def _log_tensors(self):
        import os
        LOG_FILE = os.path.join(os.getcwd(), "kernels.log")
        with open(LOG_FILE, "a") as f:
            f.write(f"[Kernel] {self.name}\n")
            for i, t in enumerate(self.tensor_in_list):
                f.write(f"  In[{i}]  name={t.name}  shape={t.shape}  strides={t.strides}\n")
            for i, t in enumerate(self.tensor_out_list):
                f.write(f"  Out[{i}] name={t.name}  shape={t.shape}  strides={t.strides}\n")
            f.write("\n")

    @abstractmethod
    def process(self):
        ...

    @abstractmethod
    def lowering(self) -> list:
        """Every subclass of Kernel need implementation. This interface make final Cfg according to the user's 
           arguments.
        """
        ...

    @abstractmethod
    def parameter_check(self):
        """Parameter check, Check that the user's input meets the current Kernel's limits. """
        ...

    def __str__(self):
        s = '\n'
        s += f"name: {self.name} \n"
        s += f"sbarrier: {self.sbarrier}\n"
        s += f"wbarrier: {self.wbarrier}\n"
        s += f"inter_sbarrier: {self.inter_sbarrier}\n"
        s += f"inter_wbarrier: {self.inter_wbarrier}\n"
        s += f"in tensors: ["
        for t in self.tensor_in_list:
            s += f"<{t}>, "
        s += "]\n"
        s += f"out tensors: ["
        for t in self.tensor_out_list:
            s += f"<{t}>, "
        s += "]\n"
        s += f"attr: {self.attrs}"
        return s


class DMAKernel(SHKernel):
    # yapf: disable
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.dma_cfg    : DLTConfig  = None                             # dma or dlt cfg which being used
        self.cfg_regs   : ConfigRegs = None                             # specific register info
        self.ele_bytes  : int        = 1                                # The byte width of each element
        self.ishape     : tuple      = None                             # input[0] and output[0] shape
        self.oshape     : tuple      = None
        self.src_loc    : BufferType = BufferType.TCM                   # input and output location
        self.dst_loc    : BufferType = BufferType.TCM
        self.istride    : List       = None                             # input and output strides
        self.ostride    : List       = None
        self.src_addr   : int        = 0                                # source and destination address
        self.dst_addr   : int        = 0
        self.src_len    : int        = 0                                # size of data
        self.dst_len    : int        = 0

    def process(self):
        self.ele_bytes = self.tensor_in_list[0].ele_bytes
        self.ishape    = self.tensor_in_list[0].shape
        self.oshape    = self.tensor_out_list[0].shape
        self.src_loc   = self.tensor_in_list[0].loc
        self.dst_loc   = self.tensor_out_list[0].loc
        self.icore_map = self.tensor_in_list[0].core_map
        self.ocore_map = self.tensor_out_list[0].core_map

    def set_axi_burst_mode(self, mode=1):
        self.dma_cfg.set_axi_burst_mode(mode)
        return self.dma_cfg

    def set_strides(self):
        def rebuild_strides(ori_strides, reg_list):
            if ori_strides is not None:
                is_dynmc = False
                new_strides = [[], []]
                for j in range(len(ori_strides)):
                    for i in range(len(ori_strides[j])):
                        if isinstance(ori_strides[j][i], Expr):
                            is_dynmc = True
                            new_strides[j].append((1, 0)[j])
                            self.modify_info[reg_list[j]
                                             [i]] = ori_strides[j][i]
                        else:
                            new_strides[j].append(ori_strides[j][i])
                # if not is_dynmc and 'gather' not in self.kn_type:
                # new_strides = RemapCell(
                #     self.ele_bytes).check_strides(ori_strides)
                return new_strides
            else:
                return None

        src_list = [
            [
                self.cfg_regs.src_len0, self.cfg_regs.src_len1,
                self.cfg_regs.src_len2, self.cfg_regs.src_len3
            ],
            [
                self.cfg_regs.src_str0, self.cfg_regs.src_str1,
                self.cfg_regs.src_str2, self.cfg_regs.src_str3
            ],
        ]
        self.istride = rebuild_strides(self.tensor_in_list[0].strides, src_list)

        dst_list = [
            [
                self.cfg_regs.dst_len0, self.cfg_regs.dst_len1,
                self.cfg_regs.dst_len2, self.cfg_regs.dst_len3
            ],
            [
                self.cfg_regs.dst_str0, self.cfg_regs.dst_str1,
                self.cfg_regs.dst_str2, self.cfg_regs.dst_str3
            ],
        ]
        self.ostride = rebuild_strides(self.tensor_out_list[0].strides, dst_list)

        if self.istride is not None:
            self.dma_cfg.set_src_remap(1)
            self.dma_cfg.set_src_len([int(x) for x in self.istride[0]])
            self.dma_cfg.set_src_str([int(x) for x in self.istride[1]])
        if self.ostride is not None:
            self.dma_cfg.set_dst_remap(1)
            self.dma_cfg.set_dst_len([int(x) for x in self.ostride[0]])
            self.dma_cfg.set_dst_str([int(x) for x in self.ostride[1]])
        return self.dma_cfg

    def set_addr(self, src_units, dst_units):
        def recount_addr(cfg, addr, offset, units):
            if isinstance(addr, Expr):
                self.modify_info[cfg] = BracketExpr(addr + offset) // units
                return 0
            else:
                assert (addr + offset) % units == 0
                return (addr + offset) // units

        if self.icore_map:
            src_offset = L2.L2_SIZE * min(self.icore_map.tile_id_list)
        else:
            src_offset = 0

        if self.ocore_map:
            dst_offset = L2.L2_SIZE * min(self.ocore_map.tile_id_list)
        else:
            dst_offset = 0

        if isinstance(self.dma_cfg, RDMAConfig):
            self.src_addr = recount_addr(self.cfg_regs.src_address, self.tensor_in_list[0].addr, 0, src_units)
            self.dst_addr = recount_addr(self.cfg_regs.dst_address, self.tensor_out_list[0].addr, dst_offset, dst_units)
        elif isinstance(self.dma_cfg, WDMAConfig):
            self.src_addr = recount_addr(self.cfg_regs.src_address, self.tensor_in_list[0].addr, src_offset, src_units)
            self.dst_addr = recount_addr(self.cfg_regs.dst_address, self.tensor_out_list[0].addr, 0, dst_units)
        elif isinstance(self.dma_cfg, TDMAConfig):
            self.src_addr = recount_addr(self.cfg_regs.src_address, self.tensor_in_list[0].addr, src_offset, src_units)
            self.dst_addr = recount_addr(self.cfg_regs.dst_address, self.tensor_out_list[0].addr, dst_offset, dst_units)
        elif isinstance(self.dma_cfg, DLTConfig):
            self.src_addr = recount_addr(self.cfg_regs.src_address, self.tensor_in_list[0].addr, 0, src_units)
            self.dst_addr = recount_addr(self.cfg_regs.dst_address, self.tensor_out_list[0].addr, 0, dst_units)
        else:
            assert False, f'{self.dma_cfg} Wrong config type!'

        self.dma_cfg.set_address(int(self.src_addr), int(self.dst_addr))
        return self.dma_cfg

    def set_length(self, src_units, dst_units):
        """ (data size // units) = length of transmit """

        def recount_length(tensor, cfg, units):
            length = (tensor.size + (units-1)) // units
            if tensor.is_dynamic_shape():
                return length, 0, True
            else:
                # assert tensor.size % units == 0, f"{tensor}{tensor.size}" # pad depad maybe not units align
                return length, length, False

        size_dynmc = False
        self.src_len, src, size_dynmc = recount_length(self.tensor_in_list[0], self.cfg_regs.src_length, src_units)
        self.dst_len, dst, size_dynmc = recount_length(self.tensor_out_list[0], self.cfg_regs.dst_length, dst_units)

        if self.tensor_in_list[0].is_dynamic_shape():
            self.modify_info[self.cfg_regs.src_length] = self.src_len
        if str(self.src_len) == str(self.dst_len) and (isinstance(self.dma_cfg, RDMAConfig) or isinstance(self.dma_cfg, WDMAConfig)):
            self.dma_cfg.set_dst_length_equ(1)
        else:
            if self.tensor_out_list[0].is_dynamic_shape():
                self.modify_info[self.cfg_regs.dst_length] = self.dst_len
        self.dma_cfg.set_length(int(src), int(dst))
        return self.dma_cfg

    def set_src_addr_generator(self, addr_generator=None):
        if addr_generator is not None:
            self.dma_cfg.set_src_base_en(1)
            self.dma_cfg.set_src_base_id(addr_generator.id)
        else:
            pass
        return self.dma_cfg

    def set_dst_addr_generator(self, addr_generator=None):
        if addr_generator is not None:
            self.dma_cfg.set_dst_base_en(1)
            self.dma_cfg.set_dst_base_id(addr_generator.id)
        else:
            pass
        return self.dma_cfg
