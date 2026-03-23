import numpy as np
from abc import abstractmethod
from AGOPS.utility.task.event import Event, EventFactory, EventManager
from typing import List

COMMON_BLOCK_ID = 0
COMMON_CFG_ADDR = 0x0


class Block:
    BLOCK_ID = COMMON_BLOCK_ID
    CFG_ADDR = COMMON_CFG_ADDR

    def __init__(self) -> None:
        Block.increase_block_id()
        self.id = Block.get_block_id()
        self.name = "Block" + str(self.id)
        self.parent_block: Block = None
        self.son_block: List[Block] = None

    @classmethod
    def restore_setting(cls, block_id: int = COMMON_BLOCK_ID, cfg_addr: int = COMMON_CFG_ADDR):
        cls.BLOCK_ID = block_id
        cls.CFG_ADDR = cfg_addr

    @classmethod
    def set_cfg_addr(cls, cfg_addr: int):
        cls.CFG_ADDR = cfg_addr

    @classmethod
    def increase_cfg_addr(cls, cfg_len: int):
        cls.CFG_ADDR += cfg_len

    @classmethod
    def get_cfg_addr(cls):
        return cls.CFG_ADDR

    @classmethod
    def set_block_id(cls, block_id):
        cls.BLOCK_ID = block_id

    @classmethod
    def increase_block_id(cls):
        cls.BLOCK_ID += 1

    @classmethod
    def get_block_id(cls):
        return cls.BLOCK_ID

    def set_son_block(self, block):
        if self.son_block is not None:
            self.son_block.append(block)
        else:
            self.son_block = [block]

    def set_parent_block(self, block):
        self.parent_block = block


class CFGBlock(Block):

    def __init__(self) -> None:
        super().__init__()
        self.kernels: List[object] = []
        self.events: List[Event] = []

    def __add_kernel(self, kernel):
        if type(kernel) == str:
            if self.kernels:
                if self.kernels[-1].__class__.__name__ == "CustomKernelBlock":
                    self.kernels[-1].add_code(kernel)
                    self.events[-1].add_code(kernel)
                else:
                    common_kernel = CustomKernelBlock(kernel)
                    self.__add_kernel(common_kernel)
            else:
                common_kernel = CustomKernelBlock(kernel)
                self.__add_kernel(common_kernel)
        else:
            config = kernel.lowering()
            config[0].name = kernel.name
            event = EventFactory.create_event(config[0], kernel)
            self.kernels.append(kernel)
            self.events.append(event)

    def add_kernel(self, kernel):
        if isinstance(kernel, List):
            for cur_kernel in kernel:
                self.__add_kernel(cur_kernel)
        else:
            self.__add_kernel(kernel)

    def build(self):
        event_mgr = EventManager(self.events, Block.get_cfg_addr())
        block_cfg_data, block_code = event_mgr.build()
        Block.increase_cfg_addr(len(block_cfg_data))
        return block_cfg_data, block_code


class ExtendBlock(Block):

    def __init__(self) -> None:
        super().__init__()
        self.cfg_data: List[np.ndarray] = []
        self.code: List[str] = []
        self.task_in = False

    def add_block_data(self, cfg_data, code):
        self.cfg_data.append(cfg_data)
        self.code.append(code)

    @abstractmethod
    def build(self):
        pass


class FLOWBlock(ExtendBlock):

    def __init__(self, extend_type: str, condition: str, gen_modify: bool = True) -> None:
        super().__init__()
        self.extend_type: str = extend_type
        self.condition: str = condition
        self.gen_modify = gen_modify
        self.modify_inst = None

    def add_modify_inst(self, modify_inst):
        assert isinstance(modify_inst, list)
        if modify_inst:
            self.modify_inst = "\n".join(modify_inst)

    def build(self):
        self.__build_extend_inst()
        self.__build_modiy_inst()
        block_cfg_data = np.concatenate(self.cfg_data)
        block_code = "".join(self.code)
        return block_cfg_data, block_code

    def __build_extend_inst(self):
        if self.condition:
            for_inst_head = "{} ({}){{\n".format(self.extend_type, self.condition)
        else:
            for_inst_head = "{} {{\n".format(self.extend_type, self.condition)
        self.code.insert(0, for_inst_head)
        for_inst_tail = "}\n"
        self.code.append(for_inst_tail)

    def __build_modiy_inst(self):
        if self.modify_inst is not None:
            self.code.insert(0, self.modify_inst)


class LISTBlock(ExtendBlock):

    def build(self):
        block_cfg_data = np.concatenate(self.cfg_data)
        block_code = "".join(self.code)
        return block_cfg_data, block_code


class CustomKernelBlock():

    def __init__(self, code: str) -> None:
        self.name = 'custom_inst'
        self.sbarrier: List[int] = []
        self.wbarrier: List[int] = []
        self.head_addr_id: int = 0
        self.inter_sbarrier: List[int] = []
        self.inter_wbarrier: List[int] = []
        self.core_id: List[int] = []
        self.code = code

    def add_code(self, code):
        if not self.code.endswith("\n"):
            self.code += "\n"
        self.code += code

    def lowering(self):
        self.config = CustomConfigBlock(self.name, self.code)
        return [self.config]

    def set_sbarrier(self, barrier: List[int]):
        self.sbarrier = barrier

    def set_wbarrier(self, barrier: List[int]):
        self.wbarrier = barrier

    def set_inter_sbarrier(self, barrier: List[int]):
        self.inter_sbarrier = barrier

    def set_inter_wbarrier(self, barrier: List[int]):
        self.inter_wbarrier = barrier


class CustomConfigBlock():

    def __init__(self, name: str, code: str):
        self.name = name
        self.code = code
