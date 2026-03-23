import os
import numpy as np
from copy import deepcopy
from AGOPS.config import ENABLE_AGCONFIG

if ENABLE_AGCONFIG:
    from AGConfig_DB500 import CfgType
else:
    from AGOPS.utility._stubs import CfgType

COMMENT_ENABLE = False
if os.getenv('COMMENT_ENABLE') == "1":
    COMMENT_ENABLE = True
COMMON_EVENT_ID = 0


class Event:
    EVENT_ID = COMMON_EVENT_ID

    def __init__(self, name) -> None:
        Event.increase_event_id()
        self.id = Event.get_event_id()
        self.name = name
        self.config = None
        self.sbarrier_list = None
        self.wbarrier_list = None
        self.inter_sbarrier_list = None
        self.inter_wbarrier_list = None
        self.core_id_list = None
        self.sbarrier = None
        self.wbarrier = None
        self.inter_sbarrier = None
        self.inter_wbarrier = None
        self.core_id = None
        self.head_addr_id = None
        self.modify_info = None
        self.instruction = ""
        self.modify_inst = ""

    def get_inst(self, comments_enable=COMMENT_ENABLE):
        inst = []
        if self.modify_inst != "":
            inst.append(self.modify_inst)
        if comments_enable and self.config is not None:
            inst_comments = "/***********************************************************************\n" + \
                            self.config.__str__() + \
                            "\n***********************************************************************/\n"
            inst.append(inst_comments)
        if self.instruction != "":
            inst.append(self.instruction)
        return inst

    def to_bin(self, bin_stream):
        if self.config is not None:
            self.config.to_bin(bin_stream)

    def get_config_word_list(self):
        if self.config is not None:
            return self.config.get_config_word_list()

    def barrier_list2id(self, barrier_list):
        barrier_id = 0
        if barrier_list is None:
            return barrier_id
        for barrier in barrier_list:
            assert 0 <= int(barrier) <= 15
            barrier_id += (1 << barrier)
        return barrier_id

    def core_list2id(self, core_list):
        if not core_list:
            return None
        assert 1 <= len(core_list) <= 4
        core_res = 0
        for core_id in core_list:
            assert 0 <= core_id <= 3
            core_res += (1 << core_id)
        return core_res

    @classmethod
    def set_event_id(cls, event_id):
        cls.EVENT_ID = event_id

    @classmethod
    def increase_event_id(cls):
        cls.EVENT_ID += 1

    @classmethod
    def get_event_id(cls):
        return cls.EVENT_ID


class CommonEvent(Event):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name)
        self.config = Config
        self.sbarrier_list = deepcopy(Kernel.sbarrier)
        self.wbarrier_list = deepcopy(Kernel.wbarrier)
        self.inter_sbarrier_list = Kernel.inter_sbarrier
        self.inter_wbarrier_list = Kernel.inter_wbarrier
        self.core_id_list = Kernel.core_id
        self.sbarrier = self.barrier_list2id(self.sbarrier_list)
        self.wbarrier = self.barrier_list2id(self.wbarrier_list)
        self.inter_sbarrier = self.barrier_list2id(self.inter_sbarrier_list)
        self.inter_wbarrier = self.barrier_list2id(self.inter_wbarrier_list)
        self.core_id = self.core_list2id(self.core_id_list)
        self.head_addr_id = 15 if Kernel.head_addr_id == -1 else Kernel.head_addr_id
        self.modify_info = Kernel.modify_info

    def add_barrier_set(self, sbarrier=15):
        if sbarrier in self.sbarrier_list:
            assert False
        else:
            self.sbarrier_list.append(sbarrier)
            self.sbarrier = self.barrier_list2id(self.sbarrier_list)
            if self.cfg_type in [CfgType.RDMA, CfgType.WDMA, CfgType.TDMA]:
                self.instruction = f"{self.cfg_type.name}_START({hex(self.sbarrier)});\n"
            else:
                self.instruction = f"{self.cfg_type.name}_START({hex(self.sbarrier)},{hex(self.core_id)});\n"
            self.instruction += f"SCALAR_WAIT({hex(self.barrier_list2id([sbarrier]))}, false);\n"


class RDMAEvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.RDMA
        self.instruction = f"RDMA_START({hex(self.sbarrier)});\n"


class WDMAEvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.WDMA
        self.instruction = f"WDMA_START({hex(self.sbarrier)});\n"


class TDMAEvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.TDMA
        self.instruction = f"TDMA_START({hex(self.sbarrier)});\n"


class DLTEvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.DLT
        assert self.core_id is not None
        self.instruction = f"DLT_START({hex(self.sbarrier)},{hex(self.core_id)});\n"


class VECTOREvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.VECTOR
        assert self.core_id is not None
        self.instruction = f"VECTOR_START({hex(self.sbarrier)},{hex(self.core_id)});\n"


class TENSOREvent(CommonEvent):

    def __init__(self, name, Config, Kernel) -> None:
        super().__init__(name, Config, Kernel)
        self.cfg_type = CfgType.TENSOR
        assert self.core_id is not None
        self.instruction = f"TENSOR_START({hex(self.sbarrier)},{hex(self.core_id)});\n"


class CustomEvent(Event):

    def __init__(self, name, Code) -> None:
        super().__init__(name)
        self.custom_code = Code
        self.cfg_type = CfgType.Custom

    def add_code(self, code):
        if not self.custom_code.endswith("\n"):
            self.custom_code += "\n"
        self.custom_code += code

    def get_inst(self):
        inst = []
        inst.append(self.custom_code + "\n")
        return inst


class EventFactory:
    common_event_map = {
        "RDMAConfig": RDMAEvent,
        "WDMAConfig": WDMAEvent,
        "TDMAConfig": TDMAEvent,
        "DLTConfig": DLTEvent,
        "VectorConfig": VECTOREvent,
        "TensorConfig": TENSOREvent,
    }
    custom_event_map = {
        "CustomConfigBlock": CustomEvent,
    }

    @classmethod
    def create_event(cls, Config, Kernel) -> Event:
        Config_type = Config.__class__.__name__
        if Config_type in cls.common_event_map.keys():
            return cls.common_event_map[Config_type](Config.name, Config, Kernel)
        elif Config_type in cls.custom_event_map.keys():
            return cls.custom_event_map[Config_type](Config.name, Config.code)
        else:
            assert False


class EventManager():

    def __init__(self, event_list, cfg_addr=0x0) -> None:
        self.event_list = event_list
        self.cfg_size = None
        self.cfg_addr = cfg_addr
        self.init_event_info()

    def init_event_info(self):
        self.event_type_list = {
            CfgType.RDMA: [],
            CfgType.WDMA: [],
            CfgType.TDMA: [],
            CfgType.DLT: [],
            CfgType.VECTOR: [],
            CfgType.TENSOR: [],
            CfgType.Custom: []
        }
        self.event_cfg_start_point = {
            CfgType.RDMA: None,
            CfgType.WDMA: None,
            CfgType.TDMA: None,
            CfgType.DLT: None,
            CfgType.VECTOR: None,
            CfgType.TENSOR: None,
        }
        cfg_size_16B = 0
        for event in self.event_list:
            self.event_type_list[event.cfg_type].append(event)
            if event.config is not None:
                cfg_size_16B += event.config.get_cfg_size_16B()
        self.cfg_size = cfg_size_16B * 16

    def build(self):
        self.optimize_cfg()
        self.set_config_head()
        self.set_config_head_cut()
        cfg_data = self.gen_cfg_data()
        code = self.gen_code()
        return cfg_data, code

    def set_config_head(self):
        start_offset = self.cfg_addr
        for event_type in self.event_type_list.keys():
            if event_type == CfgType.Custom:
                continue
            for cfg_idx in range(len(self.event_type_list[event_type])):
                cur_event = self.event_type_list[event_type][cfg_idx]
                cur_cfg = cur_event.config
                cur_size = cur_cfg.get_cfg_size_16B()
                if cfg_idx == 0:
                    self.event_cfg_start_point[event_type] = [hex(start_offset), cur_size]
                start_offset += cur_size * 16
                is_last = None
                if cfg_idx + 1 == len(self.event_type_list[event_type]):
                    nxt_size = 0
                    is_last = True
                    try:
                        cur_cfg.set_nxt_addr(0)
                    except:
                        cur_cfg.update_nxt_addr(0)
                else:
                    nxt_size = self.event_type_list[event_type][cfg_idx + 1].config.get_cfg_size_16B()
                    is_last = False
                    try:
                        cur_cfg.set_nxt_addr(start_offset)
                    except:
                        cur_cfg.update_nxt_addr(start_offset)
                try:
                    cur_cfg.set_size_cnt(0)
                    cur_cfg.set_nxt_size(nxt_size)
                    cur_cfg.set_parameter(int(is_last), int(cur_cfg.is_template), int(cur_cfg.index_mode), int(cur_cfg.has_inst))
                    cur_cfg.set_wait_barrier(cur_event.wbarrier)
                    cur_cfg.set_inter_set_barrier(cur_event.inter_sbarrier)
                    cur_cfg.set_inter_wait_barrier(cur_event.inter_wbarrier)
                    cur_cfg.set_head_addr_id(cur_event.head_addr_id)
                except:
                    cur_cfg.update_size_cnt(0)
                    cur_cfg.update_nxt_size(nxt_size)
                    cur_cfg.update_parameter(int(is_last), int(cur_cfg.is_template), int(cur_cfg.index_mode), int(cur_cfg.has_inst))
                    cur_cfg.update_wait_barrier(cur_event.wbarrier)
                    cur_cfg.update_inter_set_barrier(cur_event.inter_sbarrier)
                    cur_cfg.update_inter_wait_barrier(cur_event.inter_wbarrier)
                    cur_cfg.update_head_addr_id(cur_event.head_addr_id)
            pass
        pass

    def set_config_head_cut(self):
        size_cnt, last_size, cur_size = 0, 0, 0
        for event_type in self.event_type_list:
            if event_type == CfgType.Custom:
                continue
            for cfg_idx in reversed(range(len(self.event_type_list[event_type]))):
                if cfg_idx == len(self.event_type_list[event_type]) - 1:
                    last_size = self.event_type_list[event_type][cfg_idx].config.get_cfg_size_16B()
                    size_cnt = 0
                    continue

                cur_cfg = self.event_type_list[event_type][cfg_idx].config
                cur_size = cur_cfg.get_cfg_size_16B()
                if size_cnt >= 255 or cur_size != last_size:
                    cur_cfg.update_size_cnt(size_cnt)
                    size_cnt = 0
                else:
                    cur_cfg.update_size_cnt(size_cnt)
                    size_cnt += 1
                last_size = cur_size

    def gen_cfg_data(self):
        cfg_data_list = []
        for event_type in self.event_type_list:
            for idx, event in enumerate(self.event_type_list[event_type]):
                if event.config is not None:
                    config_word_head, config_word_body = event.get_config_word_list()
                    cfg_data_list += config_word_head + config_word_body
        cfg_data = np.array(cfg_data_list, dtype=np.uint32).view(dtype=np.int8)
        return cfg_data

    def gen_code(self):
        code_list = []
        event_start_flag = []
        for event in self.event_list:
            if event.cfg_type in self.event_cfg_start_point and event.cfg_type not in event_start_flag and self.event_cfg_start_point[
                    event.cfg_type] is not None:
                code_list.append(f"while(GET_NXT_EN(" + str(event.cfg_type.name) + ")==1){}" + "SET_NXT_CFG(" + str(event.cfg_type.name) + "," +
                                 str(self.event_cfg_start_point[event.cfg_type][0]) + "," + str(self.event_cfg_start_point[event.cfg_type][1]) +
                                 ");\n")
                event_start_flag.append(event.cfg_type)
            code_list.extend(event.get_inst())
        code = "".join(code_list)
        return code

    def optimize_cfg(self):
        for event_type in self.event_type_list:
            if event_type == CfgType.Custom:
                continue
            for idx, event in enumerate(self.event_type_list[event_type]):
                cur_cfg = event.config
                config_word_head, config_word_body = event.get_config_word_list()
                config_word_4B = np.array(config_word_head + config_word_body, dtype=np.uint32)
                config_word_2B = config_word_4B.view(dtype=np.uint16)
                if idx == 0:
                    if cur_cfg.has_inst:
                        array_stream_4B = config_word_4B[4:-cur_cfg.inst_len * 4]
                        array_stream_2B = config_word_2B[8:-cur_cfg.inst_len * 8]
                    else:
                        array_stream_4B = config_word_4B[4:]
                        array_stream_2B = config_word_2B[8:]
                    skip_idx = []
                    if cur_cfg.is_template:
                        skip_idx.append(idx)
                else:
                    if cur_cfg.has_inst:
                        cur_array_stream_4B = config_word_4B[4:-cur_cfg.inst_len * 4]
                        cur_array_stream_2B = config_word_2B[8:-cur_cfg.inst_len * 8]
                        inst_value = config_word_4B[-cur_cfg.inst_len * 4:].tolist()
                    else:
                        cur_array_stream_4B = config_word_4B[4:]
                        cur_array_stream_2B = config_word_2B[8:]
                    if not cur_cfg.is_template and idx not in skip_idx and idx - 1 not in skip_idx:
                        index_cfg_4B = self.__gen_index_cfg_4B(array_stream_4B, cur_array_stream_4B)
                        index_cfg_2B = self.__gen_index_cfg_2B(array_stream_2B, cur_array_stream_2B)
                        if index_cfg_4B is not None or index_cfg_2B is not None:
                            if index_cfg_2B is None:
                                index_mode = 0b10
                                index_value, data_16B, data_16B_nums = index_cfg_4B
                            elif index_cfg_4B is None:
                                index_mode = 0b01
                                index_value, data_16B, data_16B_nums = index_cfg_2B
                            else:
                                if index_cfg_4B[2] <= index_cfg_2B[2]:
                                    index_mode = 0b10
                                    index_value, data_16B, data_16B_nums = index_cfg_4B
                                else:
                                    index_mode = 0b01
                                    index_value, data_16B, data_16B_nums = index_cfg_2B

                            cur_cfg.index_mode = index_mode
                            cur_cfg.size_16B = data_16B_nums + 1
                            if cur_cfg.has_inst:
                                data_16B.extend(inst_value)
                                cur_cfg.size_16B += cur_cfg.inst_len
                            cur_cfg.update_cur_size(cur_cfg.size_16B)
                            cur_cfg.index_value_cnt = len(index_value)
                            cur_cfg.index_value_data = data_16B
                    else:
                        skip_idx.append(idx + 1)
                    array_stream_4B = cur_array_stream_4B
                    array_stream_2B = cur_array_stream_2B

    def __gen_index_cfg_4B(self, array_stream, cur_array_stream):
        index_value = []
        max_len = max(len(array_stream), len(cur_array_stream))

        for i in range(max_len):
            if i >= len(cur_array_stream):
                index_value.append([i * 4, 0x0])
            elif i >= len(array_stream):
                index_value.append([i * 4, cur_array_stream[i]])
            elif cur_array_stream[i] != array_stream[i]:
                index_value.append([i * 4, cur_array_stream[i]])
        if len(index_value) == 0:
            index_value.append([0, cur_array_stream[0]])

        data_16B_nums = int(np.ceil(len(index_value) / 3))
        if data_16B_nums < (len(cur_array_stream) // 4):
            data_16B = []
            for j in range(data_16B_nums):
                tmp_data_16B = [[0xff, 0xff, 0xff, 0xff], 0x0, 0x0, 0x0]
                for k in range(3):
                    if (j * 3 + k) >= len(index_value):
                        break
                    index, value = index_value[j * 3 + k]
                    tmp_data_16B[k + 1] = int(value)
                    tmp_data_16B[0][k] &= int(index)
                tmp_data_16B[0] = sum([n << m * 8 for m, n in enumerate(tmp_data_16B[0])])
                data_16B.extend(tmp_data_16B)
            return index_value, data_16B, data_16B_nums
        return None

    def __gen_index_cfg_2B(self, array_stream, cur_array_stream):
        index_value = []
        max_len = max(len(array_stream), len(cur_array_stream))
        for i in range(max_len):
            if i >= len(cur_array_stream):
                index_value.append([i * 2, 0x0])
            elif i >= len(array_stream):
                index_value.append([i * 2, cur_array_stream[i]])
            elif cur_array_stream[i] != array_stream[i]:
                index_value.append([i * 2, cur_array_stream[i]])
        if len(index_value) == 0:
            index_value.append([0, cur_array_stream[0]])

        data_16B_nums = int(np.ceil(len(index_value) / 5))
        if data_16B_nums < (len(cur_array_stream) // 8):
            data_16B = []
            for j in range(data_16B_nums):
                data_16B_ = [0x0, 0x0, 0x0, 0x0]
                tmp_data_16B = [[0xff, 0xff, 0xff, 0xff, 0xff, 0xff], 0x0, 0x0, 0x0, 0x0, 0x0]
                for k in range(5):
                    if (j * 5 + k) >= len(index_value):
                        break
                    index, value = index_value[j * 5 + k]
                    tmp_data_16B[k + 1] = int(value)
                    tmp_data_16B[0][k] &= int(index)
                data_16B_[0] = sum([n << m * 8 for m, n in enumerate(tmp_data_16B[0][:4])])
                data_16B_[1] = sum([n << m * 8 for m, n in enumerate(tmp_data_16B[0][4:])])
                data_16B_[1] += tmp_data_16B[1] << 16
                data_16B_[2] = sum([n << m * 16 for m, n in enumerate(tmp_data_16B[2:4])])
                data_16B_[3] = sum([n << m * 16 for m, n in enumerate(tmp_data_16B[4:])])
                data_16B.extend(data_16B_)

            return index_value, data_16B, data_16B_nums
        return None
