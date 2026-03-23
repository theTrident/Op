from copy import deepcopy
import numpy as np
from abc import abstractmethod
# from DB500_NNRT.utility.execution.config import ConfigRegister
from AGOPS.utility.task.func import list2mask
# from DB500_NNRT.utility.execution.config import CfgType
from AGOPS.utility.task.expression import simplify
from AGOPS.config import ENABLE_AGCONFIG

if ENABLE_AGCONFIG:
    from AGConfig_DB500 import ConfigRegister, CfgType
    from AGConfig_DB500.codegen import get_modify_idx, get_modify_offset, get_modify_bits
else:
    from AGOPS.utility._stubs import ConfigRegister, CfgType, get_modify_idx, get_modify_offset, get_modify_bits

# setting
Register_Len = {CfgType.RDMA: 128, CfgType.WDMA: 128, CfgType.TDMA: 64, CfgType.VECTOR: 128, CfgType.TENSOR: 128, CfgType.DLT: 64}
Register_DetachRegion = {CfgType.RDMA: 24, CfgType.WDMA: 24, CfgType.TDMA: 24, CfgType.VECTOR: 24, CfgType.TENSOR: 24, CfgType.DLT: 24}
Register_ShareRegion = {
    CfgType.RDMA: Register_Len[CfgType.RDMA] - Register_DetachRegion[CfgType.RDMA],
    CfgType.WDMA: Register_Len[CfgType.WDMA] - Register_DetachRegion[CfgType.WDMA],
    CfgType.TDMA: Register_Len[CfgType.TDMA] - Register_DetachRegion[CfgType.TDMA],
    CfgType.VECTOR: Register_Len[CfgType.VECTOR] - Register_DetachRegion[CfgType.VECTOR],
    CfgType.TENSOR: Register_Len[CfgType.TENSOR] - Register_DetachRegion[CfgType.TENSOR],
    CfgType.DLT: Register_Len[CfgType.DLT] - Register_DetachRegion[CfgType.DLT],
}
# register info
Register_Info = {CfgType.RDMA: None, CfgType.WDMA: None, CfgType.TDMA: None, CfgType.VECTOR: None, CfgType.TENSOR: None, CfgType.DLT: None}
Register_Inst_Info = {CfgType.RDMA: None, CfgType.WDMA: None, CfgType.TDMA: None, CfgType.VECTOR: None, CfgType.TENSOR: None, CfgType.DLT: None}


def restore_register(cfg_type=None):
    if cfg_type is None:
        for cfg_type in Register_Info.keys():
            Register_Info[cfg_type] = {reg_id: None for reg_id in range(Register_Len[cfg_type])}
    else:
        assert cfg_type in Register_Info
        Register_Info[cfg_type] = {reg_id: None for reg_id in range(Register_Len[cfg_type])}


def restore_share_register(cfg_type=None):
    if cfg_type is None:
        for cfg_type in Register_Info.keys():
            assert len(Register_Info[cfg_type]) == Register_Len[cfg_type]
            for reg_id in Register_Info[cfg_type].keys():
                if reg_id < Register_ShareRegion[cfg_type]:
                    Register_Info[cfg_type][reg_id] = None
    else:
        assert len(Register_Info[cfg_type]) == Register_Len[cfg_type]
        for reg_id in Register_Info[cfg_type].keys():
            if reg_id < Register_ShareRegion[cfg_type]:
                Register_Info[cfg_type][reg_id] = None


def restore_detach_register(cfg_type=None):
    if cfg_type is None:
        for cfg_type in Register_Info.keys():
            assert len(Register_Info[cfg_type]) == Register_Len[cfg_type]
            for reg_id in Register_Info[cfg_type].keys():
                if reg_id >= Register_ShareRegion[cfg_type]:
                    Register_Info[cfg_type][reg_id] = None
    else:
        assert len(Register_Info[cfg_type]) == Register_Len[cfg_type]
        for reg_id in Register_Info[cfg_type].keys():
            if reg_id >= Register_ShareRegion[cfg_type]:
                Register_Info[cfg_type][reg_id] = None


class ReuseStrategy():

    @abstractmethod
    def __init__(self):
        ...

    @abstractmethod
    def set_info(self, cfg_type, parse_data, level):
        ...

    @abstractmethod
    def del_info(self, level):
        ...

    @abstractmethod
    def gen_modify_inst(self, cfg_type, share_dict, new_info_list, modify_comment, vector_modify_code):
        ...

    @abstractmethod
    def fit_ref_info(self, cfg_type, ref_info, modify_data, level):
        ...

    def get_ref_info(self, cfg_type):
        assert cfg_type in Register_Info
        if Register_Info[cfg_type] is None:
            restore_register(cfg_type)
        ref_info = Register_Info[cfg_type]
        return ref_info

    def set_ref_info(self, cfg_type, ref_info):
        assert cfg_type in Register_Info and len(ref_info) == Register_Len[cfg_type]
        Register_Info[cfg_type] = ref_info


class DynaTreeStrategy(ReuseStrategy):

    def __init__(self):
        restore_register()

    def set_info(self, cfg_type, parse_data, level):
        modify_data, modify_comment, vector_modify_code = parse_data
        ref_info = self.get_ref_info(cfg_type)
        ref_info_copy, share_dict, new_info_list = self.fit_ref_info(cfg_type, ref_info, modify_data, level)
        self.set_ref_info(cfg_type, ref_info_copy)
        reg_inst, reg_mask, barrier_set = self.gen_modify_inst(cfg_type, share_dict, new_info_list, modify_comment, vector_modify_code)
        return reg_inst, reg_mask, barrier_set

    def del_info(self, level):
        for cfg_type, reg_info in Register_Info.items():
            share_len = Register_ShareRegion[cfg_type]
            for reg_id, reg_val in reg_info.items():
                if reg_id < share_len and isinstance(reg_val, list) and reg_val[-1] == level:
                    Register_Info[cfg_type][reg_id] = "space"

    def fit_ref_info(self, cfg_type, ref_info, modify_data, level):
        # modify_data {modify_idx: [modify_val, modify_en]}
        # ref_info    {reg_id: [modify_idx, modify_val, level]}
        # share_dict  {modify_idx, reg_id}
        # process_idx_list [modify_idx]
        # new_info_list [reg_id, modify_idx, [modify_val, modify_en]

        ref_info_copy = deepcopy(ref_info)
        share_len = Register_ShareRegion[cfg_type]
        detach_len = Register_DetachRegion[cfg_type]

        share_dict, process_idx_list = {}, []
        for reg_id, reg_val in ref_info_copy.items():
            if reg_val not in [None, 'space'] and reg_id < share_len:
                modify_idx, modify_val, _ = reg_val
                if modify_idx in modify_data and modify_val == modify_data[modify_idx][0]:
                    share_dict[modify_idx] = reg_id
        for modify_idx in modify_data.keys():
            if modify_idx not in share_dict:
                process_idx_list.append(modify_idx)
        new_info_list = []
        for reg_id, reg_val in ref_info_copy.items():
            if len(process_idx_list) > 0:
                if reg_id < share_len and reg_val is None:
                    cur_modify_idx = process_idx_list.pop(0)
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], level]
                    new_info_list.append([reg_id, cur_modify_idx, modify_data[cur_modify_idx]])
        if len(process_idx_list) > 0:
            assert len(process_idx_list) <= detach_len
            start_id = None
            for reg_id, reg_val in ref_info_copy.items():
                if reg_id >= share_len and ref_info_copy[reg_id] is not None:
                    if "end" in ref_info_copy[reg_id][-1]:
                        start_id = reg_id
                    ref_info_copy[reg_id] = None
            start_id = share_len if start_id in [None, Register_Len[cfg_type] - 1] else start_id + 1
            for idx, cur_modify_idx in enumerate(process_idx_list):
                reg_id = (start_id % share_len) + share_len
                if idx == len(process_idx_list) - 1:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], "end"]
                elif idx == 0:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], "start"]
                else:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], 'middle']
                new_info_list.append([reg_id, cur_modify_idx, modify_data[cur_modify_idx]])
                start_id = share_len if start_id == Register_Len[cfg_type] - 1 else start_id + 1
        return ref_info_copy, share_dict, new_info_list

    def gen_modify_inst(self, cfg_type, share_dict, new_info_list, modify_comment, vector_modify_code):
        reg_mask = 0
        for modify_idx, reg_id in share_dict.items():
            reg_mask += (1 << reg_id)
        for nouse_info in new_info_list:
            reg_mask += (1 << nouse_info[0])
        inst_list = [modify_comment]
        barrier_set = False
        for cur_nouse_info in new_info_list:
            cur_inst = f"SET_MODIFY_DATA({cfg_type.name},{hex(cur_nouse_info[0]*4)},{hex(cur_nouse_info[1])}," + \
                f"{cur_nouse_info[2][0]},{bin(cur_nouse_info[2][1])});\n"
            if cur_nouse_info[0] == Register_Len[cfg_type] - 1:
                barrier_set = True
            inst_list.append(cur_inst)
        inst_list += vector_modify_code
        reg_inst = "".join(inst_list).replace("&0b1111111111111111)", "&0xFFFF)")
        return reg_inst, reg_mask, barrier_set


class LinearStrategy(ReuseStrategy):

    def __init__(self):
        restore_register(CfgType.RDMA)
        restore_register(CfgType.TDMA)
        restore_register(CfgType.WDMA)
        restore_register(CfgType.VECTOR)
        restore_register(CfgType.TENSOR)

    def set_info(self, cfg_type, parse_data, level):
        modify_data, modify_comment, vector_modify_code = parse_data
        ref_info = self.get_ref_info(cfg_type)
        if cfg_type in [CfgType.RDMA, CfgType.TDMA, CfgType.WDMA, CfgType.VECTOR, CfgType.TENSOR]:
            ref_info_copy, share_dict, new_info_list = self.fit_ref_info(cfg_type, ref_info, modify_data, level)
        else:
            ref_info_copy, share_dict, new_info_list = self.fit_share_ref_info(cfg_type, ref_info, modify_data, level)
        self.set_ref_info(cfg_type, ref_info_copy)
        reg_inst, reg_mask, barrier_set = self.gen_modify_inst(cfg_type, share_dict, new_info_list, modify_comment, vector_modify_code)
        return reg_inst, reg_mask, barrier_set

    def del_info(self, level):
        for cfg_type, reg_info in Register_Info.items():
            if cfg_type in [CfgType.RDMA, CfgType.TDMA, CfgType.WDMA, CfgType.VECTOR, CfgType.TENSOR]:
                share_len = Register_ShareRegion[cfg_type]
                for reg_id, reg_val in reg_info.items():
                    if reg_id < share_len and isinstance(reg_val, list) and reg_val[-1] == level:
                        Register_Info[cfg_type][reg_id] = "space"

    def fit_ref_info(self, cfg_type, ref_info, modify_data, level):
        # modify_data {modify_idx: [modify_val, modify_en]}
        # ref_info    {reg_id: [modify_idx, modify_val, level]}
        # share_dict  {modify_idx, reg_id}
        # process_idx_list [modify_idx]
        # new_info_list [reg_id, modify_idx, [modify_val, modify_en]

        ref_info_copy = deepcopy(ref_info)
        share_len = Register_ShareRegion[cfg_type]
        detach_len = Register_DetachRegion[cfg_type]

        share_dict, process_idx_list = {}, []
        for reg_id, reg_val in ref_info_copy.items():
            if reg_val not in [None, 'space'] and reg_id < share_len:
                modify_idx, modify_val, _ = reg_val
                if modify_idx in modify_data and modify_val == modify_data[modify_idx][0]:
                    share_dict[modify_idx] = reg_id
        for modify_idx in modify_data.keys():
            if modify_idx not in share_dict:
                process_idx_list.append(modify_idx)
        new_info_list = []
        for reg_id, reg_val in ref_info_copy.items():
            if len(process_idx_list) > 0:
                if reg_id < share_len and reg_val is None:
                    cur_modify_idx = process_idx_list.pop(0)
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], level]
                    new_info_list.append([reg_id, cur_modify_idx, modify_data[cur_modify_idx]])
        if len(process_idx_list) > 0:
            assert len(process_idx_list) <= detach_len
            start_id = None
            for reg_id, reg_val in ref_info_copy.items():
                if reg_id >= share_len and ref_info_copy[reg_id] is not None:
                    if "end" in ref_info_copy[reg_id][-1]:
                        start_id = reg_id
                    ref_info_copy[reg_id] = None
            start_id = share_len if start_id in [None, Register_Len[cfg_type] - 1] else start_id + 1
            for idx, cur_modify_idx in enumerate(process_idx_list):
                reg_id = (start_id % share_len) + share_len
                if idx == len(process_idx_list) - 1:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], "end"]
                elif idx == 0:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], "start"]
                else:
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], 'middle']
                new_info_list.append([reg_id, cur_modify_idx, modify_data[cur_modify_idx]])
                start_id = share_len if start_id == Register_Len[cfg_type] - 1 else start_id + 1
        return ref_info_copy, share_dict, new_info_list

    def fit_share_ref_info(self, cfg_type, ref_info, modify_data, level):
        # modify_data {modify_idx: [modify_val, modify_en]}
        # ref_info    {reg_id: [modify_idx, modify_val, level]}
        # share_dict  {modify_idx, reg_id}
        # new_info_list [reg_id, modify_idx, [modify_val, modify_en]
        ref_info_copy = deepcopy(ref_info)
        total_len = Register_Len[cfg_type]

        share_dict, process_idx_list = {}, []
        for reg_id, reg_val in ref_info_copy.items():
            if reg_val is not None and reg_id < total_len:
                modify_idx, modify_val, _ = reg_val
                if modify_idx in modify_data and modify_val == modify_data[modify_idx][0]:
                    share_dict[modify_idx] = reg_id
        for modify_idx in modify_data.keys():
            if modify_idx not in share_dict:
                process_idx_list.append(modify_idx)
        new_info_list = []
        for reg_id, reg_val in ref_info_copy.items():
            if len(process_idx_list) > 0:
                if reg_id < total_len and reg_val is None:
                    cur_modify_idx = process_idx_list.pop(0)
                    ref_info_copy[reg_id] = [cur_modify_idx, modify_data[cur_modify_idx][0], level]
                    new_info_list.append([reg_id, cur_modify_idx, modify_data[cur_modify_idx]])
        assert len(process_idx_list) == 0
        return ref_info_copy, share_dict, new_info_list

    def gen_modify_inst(self, cfg_type, share_dict, new_info_list, modify_comment, vector_modify_code):
        reg_mask = 0
        for modify_idx, reg_id in share_dict.items():
            reg_mask += (1 << reg_id)
        for nouse_info in new_info_list:
            reg_mask += (1 << nouse_info[0])
        inst_list = [modify_comment]
        barrier_set = False
        for cur_nouse_info in new_info_list:
            cur_inst = f"SET_MODIFY_DATA({cfg_type.name},{hex(cur_nouse_info[0]*4)},{hex(cur_nouse_info[1])}," + \
                f"{cur_nouse_info[2][0]},{bin(cur_nouse_info[2][1])});\n"
            if cur_nouse_info[0] == Register_Len[cfg_type] - 1:
                barrier_set = True
            inst_list.append(cur_inst)
        if cfg_type in [CfgType.RDMA, CfgType.TDMA, CfgType.WDMA, CfgType.VECTOR, CfgType.TENSOR]:
            inst_list += vector_modify_code
            reg_inst = "".join(inst_list).replace("&0b1111111111111111)", "&0xFFFF)")
        else:
            reg_inst = "".join(inst_list).replace("&0b1111111111111111)", "&0xFFFF)")
            assert cfg_type in Register_Info
            if Register_Inst_Info[cfg_type] is None:
                Register_Inst_Info[cfg_type] = []
            Register_Inst_Info[cfg_type].append(reg_inst)
            reg_inst = "".join(vector_modify_code).replace("&0b1111111111111111)", "&0xFFFF)")
        return reg_inst, reg_mask, barrier_set


class ReuseStrategyFactory:
    reuse_strategy_map = {"DynaTree": DynaTreeStrategy, "Linear": LinearStrategy}

    @classmethod
    def create_strategy(cls, reuse_strategy):
        return cls.reuse_strategy_map[reuse_strategy]()


class ModifyManager():

    def __init__(self, reuse_strategy="DynaTree") -> None:
        assert reuse_strategy in ["DynaTree", "Linear"]
        self.modify_strategy = ReuseStrategyFactory.create_strategy(reuse_strategy)

    def parse_modify_info(self, event, level, gen_modify=True):
        # filter
        modify_info, vector_modify_info, modify_comment = self.__filter_modify_info(event)
        # common modify
        idx_value_info_8 = self.__gen_idx_value(modify_info, unit_size=8)
        idx_value_info_8 = self.__update_idx_value(event, idx_value_info_8, unit_size=8)
        idx_value_info_16 = self.__gen_idx_value(modify_info, unit_size=16)
        idx_value_info_16 = self.__update_idx_value(event, idx_value_info_16, unit_size=16)
        idx_value_info = self.__match_idx_value(idx_value_info_8, idx_value_info_16)
        # vector modify
        vector_modify_code = self.__gen_vector_modify_code(vector_modify_info, event)
        # common modify set and reuse
        reg_inst, reg_mask, barrier_set = self.modify_strategy.set_info(event.cfg_type, [idx_value_info, modify_comment, vector_modify_code], level)
        if gen_modify:
            event.modify_inst = reg_inst
        if reg_mask != 0:
            event.config.set_reg_mask(reg_mask)
        if barrier_set:
            event.add_barrier_set()
        if not gen_modify:
            return reg_inst

    def free_modify_info(self, level):
        self.modify_strategy.del_info(level)

    def __filter_modify_info(self, event):
        modify_info, vector_modify_info, modify_comment = {}, {}, []
        for regs, value in event.modify_info.items():
            # simplify
            value = simplify(value)
            if isinstance(value, int) and isinstance(regs, ConfigRegister):
                try:
                    event.config.set(regs, value)
                except:
                    event.config.update(regs.item, value)
                continue
            # del useless regs
            if regs == "reuse":
                continue
            # del space
            if regs in ['OP0LEN', 'PARAM', 'OP0LENPARAM']:
                vector_modify_info[regs] = value
            else:
                assert isinstance(regs, ConfigRegister)
                modify_comment.append(regs.item._name_)
                value = str(value).replace(" ", "")
                if not (value.startswith('(') and value.endswith(')')):
                    value = f"({value})"
                modify_info[regs] = value
        modify_comment = "//" + " ".join(modify_comment) + '\n'
        return modify_info, vector_modify_info, modify_comment

    def __gen_idx_value(self, modify_info, unit_size):
        assert unit_size in [8, 16]
        idx_value_info = {}
        for regs, value in modify_info.items():
            assert isinstance(regs, ConfigRegister)
            # if unit_size == 8:
            #     idx = (regs.idx - 0x4) * 4 + regs.offset // unit_size
            # else:
            #     idx = (regs.idx - 0x4) * 2 + regs.offset // unit_size
            idx = get_modify_idx(regs, unit_size)
            offset = get_modify_offset(regs, unit_size)
            bits = get_modify_bits(regs, unit_size)
            # offset = regs.offset % unit_size
            # bits = regs.bits
            remain_len = (unit_size - offset)
            if remain_len >= bits:
                self.__add_idx_value(idx_value_info, idx, [offset, bits, value])
            else:
                cur_value = value
                mask_len = remain_len
                while remain_len < bits:
                    bits -= remain_len
                    mask_val = "0b" + "1" * remain_len
                    cur_value = f"({cur_value}&{mask_val})"
                    self.__add_idx_value(idx_value_info, idx, [offset, remain_len, cur_value])
                    cur_value = f"({value}>>{mask_len})"
                    remain_len, offset = unit_size, 0
                    mask_len += remain_len
                    idx += 1
                if remain_len >= bits:
                    self.__add_idx_value(idx_value_info, idx, [offset, bits, cur_value])
        return idx_value_info

    def __add_idx_value(self, idx_value, idx, val_info):
        offset, bits, value = val_info
        if offset != 0:
            value = f"({value}<<{offset})"
            val_info = [offset, bits, value]
        if idx in idx_value:
            idx_value[idx].append(val_info)
        else:
            idx_value[idx] = [val_info]

    def __update_idx_value(self, event, idx_value_info, unit_size):
        # parse raw config
        bin_stream_word_body = np.array(event.get_config_word_list()[-1], dtype=np.uint32)
        assert unit_size in [8, 16]
        data_type = np.uint8 if unit_size == 8 else np.uint16
        bin_stream_word_body = bin_stream_word_body.view(dtype=data_type).tolist()
        # combine modify info
        idx_value_res = {}
        for idx, value_info in idx_value_info.items():
            assert idx < 0xF0  # vector code idx limit
            cfg_value = bin_stream_word_body[idx]
            if cfg_value == 0:
                if len(value_info) == 1:
                    final_value = value_info[0][-1]
                else:
                    sorted_value_info = sorted(value_info, key=lambda i: i[0], reverse=False)
                    final_value = []
                    for offset, bits, value in sorted_value_info:
                        final_value.append(value)
                    final_value = "+".join(final_value)
                    final_value = f"({final_value})"
            else:
                if len(value_info) == 1:
                    offset, bits, value = value_info[0]
                    assert offset + bits <= unit_size
                    and_action = int("1" * bits, 2) << offset
                    final_value = value
                else:
                    sorted_value_info = sorted(value_info, key=lambda i: i[0], reverse=False)
                    last_offset, and_action = 0, 0
                    final_value = []
                    for offset, bits, value in sorted_value_info:
                        assert last_offset <= offset
                        last_offset = offset + bits
                        assert last_offset <= unit_size
                        and_action |= int("1" * bits, 2) << offset
                        final_value.append(value)
                    final_value = "+".join(final_value)
                cfg_value &= (~and_action)
                if cfg_value == 0:
                    final_value = f"({final_value})"
                else:
                    final_value = f"(({final_value})+{cfg_value})"
            idx_value_res[idx] = final_value
        return idx_value_res

    def __gen_vector_modify_code(self, vector_modify_info, event):
        modify_code = []
        for regs, value in vector_modify_info.items():
            vector_modify_code = []
            assert regs in ['OP0LEN', 'PARAM', 'OP0LENPARAM']
            if regs in ['OP0LEN', 'PARAM']:
                code_type = regs
                assert len(value) == 2
                code_id_list, code_val = value
                code_mask = list2mask(code_id_list)
                assert isinstance(event.core_id_list, list)
                if event.core_id == 0xf:
                    vector_modify_code.append("while(CHECK_VECTOR_MDF_INST_REG_STATE(3)==1){}\n")
                    vector_modify_code.append(f"SET_VECTOR_MDF_INST_ALLCORE({code_type},{code_mask},{code_val});\n")
                    if len(event.core_id_list) == 4:
                        vector_modify_code.append("PUSH_VECTOR_MDF_INST_ALL();\n")
                    else:
                        for id in event.core_id_list:
                            vector_modify_code.append(f"PUSH_VECTOR_MDF_INST({id});\n")
                else:
                    for id in event.core_id_list:
                        vector_modify_code.append(f"while(CHECK_VECTOR_MDF_INST_REG_STATE({id})==1){{}}\n")
                    for core_id in sorted(event.core_id_list):
                        vector_modify_code.append(f"SET_VECTOR_MDF_INST_{code_type}({core_id},{code_mask},{code_val});\n")
                    for id in event.core_id_list:
                        vector_modify_code.append(f"PUSH_VECTOR_MDF_INST({id});\n")
            else:
                code_type_OP0LEN, code_type_PARAM = 'OP0LEN', 'PARAM'
                assert len(value) == 2
                code_id_list_OP0LEN, code_val_OP0LEN = value[0]
                code_id_list_PARAM, code_val_PARAM = value[1]
                code_mask_OP0LEN = list2mask(code_id_list_OP0LEN)
                code_mask_PARAM = list2mask(code_id_list_PARAM)

                if event.core_id == 0xf:
                    vector_modify_code.append("while(CHECK_VECTOR_MDF_INST_REG_STATE(3)==1){}\n")
                    vector_modify_code.append(f"SET_VECTOR_MDF_INST_ALLCORE({code_type_OP0LEN},{code_mask_OP0LEN},{code_val_OP0LEN});\n")
                    vector_modify_code.append(f"SET_VECTOR_MDF_INST_ALLCORE({code_type_PARAM},{code_mask_PARAM},{code_val_PARAM});\n")
                    if len(event.core_id_list) == 4:
                        vector_modify_code.append("PUSH_VECTOR_MDF_INST_ALL();\n")
                    else:
                        for id in event.core_id_list:
                            vector_modify_code.append(f"PUSH_VECTOR_MDF_INST({id});\n")
                else:
                    for id in event.core_id_list:
                        vector_modify_code.append(f"while(CHECK_VECTOR_MDF_INST_REG_STATE({id})==1){{}}\n")
                    for core_id in sorted(event.core_id_list):
                        vector_modify_code.append(f"SET_VECTOR_MDF_INST_{code_type_OP0LEN}({core_id},{code_mask_OP0LEN},{code_val_OP0LEN});\n")
                        vector_modify_code.append(f"SET_VECTOR_MDF_INST_{code_type_PARAM}({core_id},{code_mask_PARAM},{code_val_PARAM});\n")
                    for id in event.core_id_list:
                        vector_modify_code.append(f"PUSH_VECTOR_MDF_INST({id});\n")
            modify_code.append("".join(vector_modify_code).replace(" ", ""))
        return modify_code

    def __match_idx_value(self, idx_value_info_8, idx_value_info_16):
        idx_value = {}
        en = 0b01
        for idx, value in idx_value_info_16.items():
            if idx * 2 in idx_value_info_8 and idx * 2 + 1 in idx_value_info_8:
                en = 0b11
            elif idx * 2 in idx_value_info_8:
                en = 0b01
            elif idx * 2 + 1 in idx_value_info_8:
                en = 0b10
            else:
                assert False
            idx_value[idx * 2] = [value, en]
        return idx_value
