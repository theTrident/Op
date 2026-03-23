# system module
import threading

# standard module
import numpy as np

# self-build module
from AGOPS.graph_compiler.gencode.base import convert_cntr_and_clear_vars, TCMRegion, Region2Name, SHType2Str, Str2Bytes
from AGOPS.graph_compiler.gencode.container import CntrType
from AGOPS.utility import logger, NodeType, SHType
from AGOPS.lib import bf16skl


# graph operation
def loop_graph_async(iter_cntr, func, *args, **kwargs):
    tasks = []
    for cntr in iter_cntr:
        if cntr.cntr_type == CntrType.LoopSubgraph:
            loop_info = cntr.loop_info_list[-1]
            block_num, block_size = loop_info["loop_num"], loop_info["loop_size"]
            if block_size is None:
                block_size = 0
            assert isinstance(block_num, int)
            for block_id in range(block_num):
                for cur_cntr in cntr.iter_cntr:
                    assert cur_cntr.cntr_type == CntrType.LoopOperator
                    task = threading.Thread(target=func, args=([cur_cntr, block_id, block_size], *args), kwargs=kwargs)
                    # task = asyncio.create_task(func([cur_cntr, block_id, block_size], *args, **kwargs))
                    tasks.append(task)
        elif cntr.cntr_type == CntrType.NormOperator:
            task = threading.Thread(target=func, args=([cntr, 0, 0], *args), kwargs=kwargs)
            # task = asyncio.create_task(func([cntr, 0, 0], *args, **kwargs))
            tasks.append(task)
        else:
            assert False
    for task in tasks:
        task.start()
    for task in tasks:
        task.join()
    # await asyncio.gather(*tasks)


def loop_graph(iter_cntr, func, *args, **kwargs):
    for cntr in iter_cntr:
        if cntr.cntr_type == CntrType.LoopSubgraph:
            loop_info = cntr.loop_info_list[-1]
            block_num, block_size = loop_info["loop_num"], loop_info["loop_size"]
            if block_size is None:
                block_size = 0
            assert isinstance(block_num, int)
            for block_id in range(block_num):
                for cur_cntr in cntr.iter_cntr:
                    assert cur_cntr.cntr_type == CntrType.LoopOperator
                    func([cur_cntr, block_id, block_size], *args, **kwargs)
        elif cntr.cntr_type == CntrType.NormOperator:
            func([cntr, 0, 0], *args, **kwargs)
        else:
            assert False


# graph manager
def updata_op_id(loop_params, op_id=[1]):
    cntr, block_id, block_size = loop_params
    cntr.set_op_id(op_id[0], block_id)
    op_id[0] += 1
    if op_id[0] % 128 == 0:
        op_id[0] += 1
    return op_id


def update_op_info(loop_params, var2value):
    cntr, block_id, block_size = loop_params
    cntr_copy, _ = convert_cntr_and_clear_vars(cntr, var2value, block_id)
    assert block_id not in cntr.static_dict
    cntr.static_dict[block_id] = cntr_copy


def update_static_map(loop_params, static_map):
    cntr, block_id, block_size = loop_params
    # weight
    map_info = cntr.map_dict[block_id]
    for idx, shtensor in enumerate(cntr.input_tensor_list):
        tensor_map_name = map_info.inputs[idx]
        # offline weight
        if shtensor.tcm_region == TCMRegion.Offline:
            map_addr = static_map[tensor_map_name] + block_id * block_size
            static_map[tensor_map_name] = map_addr


def collect_tensor_info(loop_params, var2info, tile_num, custom_map, static_map, dynamic_map, online_dict, offline_dict, is_dyna=False):
    cntr, block_id, block_size = loop_params

    map_info = cntr.map_dict[block_id]
    # input-weight
    for idx, shtensor in enumerate(cntr.input_tensor_list):
        tensor_map_name = map_info.inputs[idx]
        if tensor_map_name in var2info:
            continue
        tensor_info = {}
        tensor_info['name'] = tensor_map_name
        tensor_info['shape'] = shtensor.shape
        tensor_info['dtype'] = SHType2Str[shtensor.dtype]
        if shtensor.tcm_region in [TCMRegion.Online, TCMRegion.KVcache]:
            if is_dyna:
                tensor_info['slot_id'] = dynamic_map[tensor_map_name] if tensor_map_name in dynamic_map else None
            else:
                tensor_info['size'] = int(Str2Bytes[tensor_info['dtype']] * np.prod(tensor_info['shape']))
                tensor_info['addr'] = dynamic_map[tensor_info['name']] if tensor_info['name'] in dynamic_map else None
            tensor_info['region'] = Region2Name[shtensor.tcm_region]
            if tensor_info['shape'][0] == tile_num:
                tensor_info['tile'] = list(range(tile_num))
            else:
                tensor_info['tile'] = [-1]
            if tensor_map_name not in online_dict:
                online_dict[tensor_map_name] = tensor_info
            else:
                assert online_dict[tensor_map_name] == tensor_info
        elif shtensor.tcm_region in [TCMRegion.Offline, TCMRegion.Custom]:
            tensor_info['size'] = int(Str2Bytes[tensor_info['dtype']] * np.prod(tensor_info['shape']))
            if not is_dyna and shtensor.tcm_region == TCMRegion.Custom:
                continue
            else:
                tensor_map_addr = static_map[tensor_map_name]
            if shtensor.tcm_region == TCMRegion.Offline:
                tensor_map_addr += block_id * block_size
            tensor_info['addr'] = tensor_map_addr
            tensor_info['region'] = Region2Name[shtensor.tcm_region]
            if tensor_info['shape'][0] == tile_num:
                tensor_info['tile'] = list(range(tile_num))
            else:
                tensor_info['tile'] = [-1]
            if tensor_map_name not in offline_dict:
                offline_dict[tensor_map_name] = tensor_info
            else:
                assert offline_dict[tensor_map_name] == tensor_info
        else:
            assert False
    # output
    for idx, shtensor in enumerate(cntr.output_tensor_list):
        tensor_map_name = map_info.outputs[idx]
        if tensor_map_name in var2info:
            continue
        assert shtensor.tcm_region in [TCMRegion.Online, TCMRegion.KVcache, TCMRegion.Custom]
        tensor_info = {}
        tensor_info['name'] = tensor_map_name
        tensor_info['shape'] = shtensor.shape
        tensor_info['dtype'] = SHType2Str[shtensor.dtype]
        if is_dyna:
            tensor_info['slot_id'] = dynamic_map[tensor_map_name] if tensor_map_name in dynamic_map else None
        else:
            tensor_info['size'] = int(Str2Bytes[tensor_info['dtype']] * np.prod(tensor_info['shape']))
            if shtensor.tcm_region == TCMRegion.Custom:
                continue
            else:
                tensor_info['addr'] = dynamic_map[tensor_info['name']] if tensor_info['name'] in dynamic_map else None
        tensor_info['region'] = Region2Name[shtensor.tcm_region]
        if tensor_info['shape'][0] == tile_num:
            tensor_info['tile'] = list(range(tile_num))
        else:
            tensor_info['tile'] = [-1]
        if tensor_map_name not in online_dict:
            online_dict[tensor_map_name] = tensor_info
        else:
            assert online_dict[tensor_map_name] == tensor_info


# bin manager
saved_weight = []
lock = threading.Lock()


def save_op_weights_to_bin(loop_params, const_dict, tile_num, is_model=False, share_dir=None):
    cntr, block_id, block_size = loop_params
    logger.info(f"\033[1;33m[Save_Weight_Bins][Block{block_id}]/***** Type: {cntr.op_type} | Name: {cntr.op_name} *****/\033[0m")
    map_info = cntr.map_dict[block_id]
    for idx, shtensor in enumerate(cntr.input_tensor_list):
        if shtensor.tcm_region not in [TCMRegion.Offline, TCMRegion.Custom]:
            continue
        with lock:
            map_name = map_info.inputs[idx]
        #     if map_name in saved_weight:
        #         continue
        # saved_weight.append(map_name)
        if map_name not in const_dict:
            continue
        in_value = const_dict[map_name].copy(order='C')
        assert shtensor.shape[0] == in_value.shape[0] == tile_num
        if shtensor.dtype == SHType.bf16:
            in_value = bf16skl.fp32tobf16(in_value)
            in_value = in_value.astype(np.int16)
        elif shtensor.dtype in [SHType.fp8, SHType.int4]:
            in_value = in_value.astype(np.int8)
        else:
            in_value = in_value.astype(SHType2Str[shtensor.dtype])
        if is_model:
            for i in range(shtensor.shape[0]):
                tmp_array = in_value[i]
                tmp_array.tofile(share_dir + f'/{map_name}_tile_{i}' + '.bin')
        else:
            for i in range(shtensor.shape[0]):
                tmp_array = in_value[i]
                tmp_array.tofile(f'{map_name}_tile_{i}' + '.bin')


def load_op_outputs_from_bin(loop_params, var2value, output2npz, outputgt2npz, load_bin_func, is_compare):
    cntr, block_id, block_size = loop_params
    if cntr.op_type in [NodeType.RopeK, NodeType.TransConcat]:
        return
    logger.info(f"\033[1;33m[Load_Out_Bins][Block{block_id}]/***** Type: {cntr.op_type} | Name: {cntr.op_name} *****/\033[0m")
    cntr, var2value = convert_cntr_and_clear_vars(cntr, var2value, block_id)
    for idx, shtensor in enumerate(cntr.output_tensor_list):
        if cntr.op_type == NodeType.Attention and idx >= 1:
            continue
        assert shtensor.__class__.__name__ == "SHTensor"
        assert shtensor.name not in output2npz
        val, val_gt = load_bin_func(shtensor, is_compare)
        output2npz[shtensor.name] = val
        outputgt2npz[shtensor.name] = val_gt


# runtime manager
def save_op_runtime_info(loop_params, model_inputs, var2value, runtime_func, is_compare, is_dyna=False):
    cntr, block_id, block_size = loop_params

    cntr_copy, var2value_copy = convert_cntr_and_clear_vars(cntr, var2value, block_id)
    # input-weight
    for idx, shtensor in enumerate(cntr_copy.input_tensor_list):
        if shtensor.name in model_inputs:
            if model_inputs[shtensor.name][-1]:
                tensor_map_addr = var2value_copy[shtensor.name]
                runtime_func('input', shtensor, shtensor.name, tensor_map_addr)
        else:
            if shtensor.tcm_region == TCMRegion.Offline:
                tensor_map_addr = var2value_copy[shtensor.name] + block_id * block_size
                runtime_func('input', shtensor, shtensor.name, tensor_map_addr)
            elif shtensor.tcm_region == TCMRegion.Custom and is_dyna:
                tensor_map_addr = var2value_copy[shtensor.name]
                runtime_func('input', shtensor, shtensor.name, tensor_map_addr)

    # output
    if cntr_copy.op_type not in [NodeType.RopeK, NodeType.TransConcat]:
        for idx, shtensor in enumerate(cntr_copy.output_tensor_list):
            tensor_map_addr = var2value_copy[shtensor.name]
            runtime_func('output', shtensor, shtensor.name, tensor_map_addr, is_compare)


# report manager
def record_op_info(loop_params, similarity_info, total_info, cycle_info, info_handle, default_tile):
    cntr, block_id, block_size = loop_params

    map_cntr = cntr.static_dict[block_id]
    inputs_name, inputs_shape = [], []
    for cur_tensor in map_cntr.input_tensor_list:
        inputs_name.append(f"{cur_tensor.name}")
        inputs_shape.append(f"{list(cur_tensor.shape)}")
    inputs_name, inputs_shape = "\n".join(inputs_name), "\n".join(inputs_shape)

    outputs_name, outputs_shape, outputs_similarity_Cosine, outputs_similarity_MSE = [], [], [], []
    for cur_tensor in map_cntr.output_tensor_list:
        outputs_name.append(f"{cur_tensor.name}")
        outputs_shape.append(f"{list(cur_tensor.shape)}")
        if cur_tensor.name in similarity_info:
            outputs_similarity_Cosine.append(f"{similarity_info[cur_tensor.name]['res'][0]}")
            outputs_similarity_MSE.append(f"{similarity_info[cur_tensor.name]['res'][1]}")
        else:
            outputs_similarity_Cosine.append("None")
            outputs_similarity_MSE.append("None")
    outputs_name, outputs_shape = "\n".join(outputs_name), "\n".join(outputs_shape)
    outputs_similarity_Cosine = "\n".join(outputs_similarity_Cosine)
    outputs_similarity_MSE = "\n".join(outputs_similarity_MSE)

    tot_cycles = cycle_info[str(map_cntr.op_id)]['tot_cycles'][default_tile]
    non_main_cycles = cycle_info[str(map_cntr.op_id)]['non_main_cycles'][default_tile]
    total_info.append([
        map_cntr.op_name, map_cntr.op_id, cntr.op_type, inputs_name, inputs_shape, outputs_name, outputs_shape, outputs_similarity_Cosine,
        outputs_similarity_MSE, tot_cycles, non_main_cycles
    ])

    info_handle.write('<op{}> op_type: {} op_name: {}\n'.format(map_cntr.op_id, map_cntr.op_type, map_cntr.op_name))
    input_shape_list, output_shape_list = [], []
    for idx, i in enumerate(map_cntr.input_tensor_list):
        cur_shape = f'{i.shape}'.replace(' ', '')
        input_shape_list.append([i.name, cur_shape])
        info_handle.write('[input{}] name: {} shape: {}\n'.format(idx, i.name, cur_shape))
    for idx, i in enumerate(map_cntr.output_tensor_list):
        cur_shape = f'{i.shape}'.replace(' ', '')
        output_shape_list.append([i.name, cur_shape])
        info_handle.write('[output{}] name: {} shape: {}\n'.format(idx, i.name, cur_shape))
    info_handle.write('\n')
