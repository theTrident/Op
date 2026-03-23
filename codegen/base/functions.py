import os
import subprocess
import json

import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from copy import deepcopy
from AGOPS.utility import logger, SHTensor, VarTensor, SHArray, SHType2Str, BufferType, Var, Array, \
    Expr, TCMOffset, TCMName, Region2Name
from AGOPS.codegen.base.dyna_vars import BaseVars, LLamaVars


def load_compiler_config():
    # 获取当前文件所在目录，然后构建到配置目录的相对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_root = os.path.join(current_dir, '..', '..', 'config')
    default_config_root = os.path.abspath(default_config_root)  # 转换为绝对路径
    config_path = os.path.join(os.getenv('DB500_CONFIG_ROOT', default_config_root), "compiler_config.json")
    with open(config_path, "r") as f:
        config_info = json.load(f)
    return config_info


def log_op(op_container):
    logger.info(f"\033[1;33m/******************** Type: {op_container.op_type} | Name: {op_container.op_name} ********************/\033[0m")
    for i in range(len(op_container.input_tensors)):
        logger.debug(f"[Input{i} ] {op_container.input_tensors[i].__str__()}")
    for j in range(len(op_container.output_tensors)):
        logger.debug(f"[Output{j}] {op_container.output_tensors[j].__str__()}")
    logger.debug(f"[Varaddr] {op_container.vars_address}")
    logger.debug(f"[Attrs  ] {op_container.attrs}")
    logger.debug(f"[Sbarrier] {op_container.sbarrier}")
    logger.debug(f"[Wbarrier] {op_container.wbarrier}")
    with open("info.txt", "w") as f:
        for i in range(len(op_container.input_tensors)):
            tensor = op_container.input_tensors[i]
            f.write(f"Input{i}: {tensor.name}\n")
            f.write(f"Shape: {tensor.shape}\n")
            f.write(f"Dtype: {SHType2Str[tensor.dtype]}\n")
            f.write(f"Addr: {tensor.addr}\n")
            f.write(f"Region: {Region2Name[tensor.tcm_region]}\n\n")
        for i in range(len(op_container.output_tensors)):
            tensor = op_container.output_tensors[i]
            f.write(f"Output{i}: {tensor.name}\n")
            f.write(f"Shape: {tensor.shape}\n")
            f.write(f"Dtype: {SHType2Str[tensor.dtype]}\n")
            f.write(f"Addr: {tensor.addr}\n")
            f.write(f"Region: {Region2Name[tensor.tcm_region]}\n\n")


def var_to_bin(var_name, var_value):
    if not isinstance(var_value, list):
        var_value = [var_value]
    Var_SHTensor = SHTensor(BaseVars.Var_Dtype, 0x0, BufferType.TCM, (len(var_value),), None, var_name)
    Var_SHTensor.value = SHArray((len(var_value),), \
        BaseVars.Var_Dtype).from_ndarray(np.array(var_value, dtype=SHType2Str[BaseVars.Var_Dtype]), BaseVars.Var_Dtype)
    Var_SHTensor.to_bin()


def get_tile_slice_by_id(tile_id_list):
    """This function is responsible for converting tile_id_list to tile_slice_list.

    Args:
        tile_id_list (list): 'tile_id_list' contains a separate tile.

    Returns:
        tile_slice_list(list): 'tile_slice_list' integrates sequential tiles.
    """
    assert isinstance(tile_id_list, list)
    tile_id_list = sorted(tile_id_list)
    tile_slice_list = []
    start_id = None
    for idx, tile_id in enumerate(tile_id_list):
        if start_id is None:
            start_id = tile_id
        if idx < len(tile_id_list) - 1:
            if tile_id_list[idx] + 1 != tile_id_list[idx + 1]:
                if tile_id_list[idx] == start_id:
                    tile_slice_list.append(start_id)
                else:
                    end_id = tile_id_list[idx] + 1
                    tile_slice_list.append(f"{start_id}:{end_id}")
                start_id = None
        else:
            if tile_id_list[idx] == start_id:
                tile_slice_list.append(start_id)
            else:
                end_id = tile_id_list[idx] + 1
                tile_slice_list.append(f"{start_id}:{end_id}")
            start_id = None
    return tile_slice_list


def run_simulator(npu_cmd):
    # subprocess.run(npu_cmd, shell=True)
    # return
    logger.info("Running simulator...")
    # npu_cmd += " | tee sim.log"
    npu_info = subprocess.Popen(npu_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    while True:
        cur_line = npu_info.stdout.readline()
        cur_line = cur_line.decode("utf-8", "ignore")
        if cur_line == '' and npu_info.poll() != None:
            break
        logger.info(cur_line)

    npu_returncode = npu_info.wait()
    if npu_returncode:
        raise subprocess.CalledProcessError(npu_returncode, npu_info)


def get_print_str(data: np.array, print_nums: int = -1):
    # Not sure which is faster compared to the tolist() method.
    data_str = "["
    data = data.flatten()
    if print_nums == -1:
        print_nums = len(data)
    else:
        if print_nums >= len(data):
            print_nums = len(data)
    for i in range(print_nums):
        data_str += f"{data[i]}, "
    data_str = data_str[:-2] + "]"
    return data_str


def compare_core(key_data, value_data, mapping_json=None, key_val=['SIMU', "ENGI"], is_tile=None, print_nums=16):
    np.set_printoptions(suppress=True, precision=20)
    # handle_mapping
    if mapping_json is None:
        mapping_json = dict()
        for kn in key_data.keys():
            if kn in value_data:
                mapping_json[kn] = {"map_name": kn}
    # preprocessing
    result_dict = {}
    if is_tile is not None:
        tile_handle = open(f"./{key_val[0]}-{key_val[1]}.rpt", "w+")
    # compute
    for key_name, mapping_info in mapping_json.items():
        # if key_name == 'past_key_output_batch0':
        #     breakpoint()
        value_name = mapping_info['map_name']
        if key_name not in key_data:
            similarity_res = f'no_{key_val[0]}_data'
            logger.info(f"[RESULT] [OUTPUT-NAME : {key_name}] [Cosine_Similarity : {similarity_res}]")
        elif value_name not in value_data:
            similarity_res = f'no_{key_val[1]}_data'
            logger.info(f"[RESULT] [OUTPUT-NAME : {key_name}] [Cosine_Similarity : {similarity_res}]")
        else:
            cur_key_data, cur_val_data = key_data[key_name], value_data[value_name]
            if cur_key_data.dtype == object and 'merge' in cur_key_data.item():
                cur_key_data = cur_key_data.item()['merge']
            if cur_val_data.dtype == object and 'merge' in cur_val_data.item():
                cur_val_data = cur_val_data.item()['merge']
            if "axis" in mapping_info:
                cur_key_data = handle_axis(cur_key_data, mapping_info["axis"])
                cur_val_data = handle_axis(cur_val_data, mapping_info["axis"])
            # if key_name == "layers_1_self_attn_LlamaMultiHeadAttention_output_0":
            #     breakpoint()
            similarity_res = compute_similarity(cur_key_data, cur_val_data)
            logger.debug(f">>> {key_name} >>> ")
            logger.debug(f"[DATA][{key_val[0]}]: {get_print_str(cur_key_data, print_nums)}")
            logger.debug(f"[DATA][{key_val[1]}]: {get_print_str(cur_val_data, print_nums)}")
            logger.debug(f"[Shape]: {key_val[0]}- {cur_key_data.shape} {key_val[1]}- {cur_val_data.shape}")
            if int(os.getenv("ENABLE_TOPK", 0)) == 1 and "logits" in key_name:
                try:
                    key_topk_indices, key_topk_values = get_topk_info(cur_key_data)
                    val_topk_indices, val_topk_values = get_topk_info(cur_val_data)
                    logger.debug(f"[TOPK_DATA][{key_val[0]}]: {get_print_str(key_topk_values)}")
                    logger.debug(f"[TOPK_DATA][{key_val[1]}]: {get_print_str(val_topk_values)}")
                    logger.debug(f"[TOPK_IDX ][{key_val[0]}]: {get_print_str(key_topk_indices)}")
                    logger.debug(f"[TOPK_IDX ][{key_val[1]}]: {get_print_str(val_topk_indices)}")
                    overlap1, overlap4, overlap8, overlap16 = get_topk_overlap(key_topk_indices, val_topk_indices)
                    logger.info(
                        f"[RESULT][Topk Hit]: [OUTPUT-NAME: {key_name}] [TOP1-{overlap1}/1 | TOP4-{overlap4}/4 | TOP8-{overlap8}/8 | TOP16-{overlap16}/16]"
                    )
                except:
                    pass
            logger.info(
                f"[RESULT][Similarity]: [OUTPUT-NAME: {key_name}] [Cosine Similarity: {similarity_res[0]} Mean Squared Error: {similarity_res[1]}]")
            logger.debug(f"<<< {key_name} <<< ")
            if is_tile is not None:
                for i in range(cur_key_data.shape[0]):
                    cur_cur_key_data = cur_key_data[i, :]
                    cur_cur_val_data = cur_val_data[i, :]
                    similarity_res_res = compute_similarity(cur_cur_key_data, cur_cur_val_data)
                    tile_handle.write(f"[Name]: {key_name} [Tile]: {i} [Similarity]: {similarity_res_res}\n")
        result_dict[key_name] = {'map': value_name, 'res': similarity_res}
    if is_tile is not None:
        tile_handle.close()
    return result_dict


def compute_similarity(tensor1, tensor2):

    import torch
    if isinstance(tensor1, torch.Tensor):
        array1 = tensor1.flatten().numpy().astype(np.float32)
    else:
        array1 = tensor1.flatten().astype(np.float32)

    if isinstance(tensor2, torch.Tensor):
        array2 = tensor2.flatten().numpy().astype(np.float32)
    else:
        array2 = tensor2.flatten().astype(np.float32)
    # array1 = tensor1.flatten().numpy().astype(np.float32)
    # array2 = tensor2.flatten().numpy().astype(np.float32)

    if array1.shape == array2.shape:
        # cos
        tmpArray1 = array1.reshape(1, -1)
        tmpArray2 = array2.reshape(1, -1)
        if np.sum(tmpArray1) == 0 and np.sum(tmpArray2) == 0:
            cos_result = 1.0
        else:
            try:
                cos_result = cosine_similarity(tmpArray1, tmpArray2)[0][0]
            except Exception as e:
                cos_result = 0.0

        # mse
        if str(array1.dtype) != "bool":
            try:
                mse_result = mean_squared_error(array1, array2)
            except Exception as e:
                mse_result = 0.0
        else:
            mse_result = sum([(x**y) for x, y in zip(array1, array2)]) / len(array1)
        result = [float(cos_result), float(mse_result)]
    else:
        result = [0.0, 0.0]
    return result
