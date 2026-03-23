#!/usr/bin/env python3
import argparse
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from AGOPS.lib import bf16skl
from AGOPS.utility import logger


def handle_axis(data, axis_info):
    axis, axis_start, axis_end = axis_info["axis"], axis_info["axis_start"], axis_info["axis_end"]
    slice_objs = None
    if axis is not None:
        assert len(data.shape) > axis
        slice_objs = [slice(None) for i in range(axis)]
        start, end = None, None
        if axis_start is not None:
            assert data.shape[axis] > axis_start
            start = axis_start
        if axis_end is not None:
            assert data.shape[axis] >= axis_end
            end = axis_end
        slice_objs.append(slice(start, end, None))
        data = data[tuple(slice_objs)]
    return data


def parse_slice_string(slice_string):
    slice_string = slice_string.strip('[]')
    slice_string = slice_string.replace(' ', '')
    dimensions = slice_string.split(',')

    result = []

    for i, dim in enumerate(dimensions):
        if dim != ':':
            start, end = dim.split(':')
            result.append([i, int(start), int(end)])

    return result


def compute_similarity(tensor1, tensor2):
    array1 = tensor1.flatten().astype(np.float32)
    array2 = tensor2.flatten().astype(np.float32)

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


def bin_tool(args):
    # check
    args.dtype = args.dtype.lower()
    assert args.dtype in ['int8', 'bf16', 'int16', 'int32', 'float32', 'int64', 'float16']
    # load
    shape = args.shape
    shape.insert(0, 1)
    count = int(np.prod(shape))
    bin_name_fix = args.bins[0]
    tile_num = args.tile_num
    arr_list = []
    for i in range(tile_num):
        if args.dtype == 'bf16':
            bin_data = bf16skl.bf16tofp32(np.fromfile(bin_name_fix + '_tile_' + str(i) + '.bin', count=count, dtype=np.int16))
            bin_data = np.array(bin_data).reshape(shape)
        else:
            bin_data = np.fromfile(bin_name_fix + '_tile_' + str(i) + '.bin', count=count, dtype=args.dtype).reshape(shape)
        arr_list.append(bin_data)
    arr = np.concatenate(arr_list, axis=0)
    arr_list = []
    for i in range(tile_num):
        if args.dtype == 'bf16':
            bin_data = bf16skl.bf16tofp32(np.fromfile(bin_name_fix + '_tile_' + str(i) + '.bin', count=count, dtype=np.int16))
            bin_data = np.array(bin_data).reshape(shape)
        else:
            bin_data = np.fromfile(bin_name_fix + '_tile_' + str(i) + '.bin', count=count, dtype=args.dtype).reshape(shape)
        arr_list.append(bin_data)
    arr = np.concatenate(arr_list, axis=0)
    gt_arr_list = []
    for i in range(tile_num):
        if args.dtype == 'bf16':
            bin_data = bf16skl.bf16tofp32(np.fromfile(bin_name_fix + '_gt_tile_' + str(i) + '.bin', count=count, dtype=np.int16))
            bin_data = np.array(bin_data).reshape(shape)
        else:
            bin_data = np.fromfile(bin_name_fix + '_gt_tile_' + str(i) + '.bin', count=count, dtype=args.dtype).reshape(shape)
        gt_arr_list.append(bin_data)
    gt_arr = np.concatenate(gt_arr_list, axis=0)
    # compare
    nums = args.print_nums
    similarity_res = compute_similarity(arr, gt_arr)
    logger.info(f"\033[1;33m[RESULT] [OUTPUT{0}-NAME : {bin_name_fix}] [OUTPUT{1}-NAME : {bin_name_fix + '_gt'}]\n\033[0m")
    logger.debug(f"[OUTPUT{0}_DATA]: {arr.flatten()[0:nums]}\n")
    logger.debug(f"[OUTPUT{1}_DATA]: {gt_arr.flatten()[0:nums]}\n")
    logger.debug(f"[Shape]: OUTPUT{0}- {arr.shape} OUTPUT{1}- {gt_arr.shape}\n")
    logger.info(f"\033[1;33m[RESULT] [Cosine Similarity : {similarity_res[0]} Mean Squared Error : {similarity_res[1]}]\n\033[0m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', "--bins", nargs='+', type=str, required=True)
    parser.add_argument('-s', "--shape", nargs='+', type=int, required=True)
    parser.add_argument('-d', "--dtype", type=str, required=True)
    parser.add_argument('-t', "--tile_num", type=int, default=16)
    parser.add_argument('-p', "--print_nums", type=int, default=100)
    args = parser.parse_args()
    bin_tool(args)
