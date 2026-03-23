#!/usr/bin/env python3
import argparse
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from AGOPS.lib import bf16skl
from AGOPS.utility import logger
import matplotlib.pyplot as plt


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


def parse_slice_string(slice_string, shape):
    # Remove unnecessary characters
    slice_string = slice_string.strip('[]')
    slice_string = slice_string.replace(' ', '')
    dimensions = slice_string.split(',')

    result = []

    for i, dim in enumerate(dimensions):
        if dim == ':':  # Handle full slice
            result.append([i, 0, shape[i]])
        else:
            parts = dim.split(':')
            if len(parts) == 2:  # Handle start:end
                start = int(parts[0]) if parts[0] != '' else 0
                end = int(parts[1]) if parts[1] != '' else shape[i]
                result.append([i, start, end])
            elif len(parts) == 1:  # Handle single index
                start = int(parts[0])
                result.append([i, start, start + 1])
            else:
                raise ValueError(f"Invalid slice format: {dim}")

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
    count = int(np.prod(shape))
    npy_dict = {}
    for bin_name in args.bins:
        if args.dtype == 'bf16':
            bin_data = bf16skl.bf16tofp32(np.fromfile(bin_name, count=count, dtype=np.int16))
            bin_data = np.array(bin_data).reshape(shape)
        else:
            bin_data = np.fromfile(bin_name, count=count, dtype=args.dtype).reshape(shape)
        axises = parse_slice_string(args.axis[0], args.shape)
        for axis in axises:
            assert len(axis) == 3
            axis_info = {"axis": axis[0], "axis_start": axis[1], "axis_end": axis[2]}
            bin_data = handle_axis(bin_data, axis_info)
        npy_dict[bin_name] = bin_data
    # compare
    nums = args.print_nums
    if len(args.bins) > 1:
        for i in range(len(args.bins) - 1):
            input1, input2 = args.bins[i], args.bins[i + 1]
            npy_dict[input1] = np.nan_to_num(npy_dict[input1], nan=0.0, posinf=0.0, neginf=0.0)
            npy_dict[input2] = np.nan_to_num(npy_dict[input2], nan=0.0, posinf=0.0, neginf=0.0)
            similarity_res = compute_similarity(npy_dict[input1], npy_dict[input2])
            logger.info(f"\033[1;33m[RESULT] [OUTPUT{i}-NAME : {input1}] [OUTPUT{i+1}-NAME : {input2}]\n\033[0m")
            logger.debug(f"[OUTPUT{i}_DATA]: {npy_dict[input1].flatten()[0:nums]}\n")
            logger.debug(f"[OUTPUT{i+1}_DATA]: {npy_dict[input2].flatten()[0:nums]}\n")
            logger.debug(f"[Shape]: OUTPUT{i}- {npy_dict[input1].shape} OUTPUT{i+1}- {npy_dict[input2].shape}\n")
            logger.info(f"\033[1;33m[RESULT] [Cosine Similarity : {similarity_res[0]} Mean Squared Error : {similarity_res[1]}]\n\033[0m")

            if args.visualize:
                diff = np.abs(npy_dict[input1] - npy_dict[input2])
                max_diff = np.max(diff)
                mean_diff = np.mean(diff)
                std_diff = np.std(diff)

                print(f"max diff: {max_diff}")
                print(f"mean diff: {mean_diff}")
                print(f"std diff: {std_diff}")

                plt.figure(figsize=(12, 6))
                for dim in range(npy_dict[input1].ndim):
                    plt.subplot(1, npy_dict[input1].ndim, dim + 1)
                    plt.title(f'dimension {dim} diff')
                    plt.imshow(diff.take(indices=0, axis=dim), aspect='auto', cmap='hot')
                    plt.colorbar(label='diff_value')

                plt.tight_layout()
                plt.show()

    else:
        input = args.bins[0]
        logger.info(f"[RESULT] [OUTPUT-NAME : {input}]\n")
        logger.debug(f"[OUTPUT_DATA]: {npy_dict[input].flatten()[0:nums]}\n")
        logger.debug(f"[OUTPUT_Shape]: {npy_dict[input].shape}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', "--bins", nargs='+', type=str, required=True)
    parser.add_argument('-s', "--shape", nargs='+', type=int, required=True)
    parser.add_argument('-d', "--dtype", type=str, required=True)
    parser.add_argument(
        '-ax',
        "--axis",
        nargs='+',
        type=str,
    )
    parser.add_argument('-p', "--print_nums", type=int, default=100)
    parser.add_argument('-v', "--visualize", type=int, default=0)
    args = parser.parse_args()
    bin_tool(args)
