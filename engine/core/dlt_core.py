import struct
import numpy as np
import torch
from AGOPS.lib import bf16skl
from AGOPS.utility import fp32_to_fp8


def float_to_binary(num):
    # Convert a float number to a binary string in IEEE 754 format.
    packed = struct.pack('!f', num)  # Use `!f` to indicate packing as a single-precision floating-point number in big-endian byte order.
    # Convert binary data to hexadecimal representation
    unpacked = struct.unpack('!I', packed)[0]  # Use `!I` to unpack as an unsigned integer in big-endian byte order.
    # Convert the hexadecimal representation to a binary string.
    binary_str = f'{unpacked:032b}'  # Convert an integer to a 32-bit binary string.
    return binary_str


def float_to_hex(num):
    # Convert a float number to a binary string in IEEE 754 format.
    packed = struct.pack('!f', num)  # Use `!f` to indicate packing as a single-precision floating-point number in big-endian byte order.
    # Convert binary data to hexadecimal representation
    hex_str = packed.hex()
    return hex_str


""" for rope """


def precompute_freqs_cis(dim: int, max_len: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta**(torch.arange(0, dim, 2).float() / dim))
    len_array = torch.arange(max_len)
    freqs = torch.outer(len_array, inv_freq)
    cat_freqs = freqs.repeat_interleave(2, dim=-1)
    cos_res = cat_freqs.cos()[:, :]
    sin_res = cat_freqs.sin()[:, :]
    return cos_res, sin_res


def rotate_half_cos(x1, x2, cos) -> torch.Tensor:
    new_cos = cos[..., ::2]
    # new_cos2 = cos[..., 1::2]
    x1_cos = x1 * new_cos
    x2_cos = x2 * new_cos
    return x1_cos, x2_cos


def rotate_half_sin(x1, x2, sin) -> torch.Tensor:
    new_sin1 = sin[..., ::2]
    # new_sin2 = sin[..., 1::2] * torch.tensor([-1, ]).repeat(x1.shape[-1])
    new_sin2 = sin[..., ::2] * torch.tensor([
        -1,
    ]).repeat(x1.shape[-1])
    x1_sin = x1 * new_sin1
    x2_sin = x2 * new_sin2
    return x1_sin, x2_sin


def gather_core(in_arr, in_shape, table_arr):
    in_arr = in_arr.flatten()
    table_arr = table_arr.flatten()
    out_arr = []
    for j in range(in_shape[0]):
        base0 = j * in_shape[1] * in_shape[2]
        for t in table_arr:
            base1 = t * in_shape[2]
            for i in range(in_shape[2]):
                out_arr.append(in_arr[base0 + base1 + i])
    out_arr = np.array(out_arr)
    return out_arr


def gather(in_arr, in_shape, out_shape, table_arr, table_shape):
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    if isinstance(table_arr, np.ndarray):
        pass
    else:
        table_arr = np.ndarray(table_arr)
    table_arr = np.reshape(table_arr, table_shape)
    out_arr_ = []
    for i in range(in_arr.shape[0]):
        in_arr_ = in_arr[i:i + 1, :, :].copy()
        table_arr_ = table_arr[i:i + 1, :].copy()
        gather_arr_ = gather_core(in_arr_, [*in_shape[1:]], table_arr_).copy()
        out_arr_.append(gather_arr_)
    out_arr_ = np.array(out_arr_)
    out_arr_ = out_arr_.reshape(out_shape)
    return out_arr_


def trans(in_arr, in_shape, perm):
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    out_arr = np.transpose(in_arr, perm)
    return out_arr


def copy(in_arr, in_shape, out_shape):
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    out_arr = np.reshape(in_arr, out_shape).copy()
    return out_arr


def rope_q_pref_fp32(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs):
    x = t1[:, :, :, :]
    x1 = x[:, :, :, :in_shape1[-1] // 2].copy()
    x2 = x[:, :, :, in_shape1[-1] // 2:in_shape1[-1]].copy()
    if 'rope_batch' in attrs:
        if attrs['rope_batch'] >= 2:
            cos1 = t2[:, 0:in_shape1[-2], :, :].copy()
            cos1 = np.transpose(cos1, (0, 2, 1, 3)).copy()
        else:
            cos1 = t2[:, :, 0:in_shape1[-2], :].copy()
    else:
        cos1 = t2[:, :, 0:in_shape1[-2], :].copy()

    t3_ = t3
    if 'rope_batch' in attrs:
        if attrs['rope_batch'] >= 2:
            sin1 = t3_[:, 0:in_shape1[-2], :, :].copy()
            sin1 = np.transpose(sin1, (0, 2, 1, 3)).copy()
        else:
            sin1 = t3_[:, :, 0:in_shape1[-2], :].copy()
    else:
        sin1 = t3_[:, :, 0:in_shape1[-2], :].copy()
    x1_cos = np.multiply(x1, cos1)
    x2_cos = np.multiply(x2, cos1)
    x1_sin = np.multiply(x1, sin1)
    x2_sin = np.multiply(x2, sin1)
    res1 = np.subtract(x1_cos, x2_sin)
    res2 = np.add(x2_cos, x1_sin)
    res1_re = np.reshape(res1, [cos1.shape[0], 1, *cos1.shape[1:]]).copy()
    res2_re = np.reshape(res2, [sin1.shape[0], 1, *sin1.shape[1:]]).copy()
    res_tmp_ = np.concatenate((res1_re, res2_re), axis=1).copy()
    res_tmp = res_tmp_
    res_ = np.transpose(res_tmp, (0, 2, 3, 1, 4)).copy()
    res = np.reshape(res_, in_shape1).copy()
    return res


def rope_q_pref(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    t2 = t2[:, :, :t1.shape[1], :].copy()
    t3 = t3[:, :, :t1.shape[1], :].copy()
    if ele_bytes == 4:
        return rope_q_pref_fp32(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs)
    else:
        x = bf16skl.bf16tofp32(t1)[:, :, :, :]
        x1 = x[:, :, :, :in_shape1[-1] // 2].copy()
        x2 = x[:, :, :, in_shape1[-1] // 2:in_shape1[-1]].copy()
        if 'rope_batch' in attrs:
            if attrs['rope_batch'] >= 2:
                cos1 = bf16skl.bf16tofp32(t2[:, 0:in_shape1[-2], :, :].copy())
                cos1 = np.transpose(cos1, (0, 2, 1, 3)).copy()
            else:
                cos1 = bf16skl.bf16tofp32(t2[:, :, 0:in_shape1[-2], :].copy())
        else:
            cos1 = bf16skl.bf16tofp32(t2[:, :, 0:in_shape1[-2], :].copy())

        t3_ = bf16skl.bf16tofp32(t3)
        if 'rope_batch' in attrs:
            if attrs['rope_batch'] >= 2:
                sin1 = t3_[:, 0:in_shape1[-2], :, :].copy()
                sin1 = np.transpose(sin1, (0, 2, 1, 3)).copy()
            else:
                sin1 = t3_[:, :, 0:in_shape1[-2], :].copy()
        else:
            sin1 = t3_[:, :, 0:in_shape1[-2], :].copy()
        x1_cos = bf16skl.fp32tobf16_round(np.multiply(x1, cos1))
        x2_cos = bf16skl.fp32tobf16_round(np.multiply(x2, cos1))
        x1_sin = bf16skl.fp32tobf16_round(np.multiply(x1, sin1))
        x2_sin = bf16skl.fp32tobf16_round(np.multiply(x2, sin1))
        if 'deriv' in attrs and attrs['deriv'] == 1:
            res1 = bf16skl.fp32tobf16_round(np.add(x1_cos, x2_sin))
            res2 = bf16skl.fp32tobf16_round(np.subtract(x2_cos, x1_sin))
        else:
            res1 = bf16skl.fp32tobf16_round(np.subtract(x1_cos, x2_sin))
            res2 = bf16skl.fp32tobf16_round(np.add(x2_cos, x1_sin))
        res1_re = np.reshape(res1, [cos1.shape[0], 1, *cos1.shape[1:]]).copy()  # tile num, 1, K', M, 8
        res2_re = np.reshape(res2, [sin1.shape[0], 1, *sin1.shape[1:]]).copy()
        res_tmp_ = np.concatenate((res1_re, res2_re), axis=1).copy()  # tile num, 2, K', M, 8
        if 'cast_type' in attrs:
            fp8_e_len = int(attrs["cast_type"][3])
            fp8_m_len = int(attrs["cast_type"][5])
            if 'cast_bias' in attrs:
                fp8_e_bias = attrs["cast_bias"]
            else:
                fp8_e_bias = (1 << (fp8_e_len - 1)) - 1
            res_tmp = fp32_to_fp8(res_tmp_, fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
        else:
            res_tmp = bf16skl.fp32tobf16(res_tmp_)
        res_ = np.transpose(res_tmp, (0, 2, 3, 1, 4)).copy()  # tile num, K', M, 2*8
        res = np.reshape(res_, in_shape1).copy()

    return res  # tile_num, K', M, K16


def rope_q_decoder(t1, t2, t3, in_shape1, in_shape2, in_shape3, out_shape, valid_len, token_offset, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    t1_ = t1[:, :, token_offset:, :].copy()
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    if 'rope_batch' in attrs:
        if attrs['rope_batch'] >= 2:
            t2_ = t2[:, valid_len:, :, :].copy()
            t3_ = t3[:, valid_len:, :, :].copy()
        else:
            t2_ = t2[:, :, valid_len:, :].copy()
            t3_ = t3[:, :, valid_len:, :].copy()
    else:
        t2_ = t2[:, :, valid_len:, :].copy()
        t3_ = t3[:, :, valid_len:, :].copy()
    res_ = rope_q_pref(t1_, t2_, t3_, t1_.shape, t2_.shape, t3_.shape, ele_bytes, attrs)
    res = res_[:, :, :out_shape[2], :].copy()  # tile_num, K', 1, K16
    return res


def rope_q_decoder_batch(t1, t2, t3, in_shape1, in_shape2, in_shape3, valid_len_list, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    t1 = np.reshape(t1, in_shape1)

    res_total = t1[:, :, :0, :].copy()
    t2_valid = t2[:, :0, :, :].copy()
    t3_valid = t3[:, :0, :, :].copy()
    for offset, valid_len in enumerate(valid_len_list):
        t2_ = t2[:, valid_len:valid_len + 1, :, :].copy()
        t3_ = t3[:, valid_len:valid_len + 1, :, :].copy()
        t2_valid = np.concatenate((t2_valid, t2_), axis=1)
        t3_valid = np.concatenate((t3_valid, t3_), axis=1)

    res_total = rope_q_pref(t1, t2_valid, t3_valid, t1.shape, t2_valid.shape, t3_valid.shape, ele_bytes, attrs)
    return res_total


def rope_q_chunk_pref(t1, t2, t3, in_shape1, in_shape2, in_shape3, valid_len_list, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    t1 = np.reshape(t1, in_shape1)

    res_total = t1[:, :, :0, :].copy()
    t2_valid = t2[:, :0, :, :].copy()
    t3_valid = t3[:, :0, :, :].copy()
    # M = 1
    M = in_shape1[2]
    for offset, valid_len in enumerate(valid_len_list):
        t2_ = t2[:, valid_len:valid_len + M, :, :].copy()
        t3_ = t3[:, valid_len:valid_len + M, :, :].copy()
        t2_valid = np.concatenate((t2_valid, t2_), axis=1)
        t3_valid = np.concatenate((t3_valid, t3_), axis=1)

    res_total = rope_q_pref(t1, t2_valid, t3_valid, t1.shape, t2_valid.shape, t3_valid.shape, ele_bytes, attrs)
    return res_total


def rope_k_pref(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs):
    res_ = rope_q_pref(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs)  # tile_num, 4, M, K16
    res = np.reshape(res_, [in_shape1[0], in_shape1[1], in_shape1[2] // 16, 16, 16])
    res_trans = np.transpose(res, (0, 2, 1, 3, 4)).copy()  # tile_num, M', 4, M16, K16
    return res_trans


def rope_k_chunk_prefill(t1, t2, t3, in_shape1, in_shape2, in_shape3, valid_len_list, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    t1 = np.reshape(t1, in_shape1)

    res_total = t1[:, :, :0, :].copy()
    t2_valid = t2[:, :0, :, :].copy()
    t3_valid = t3[:, :0, :, :].copy()
    # M = 1
    M = in_shape1[2]
    for offset, valid_len in enumerate(valid_len_list):
        t2_ = t2[:, valid_len:valid_len + M, :, :].copy()
        t3_ = t3[:, valid_len:valid_len + M, :, :].copy()
        t2_valid = np.concatenate((t2_valid, t2_), axis=1)
        t3_valid = np.concatenate((t3_valid, t3_), axis=1)
    res_total = rope_q_pref(t1, t2_valid, t3_valid, t1.shape, t2_valid.shape, t3_valid.shape, ele_bytes, attrs)
    new_re = np.reshape(res_total, [in_shape1[0], in_shape1[1], (in_shape1[2] + 15) // 16, 16, 16]).copy()  # tile_num, K', L', L16, K16
    new_trans = np.transpose(new_re, (0, 2, 1, 3, 4)).copy()  # tile_num, L', K', L16, K16
    return new_trans


def rope_k_decoder(t1, t2, t3, t4, in_shape1, in_shape2, in_shape3, in_shape4, valid_len, token_offset, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    t1_ = t1[:, :, token_offset:token_offset + 1, :].copy()
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    if isinstance(t4, np.ndarray):
        pass
    else:
        t4 = np.ndarray(t4)
    t4 = np.reshape(t4, in_shape4)  # tile_num, L', 4, L16, K16
    t2 = t2[:, :, :t1.shape[1], :].copy()
    t3 = t3[:, :, :t1.shape[1], :].copy()
    if 'rope_batch' in attrs:
        if attrs['rope_batch'] >= 2:
            t2_ = t2[:, valid_len:, :, :].copy()
            t3_ = t3[:, valid_len:, :, :].copy()
        else:
            t2_ = t2[:, :, valid_len:, :].copy()
            t3_ = t3[:, :, valid_len:, :].copy()
    else:
        t2_ = t2[:, :, valid_len:, :].copy()
        t3_ = t3[:, :, valid_len:, :].copy()
    res_ = rope_q_pref(t1_, t2_, t3_, t1_.shape, t2_.shape, t3_.shape, ele_bytes, attrs)  # tile_num, K', 1, K16
    new_k_trans = vconcat(t4, res_, in_shape4, t1_.shape, valid_len, ele_bytes, attrs)
    return new_k_trans


def rope_k_decoder_batch(t1, t2, t3, t4_list, in_shape1, in_shape2, in_shape3, in_shape4, valid_len_list, token_offset, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    t1_ = t1[:, :, token_offset:token_offset + 1, :].copy()
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)

    res_total = []
    res_ = rope_q_decoder_batch(t1, t2, t3, in_shape1, in_shape2, in_shape3, valid_len_list, ele_bytes, attrs)
    for i, valid_len in enumerate(valid_len_list):
        res_slice = res_[:, :, i:i + 1, :].copy()
        res = vconcat(t4_list[i], res_slice, in_shape4, t1_.shape, valid_len, ele_bytes, attrs).copy()
        res_total.append(res)
    return res_total


def rope_k_deriv(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    t1_trans = np.transpose(t1, (0, 2, 1, 3, 4)).copy()  # tile_num, M', K', M16, K16 -> tile_num, K', M', M16, K16
    t1_re = np.reshape(t1_trans, [in_shape1[0], in_shape1[2], in_shape1[1] * in_shape1[3], in_shape1[4]])
    res = rope_q_pref(t1_re, t2, t3, t1_re.shape, in_shape2, in_shape3, ele_bytes, attrs)  # tile_num, K', M, K16
    return res


def rope(t1, t2, t3, t4, in_shape1, in_shape2, in_shape3, in_shape4, ele_bytes, attrs):
    """
    ROPE算子 支持单指令/融合指令场景
    Args:
        t1: input_tensor - (tile_num, K_pie, M, 16) Query或Key张量
        t2: cos_cache - (tile_num, MAX, K_pie_pad, 8) 预计算的余弦值表
            K_pie_pad是K_pie的8对齐，保证每个position的数据 >= 128B
        t3: sin_cache - (tile_num, MAX, K_pie_pad, 8) 预计算的正弦值表（同上）
        t4: position_id - (tile_num, M) 每个token在序列中的位置索引
        in_shape1: input_tensor的形状
        in_shape2: cos_cache的形状
        in_shape3: sin_cache的形状
        in_shape4: position_id的形状
        ele_bytes: 元素字节数（2 for bf16/fp16, 4 for fp32）
        attrs: 属性字典
    
    Returns:
        output_tensor - (tile_num, K_pie, M, 16) ROPE后的数据
    """
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    
    if isinstance(t4, np.ndarray):
        pass
    else:
        t4 = np.ndarray(t4)
    t4 = np.reshape(t4, in_shape4)
    
    tile_num, K_pie, M, K16 = in_shape1
    
    pos_indices = t4.astype(np.int32)  # (tile_num, M)
    t2_trans = np.transpose(t2, (0, 2, 1, 3))  # (tile_num, K_pie_pad, MAX, 8)
    t3_trans = np.transpose(t3, (0, 2, 1, 3))  # (tile_num, K_pie_pad, MAX, 8)
    
    cos_gathered = np.zeros((tile_num, K_pie, M, 8), dtype=t2.dtype)
    sin_gathered = np.zeros((tile_num, K_pie, M, 8), dtype=t3.dtype)
    for tile_idx in range(tile_num):
        for m_idx in range(M):
            pos = int(pos_indices[tile_idx, m_idx])
            # gather：只取前K_pie个，对应实际的K_pie维度
            cos_gathered[tile_idx, :, m_idx, :] = t2_trans[tile_idx, :K_pie, pos, :]  # (tile_num, K_pie, M, 8)
            sin_gathered[tile_idx, :, m_idx, :] = t3_trans[tile_idx, :K_pie, pos, :]  # (tile_num, K_pie, M, 8)
    
    
    if ele_bytes == 4:
        # FP32路径
        x = t1[:, :, :, :]
        x1 = x[:, :, :, :K16 // 2].copy()  # t1 (tile_num, K_pie, M, 16) -> x1 (tile_num, K_pie, M, 8)
        x2 = x[:, :, :, K16 // 2:K16].copy()  # t1 (tile_num, K_pie, M, 16) -> x2 (tile_num, K_pie, M, 8)
        cos1 = cos_gathered[:, :, :, :].copy()  # (tile_num, K_pie, M, 8)
        sin1 = sin_gathered[:, :, :, :].copy()  # (tile_num, K_pie, M, 8)
    else:
        # BF16路径
        x = bf16skl.bf16tofp32(t1)[:, :, :, :]
        x1 = x[:, :, :, :K16 // 2].copy()  # (tile_num, K_pie, M, 8)
        x2 = x[:, :, :, K16 // 2:K16].copy()  # (tile_num, K_pie, M, 8)
        cos1 = bf16skl.bf16tofp32(cos_gathered[:, :, :, :].copy())  # (tile_num, K_pie, M, 8)
        sin1 = bf16skl.bf16tofp32(sin_gathered[:, :, :, :].copy())  # (tile_num, K_pie, M, 8)
    
    # ROPE: x1' = x1*cos - x2*sin, x2' = x2*cos + x1*sin
    x1_cos = np.multiply(x1, cos1)
    x2_cos = np.multiply(x2, cos1)
    x1_sin = np.multiply(x1, sin1)
    x2_sin = np.multiply(x2, sin1)
    
    if 'deriv' in attrs and attrs['deriv'] == 1:
        res1 = x1_cos + x2_sin
        res2 = x2_cos - x1_sin
    else:
        res1 = x1_cos - x2_sin
        res2 = x2_cos + x1_sin
    
    # (tile_num, K_pie, M, 8) -> (tile_num, K_pie, M, 16)  将res1和res2在axis=1（K_pie维度后）concatenate
    res1_re = np.reshape(res1, [tile_num, 1, K_pie, M, 8]).copy()  # (tile_num, 1, K_pie, M, 8)
    res2_re = np.reshape(res2, [tile_num, 1, K_pie, M, 8]).copy()  # (tile_num, 1, K_pie, M, 8)
    res_tmp_ = np.concatenate((res1_re, res2_re), axis=1).copy()  # (tile_num, 2, K_pie, M, 8)
    
    # 处理数据类型转换（fp8或bf16）
    if 'cast_type' in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        if 'cast_bias' in attrs:
            fp8_e_bias = attrs["cast_bias"]
        else:
            fp8_e_bias = (1 << (fp8_e_len - 1)) - 1
        res_tmp = fp32_to_fp8(res_tmp_, fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        if ele_bytes == 4:
            res_tmp = res_tmp_
        else:
            res_tmp = bf16skl.fp32tobf16(res_tmp_)
    
    res_ = np.transpose(res_tmp, (0, 2, 3, 1, 4)).copy()  # (tile_num, K_pie, M, 2, 8)
    res = np.reshape(res_, in_shape1).copy()  # (tile_num, K_pie, M, 16)
    
    return res


def rope_online(t1, t2, t3, in_shape1, in_shape2, in_shape3, ele_bytes, attrs):
    """
    ROPE Online算子 - cos/sin已按序列顺序排列，无需position_id索引
    
    Args:
        t1: input_tensor - (tile_num, K_pie, M, 16) Query或Key张量
        t2: cos - (tile_num, M, K_pie_pad, 8) 预计算的余弦值，M维度与input匹配
        t3: sin - (tile_num, M, K_pie_pad, 8) 预计算的正弦值，M维度与input匹配
        in_shape1: input_tensor的形状
        in_shape2: cos的形状
        in_shape3: sin的形状
        ele_bytes: 元素字节数（2 for bf16/fp16, 4 for fp32）
        attrs: 属性字典
    
    Returns:
        output_tensor - (tile_num, K_pie, M, 16) ROPE后的数据
    """
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    
    if isinstance(t3, np.ndarray):
        pass
    else:
        t3 = np.ndarray(t3)
    t3 = np.reshape(t3, in_shape3)
    
    tile_num, K_pie, M, K16 = in_shape1
    _, M_cs, K_pad, K8 = in_shape2
    
    # cos/sin shape: (tile_num, M, K_pad, 8) -> transpose to (tile_num, K_pad, M, 8)
    t2_trans = np.transpose(t2, (0, 2, 1, 3))  # (tile_num, K_pad, M, 8)
    t3_trans = np.transpose(t3, (0, 2, 1, 3))  # (tile_num, K_pad, M, 8)
    
    # 直接取前K_pie个，对应实际的K_pie维度（无需gather）
    cos_data = t2_trans[:, :K_pie, :, :].copy()  # (tile_num, K_pie, M, 8)
    sin_data = t3_trans[:, :K_pie, :, :].copy()  # (tile_num, K_pie, M, 8)
    
    if ele_bytes == 4:
        # FP32路径
        x = t1[:, :, :, :]
        x1 = x[:, :, :, :K16 // 2].copy()  # (tile_num, K_pie, M, 8)
        x2 = x[:, :, :, K16 // 2:K16].copy()  # (tile_num, K_pie, M, 8)
        cos1 = cos_data[:, :, :, :].copy()  # (tile_num, K_pie, M, 8)
        sin1 = sin_data[:, :, :, :].copy()  # (tile_num, K_pie, M, 8)
    else:
        # BF16路径
        x = bf16skl.bf16tofp32(t1)[:, :, :, :]
        x1 = x[:, :, :, :K16 // 2].copy()  # (tile_num, K_pie, M, 8)
        x2 = x[:, :, :, K16 // 2:K16].copy()  # (tile_num, K_pie, M, 8)
        cos1 = bf16skl.bf16tofp32(cos_data[:, :, :, :].copy())  # (tile_num, K_pie, M, 8)
        sin1 = bf16skl.bf16tofp32(sin_data[:, :, :, :].copy())  # (tile_num, K_pie, M, 8)
    
    # ROPE计算: x1' = x1*cos - x2*sin, x2' = x2*cos + x1*sin
    x1_cos = np.multiply(x1, cos1)
    x2_cos = np.multiply(x2, cos1)
    x1_sin = np.multiply(x1, sin1)
    x2_sin = np.multiply(x2, sin1)
    
    if 'deriv' in attrs and attrs['deriv'] == 1:
        res1 = x1_cos + x2_sin
        res2 = x2_cos - x1_sin
    else:
        res1 = x1_cos - x2_sin
        res2 = x2_cos + x1_sin
    
    # 合并结果: (tile_num, K_pie, M, 8) -> (tile_num, K_pie, M, 16)
    res1_re = np.reshape(res1, [tile_num, 1, K_pie, M, 8]).copy()  # (tile_num, 1, K_pie, M, 8)
    res2_re = np.reshape(res2, [tile_num, 1, K_pie, M, 8]).copy()  # (tile_num, 1, K_pie, M, 8)
    res_tmp_ = np.concatenate((res1_re, res2_re), axis=1).copy()  # (tile_num, 2, K_pie, M, 8)
    
    # 处理数据类型转换（fp8或bf16）
    if 'cast_type' in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        if 'cast_bias' in attrs:
            fp8_e_bias = attrs["cast_bias"]
        else:
            fp8_e_bias = (1 << (fp8_e_len - 1)) - 1
        res_tmp = fp32_to_fp8(res_tmp_, fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        if ele_bytes == 4:
            res_tmp = res_tmp_
        else:
            res_tmp = bf16skl.fp32tobf16(res_tmp_)
    
    res_ = np.transpose(res_tmp, (0, 2, 3, 1, 4)).copy()  # (tile_num, K_pie, M, 2, 8)
    res = np.reshape(res_, in_shape1).copy()  # (tile_num, K_pie, M, 16)
    
    return res


def embedding(in_arr, in_shape, out_shape, table_arr, table_shape):
    out_arr_ = gather(in_arr, [in_shape[0], 1, *in_shape[1:]], [in_shape[0], 1, out_shape[2], *in_shape[2:]], table_arr, table_shape)
    out_arr_ = np.reshape(out_arr_, [out_shape[0], out_shape[2], in_shape[2] // out_shape[3], out_shape[3]]).copy()
    out_arr = np.transpose(out_arr_, (0, 2, 1, 3)).copy()  # 64,M,64 -> 64,4,M,16
    out_arr_depad = np.delete(out_arr, np.s_[out_shape[1]:out_arr.shape[1]:1], 1)
    return out_arr_depad


def dynamic_embedding(in_arr, in_shape, out_shape, table_arr, table_shape):
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    if isinstance(table_arr, np.ndarray):
        pass
    else:
        table_arr = np.ndarray(table_arr)
    table_arr = np.reshape(table_arr, table_shape)
    out_arr_ = []
    for i in range(in_arr.shape[0]):
        in_arr_ = in_arr[i:i + 1, :, :].copy()
        table_arr_ = table_arr[i:i + 1, :].copy()
        gather_arr_ = gather(in_arr_, [*in_shape[1:]], table_arr_).copy()
        out_arr_.append(gather_arr_)
    out_arr_ = np.array(out_arr_)
    return out_arr_


def vconcat(t1, t2, in_shape1, in_shape2, valid_len, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    if isinstance(t2, np.ndarray):
        pass
    else:
        t2 = np.ndarray(t2)
    t2 = np.reshape(t2, in_shape2)
    batch = True
    if 'rope_batch' in attrs:
        if attrs['rope_batch'] == 0:
            batch = False
    if batch:
        valid_len = valid_len % 16

    past_v_ = np.transpose(t1, (0, 2, 1, 3, 4)).copy()
    past_v = np.reshape(past_v_, (in_shape1[0], in_shape1[2], in_shape1[1] * in_shape1[3], in_shape1[4])).copy()
    valid_v = past_v[:, :, :valid_len, :].copy()  # tile_num, K', real L, K16
    new_v = np.concatenate((valid_v, t2), axis=2).copy()  # tile_num, K', L+1, K16
    pad_v = past_v[:, :, valid_len + 1:, :].copy()
    new_v_pad = np.concatenate((new_v, pad_v), axis=2).copy()
    # new_v_pad = np.pad(
    #     new_v, [[0, 0], [0, 0], [0, (16 - (valid_len + 1) % 16) % 16], [0, 0]],
    #     'constant',
    #     constant_values=0).copy()  # pad L+1 to 16 multi
    new_v_re = np.reshape(new_v_pad, [in_shape1[0], in_shape1[2], (valid_len + 1 + 15) // 16, 16, 16]).copy()  # tile_num, 4, (L+1)', L16, K16
    new_v_trans = np.transpose(new_v_re, (0, 2, 1, 3, 4)).copy()  # tile_num, (L+1)', 4, L16, K16
    return new_v_trans


def vconcat_batch(t1, t2_list, in_shape1, in_shape2, valid_len_list, ele_bytes, attrs):
    if isinstance(t1, np.ndarray):
        pass
    else:
        t1 = np.ndarray(t1)
    t1 = np.reshape(t1, in_shape1)
    t1_ = t1[:, :, 0:1, :].copy()

    res_total = []
    for i, valid_len in enumerate(valid_len_list):
        res_slice = t1[:, :, i:i + 1, :].copy()
        res = vconcat(t2_list[i], res_slice, in_shape2, t1_.shape, valid_len, ele_bytes, attrs)
        res_total.append(res)
    return res_total


def concat(in_arr_l, in_tensor_l, out_shape, attrs):
    axis = attrs['axis']
    if "concat_valid_len" in attrs:
        assert 'concat_valid_value' in attrs
        for i in range(len(in_arr_l)):
            in_arr_l[i] = np.delete(in_arr_l[i], np.s_[attrs['concat_valid_value'][i]:in_arr_l[i].shape[axis]:1], axis).copy()
    out_arr = in_arr_l[0]
    for i in range(len(in_tensor_l) - 1):
        out_arr = np.concatenate((out_arr, in_arr_l[i + 1]), axis).copy()
    if "concat_valid_len" in attrs:
        pads = [([0] * 2) for i in range(len(in_arr_l[i].shape))]
        pads[axis][1] = out_shape[axis] - out_arr.shape[axis]
        out_arr = np.pad(out_arr, pads, 'constant', constant_values=str(0)).copy()
    return out_arr


def slicer(in_arr, in_shape, attrs):
    starts = attrs['starts'][0]
    ends = attrs['ends'][0]
    steps = attrs['steps'][0]
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    out_arr = in_arr.copy()
    out_arr = out_arr[:, starts:ends:steps, :]
    return out_arr


def resize_near_tnhc0wc16(ori_data, in_shape, out_shape):
    data = ori_data.reshape(in_shape)
    out = np.repeat(data, out_shape[2] // in_shape[2], 2)
    out = np.repeat(out, out_shape[4] // in_shape[4], 4)
    return out


def pad(in_arr, in_shape, attrs):
    if isinstance(in_arr, np.ndarray):
        pass
    else:
        in_arr = np.ndarray(in_arr)
    in_arr = np.reshape(in_arr, in_shape)
    if 'pad_value' in attrs:
        pad_value = attrs['pad_value']
    else:
        pad_value = 0
    pads = attrs['pads']
    out_arr = np.pad(in_arr, pads, 'constant', constant_values=str(pad_value))
    return out_arr

