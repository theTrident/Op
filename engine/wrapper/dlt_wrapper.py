import numpy as np
from AGOPS.utility import SHArray, SHType
from AGOPS.engine.core import dlt_core, read_data, write_data_to_bin
from AGOPS.utility import fp32_to_fp8
from AGOPS.lib import bf16skl


def rope_q(in_list, out_list, attrs=None):
    t1 = in_list[0].from_bin().get_value_as_ndarray()
    t2 = in_list[1].from_bin().get_value_as_ndarray()
    t3 = in_list[2].from_bin().get_value_as_ndarray()

    stage_flag = in_list[-1].from_bin().get_value_as_ndarray()
    if stage_flag[0] != 0:
        # valid_len = in_list[-2].value._array
        valid_len = in_list[-2].from_bin().get_value_as_ndarray()
    
    if stage_flag[0] == 0:
        t_out = dlt_core.rope_q_pref(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape, in_list[0].ele_bytes, attrs)
    elif stage_flag[0] == 2:
        t_out = dlt_core.rope_q_chunk_pref(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape, valid_len, in_list[0].ele_bytes, attrs)
    else:
        t_out = dlt_core.rope_q_decoder_batch(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape, valid_len,
                                            in_list[0].ele_bytes, attrs)

    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def rope_k(in_list, out_list, attrs=None):
    # rope_k_batch
    t1 = in_list[0].from_bin().get_value_as_ndarray()
    t2 = in_list[1].from_bin().get_value_as_ndarray()
    t3 = in_list[2].from_bin().get_value_as_ndarray()
    t4 = in_list[3].from_bin().get_value_as_ndarray()
    stage_flag = in_list[-1].from_bin().get_value_as_ndarray()

    token_offset = [0]

    if stage_flag[0] == 1:
        valid_len = in_list[-2].value._array
        if isinstance(t4, np.ndarray):
            pass
        else:
            t4 = np.ndarray(t4)
        t4 = np.reshape(t4, in_list[3].shape)
        t4_list = np.split(t4, in_list[3].shape[1], axis=1)
        t_out_ = dlt_core.rope_k_decoder_batch(t1, t2, t3, t4_list, in_list[0].shape, in_list[1].shape, in_list[2].shape,
                                              [in_list[0].shape[0], 1, in_list[0].shape[1], 16, 16], valid_len, token_offset[0], in_list[0].ele_bytes,
                                              attrs)
        t_out = np.concatenate(t_out_, axis=1)
    elif stage_flag[0] == 2:
        valid_len = in_list[-2].value._array
        t_out = dlt_core.rope_k_chunk_prefill(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape, valid_len, in_list[0].ele_bytes,
                                               attrs)
    else:
        t_out = dlt_core.rope_k_pref(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape, in_list[0].ele_bytes, attrs)

    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def trans_concat(in_list, out_list, attrs=None):
    # trans_concat_batch
    new_data = in_list[0].from_bin().get_value_as_ndarray()
    old_data = in_list[1].from_bin().get_value_as_ndarray()
    stage_flag = in_list[-1].from_bin().get_value_as_ndarray()

    if 'cast_type' in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        if 'cast_bias' in attrs:
            fp8_e_bias = attrs["cast_bias"]
        else:
            fp8_e_bias = (1 << (fp8_e_len - 1)) - 1
        new_data = bf16skl.bf16tofp32(new_data)
        new_data = fp32_to_fp8(new_data, fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)

    if stage_flag[0] == 1:
        # valid_len = in_list[-2].value._array
        valid_len = in_list[-2].from_bin().get_value_as_ndarray()[:in_list[-2].shape[1]]
        if isinstance(old_data, np.ndarray):
            pass
        else:
            old_data = np.ndarray(old_data)
        old_data = np.reshape(old_data, in_list[1].shape)
        old_data_list = np.split(old_data, in_list[1].shape[1], axis=1)
        t_out_ = dlt_core.vconcat_batch(new_data, old_data_list, in_list[0].shape, [in_list[0].shape[0], 1, in_list[0].shape[1], 16, 16], valid_len,
                                       in_list[0].ele_bytes, attrs)
        t_out = np.concatenate(t_out_, axis=1)
    else:
        out_data = dlt_core.trans(new_data, [in_list[0].shape[0], in_list[0].shape[1], in_list[0].shape[2] // 16, 16 * in_list[0].shape[3]],
                                  [0, 2, 1, 3])
        t_out = np.reshape(out_data, [in_list[0].shape[0], in_list[0].shape[2] // 16, in_list[0].shape[1], 16, in_list[0].shape[3]]).copy()
    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def gather(in_list, out_list, attrs=None):
    i_list = read_data(in_list, use_torch=False)
    out_l = []
    for i in range(out_list[0].shape[0]):
        out = np.take(i_list[0][i], i_list[1][i], axis=attrs['axis']-1).copy()
        out_l.append(out)
    out_data = np.array(out_l).reshape(out_list[0].shape).copy()
    write_data_to_bin(out_data, out_list[0])


def concat(in_list, out_list, attrs=None):
    data_l = read_data(in_list, use_torch=False)
    out_data = dlt_core.concat(data_l, in_list, out_list[0].shape, attrs)
    write_data_to_bin(out_data, out_list[0])


def embedding(in_list, out_list, attrs=None):
    data = in_list[0].from_bin().get_value_as_ndarray()
    ids = in_list[1].from_bin().get_value_as_ndarray()
    out_data = dlt_core.embedding(data, in_list[0].shape, out_list[0].shape,
                                ids, in_list[1].shape)
    out_list[0].value = SHArray.from_ndarray(out_data, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def rope_q_fused(in_list, out_list, attrs=None):
    t1 = in_list[0].from_bin().get_value_as_ndarray()
    t2 = in_list[1].from_bin().get_value_as_ndarray()
    t3 = in_list[2].from_bin().get_value_as_ndarray()
    valid_len_list = in_list[3].from_bin().get_value_as_ndarray()
    token_len_list = in_list[4].from_bin().get_value_as_ndarray()

    stage_flags = in_list[-1].from_bin().get_value_as_ndarray()

    t_out = dlt_core.rope_q_fuse(t1, t2, t3, in_list[0].shape, in_list[1].shape, in_list[2].shape,
                                 token_len_list, stage_flags, valid_len_list, in_list[0].ele_bytes, attrs)

    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def rope_k_fused(in_list, out_list, attrs=None):
    """
    融合的K ROPE算子的CPU实现（用于生成golden数据）
    
    输入张量：
        0: key [tile_num, K_, total_seq_len, 16]
        1: cos [tile_num, MAX, K_pad, 8]
        2: sin [tile_num, MAX, K_pad, 8]
        3: valid_len_ids [tile_num, total_seq_len]
        4: batch_valid_lens [1, batch_size]
        5: batch_stage_flags [1, batch_size]
    输出张量：
        0: rotated key [tile_num, 1, total_seq_len//16, K_, 16, 16] (6D format)
    """
    t1 = in_list[0].from_bin().get_value_as_ndarray()  # key
    t2 = in_list[1].from_bin().get_value_as_ndarray()  # cos
    t3 = in_list[2].from_bin().get_value_as_ndarray()  # sin
    # in_list[3] 是 valid_len_ids，用于decoder场景
    token_len_list = in_list[4].from_bin().get_value_as_ndarray()  # batch_valid_lens (每个batch的token长度)
    stage_flags = in_list[-1].from_bin().get_value_as_ndarray()  # batch_stage_flags
    
    # valid_len_list: 对于prefill是0，对于decoder是past_valid_len
    # 在prefill only场景，valid_len_list可以全为0
    valid_len_list = np.zeros_like(token_len_list)
    
    # 调用 rope_k_fuse_concat，直接返回 6D 数组
    # 输出格式: [tile_num, 1, total_M', K_, 16, 16]
    t_out = dlt_core.rope_k_fuse_concat(t1, t2, t3,
                                        in_list[0].shape, in_list[1].shape, in_list[2].shape,
                                        token_len_list, stage_flags, valid_len_list, 
                                        in_list[0].ele_bytes, attrs)
    
    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def trans_cache(in_list, out_list, attrs=None):
    t1 = in_list[0].from_bin().get_value_as_ndarray().reshape(in_list[0].shape)
    t2 = in_list[2].from_bin().get_value_as_ndarray().reshape(in_list[2].shape)
    if 'cast_type' in attrs and attrs["cast_type"] in ["f8E4M3", "f8E3M4"]:
        fp8_cast = True
        cache_dtype = np.int8
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        if in_list[0].dtype == SHType.bf16:
            t1 = bf16skl.bf16tofp32(t1)
        t1 = fp32_to_fp8(t1, fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        fp8_cast = False
        cache_dtype = t1.dtype
    out_data = np.zeros(out_list[0].shape, dtype=cache_dtype)
    _, page_num, page_size_, _, _, _ = out_list[0].shape
    page_size = page_size_ * 16
    slot_mapping = t2[0]
    for i in range(len(slot_mapping)):
        slot_id = slot_mapping[i]
        if slot_id < 0:
            break
        page_idx = slot_id // page_size
        page_offset = slot_id % page_size
        page_offset_h = page_offset // 16
        page_offset_l = page_offset % 16
        out_data[:,page_idx, page_offset_h, :, page_offset_l, :] = t1[:, :, i, :]
    out_list[0].value = SHArray.from_ndarray(out_data, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def rope(in_list, out_list, attrs=None):
    t1 = in_list[0].from_bin().get_value_as_ndarray()  # input_tensor
    t2 = in_list[1].from_bin().get_value_as_ndarray()  # cos_cache
    t3 = in_list[2].from_bin().get_value_as_ndarray()  # sin_cache
    t4 = in_list[3].from_bin().get_value_as_ndarray()  # position_id
    
    t_out = dlt_core.rope(t1, t2, t3, t4,
                          in_list[0].shape, in_list[1].shape, in_list[2].shape, in_list[3].shape,
                          in_list[0].ele_bytes, attrs)
    
    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')


def lm_slice(in_list, out_list, attrs=None):
    i_list = read_data(in_list, use_torch=False)
    hidden_states = i_list[0]   # (tile, k', token_len, k16)
    logits_indices = i_list[1]  # (tile, batch_size)

    tile_num = out_list[0].shape[0]
    batch_size = in_list[1].shape[1]

    out_l = []
    for t in range(tile_num):
        indices = logits_indices[t].astype(np.intp)
        out = np.take(hidden_states[t], indices, axis=1).copy()
        out_l.append(out)
    out_data = np.array(out_l).reshape(out_list[0].shape).copy()
    write_data_to_bin(out_data, out_list[0])


def rope_online(in_list, out_list, attrs=None):
    t1 = in_list[0].from_bin().get_value_as_ndarray()  # input_tensor
    t2 = in_list[1].from_bin().get_value_as_ndarray()  # cos
    t3 = in_list[2].from_bin().get_value_as_ndarray()  # sin
    
    t_out = dlt_core.rope_online(t1, t2, t3,
                                 in_list[0].shape, in_list[1].shape, in_list[2].shape,
                                 in_list[0].ele_bytes, attrs)
    
    out_list[0].value = SHArray.from_ndarray(t_out, out_list[0].dtype)
    out_list[0].to_bin('_gt')