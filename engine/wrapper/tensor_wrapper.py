import torch
import torch.nn.functional as F
import numpy as np
from AGOPS.lib import bf16skl
from AGOPS.engine.core import read_data, write_data_to_bin, flash_mla, flash_attention
from AGOPS.utility.data import (
    npu_feature_to_torch,
    npu_batch_weight_trans,
    torch_feature_to_npu,
)
from AGOPS.utility import SHType, lut_compute, fp8_to_fp32

if torch.cuda.is_available():
    import DB500_CUDAOPS


def tkmk16tomk(ndarray):
    m = ndarray.shape[2]
    n1 = ndarray.transpose(2, 0, 1, 3)
    n2 = n1.reshape(m, -1)
    return n2


def ttnkn16k16tonk(ndarray):
    t, gn, nh, kh, n16, k16 = ndarray.shape
    g = t // gn
    na = ndarray.reshape(t, gn, nh, g, kh // g, n16, k16)
    nb = na.transpose(0, 1, 3, 2, 4, 5, 6)
    ndarray = nb.reshape(t, t, nh, -1, n16, k16)
    # ndarray = restore_noc_sch_weight(ndarray, g)
    reorder_nd = []
    k_idx = [_ for _ in range(t)]
    for i in range(t):
        reorder_nd.append(ndarray[i : i + 1, k_idx])
        k_idx = k_idx[-1:] + k_idx[:-1]
    n1 = np.concatenate(tuple(reorder_nd), axis=0)
    n2 = n1.transpose(0, 2, 4, 1, 3, 5)
    n3 = n2.reshape(-1, gn * kh * k16)
    return n3


def tt2nkn16k16tonk(ndarray, n_tile_len=None, n_tile_num=None):
    t, tk, nh, kh, n16, k16 = ndarray.shape
    if n_tile_len and n_tile_num > 1:
        assert tk % n_tile_num == 0
        tk = tk // n_tile_num
        left_nds = []
        right_nds = []
        for i in range(n_tile_num):
            left_nds.append(ndarray[:, i * tk : (i + 1) * tk, 0:n_tile_len])
            right_nds.append(
                ndarray[:, i * tk : (i + 1) * tk, n_tile_len : 2 * n_tile_len]
            )
        left_nd = np.concatenate(left_nds, axis=2)
        right_nd = np.concatenate(right_nds, axis=2)
    else:
        left_nd = ndarray[:, :, : nh // 2]
        right_nd = ndarray[:, :, nh // 2 : nh]
    reorder_left = ttnkn16k16tonk(left_nd)
    reorder_right = ttnkn16k16tonk(right_nd)
    n1 = np.concatenate((reorder_left, reorder_right), axis=0)
    return n1


def mntotnmn16(ndarray, tile_map):
    tile_num = tile_map.tile_num
    m, n = ndarray.shape
    t1 = ndarray.reshape(m, tile_num, -1, 16)
    t2 = t1.transpose(1, 2, 0, 3)
    return t2


def pergroup_int2float(ndarray, param):
    ori_shape = ndarray.shape
    ndarray = ndarray.reshape(-1, 16, 16)
    param = param.reshape(-1)
    n, n16, k16 = ndarray.shape
    out = np.zeros(ndarray.shape, np.float32)
    for i in range(n):
        n1 = ndarray[i]
        z = param[i] >> 24
        q = param[i] >> 16 & 0xFF
        s = param[i] & 0xFFFF
        n2 = n1.astype(np.float32)
        n3 = n2 + z
        n4 = np.clip(n3, -(2**8), 2**8 - 1)
        n5 = n4 * s
        n6 = np.clip(n5, -(2**24), 2**24 - 1)
        n7 = n6 / 2**q
        out[i] = n7
    out = bf16skl.fp32tobf16_round(out.copy()).reshape(ori_shape)
    return out


def restore_noc_sch_weight(ndarray, group_len):
    t, _, nh, kh, n16, k16 = ndarray.shape
    group_num = t // group_len
    assert t % group_len == 0
    assert group_num % 2 == 0
    restore_list = []
    for i in range(group_num // 2):
        for j in range(group_len):
            restore_list.append(
                ndarray[:, 2 * i * group_len + j : 2 * i * group_len + j + 1]
            )
            restore_list.append(
                ndarray[
                    :, (2 * i + 1) * group_len + j : (2 * i + 1) * group_len + j + 1
                ]
            )
    restore_weight = np.concatenate(restore_list, axis=1)
    return restore_weight


def gemm(tensor_list, out_list, attrs):
    if attrs["mode"] == "full":
        return full_collect_gemm(tensor_list, out_list, attrs)
    if attrs["mode"] == "out_round":
        return out_round_gemm(tensor_list, out_list, attrs)
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    if "weight_quant_mode" in attrs and attrs["weight_quant_mode"] == 1:
        weight_data = pergroup_int2float(
            in_list[1].reshape(tensor_list[1].shape),
            in_list[-1].reshape(tensor_list[-1].shape),
        )
    elif "cast_type" in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        weight_data = fp8_to_fp32(in_list[1], fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        weight_data = in_list[1]
    if "n_tile_num" in attrs and attrs["n_tile_num"] > 1:
        weight_n_list = []
        tile_k = weight_data.shape[1] // attrs["n_tile_num"]
        for i in range(attrs["n_tile_num"]):
            weight_n_list.append(weight_data[:, i * tile_k : (i + 1) * tile_k])
        weight_data = np.concatenate(weight_n_list, axis=2)
    weight = torch.tensor(ttnkn16k16tonk(weight_data), dtype=torch.float32)
    if "bias" in attrs and attrs["bias"]:
        bias = torch.tensor(in_list[2].flatten(), dtype=torch.float32)
    else:
        bias = None
    out = F.linear(feature, weight, bias)
    out = out.numpy()
    if "act_fn" in attrs:
        if tensor_list[0].dtype == SHType.fp16:
            lut_type = "fp16"
        elif tensor_list[0].dtype == SHType.bf16:
            lut_type = "bf16"
        else:
            assert False
        out = lut_compute(out, lut_type, lut_type, attrs["act_fn"])
    out = mntotnmn16(out, out_list[0].tile_map)
    write_data_to_bin(out.copy(), out_list[0])


def mlp_fused_gemm(tensor_list, out_list, attrs):
    if attrs["mode"] == "full":
        return full_collect_mlp_fused_gemm(tensor_list, out_list, attrs)
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    if "weight_quant_mode" in attrs and attrs["weight_quant_mode"] == 1:
        weight_data = pergroup_int2float(
            in_list[1].reshape(tensor_list[1].shape),
            in_list[-2].reshape(tensor_list[-2].shape),
        )
    elif "cast_type" in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        weight_data = fp8_to_fp32(in_list[1], fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        weight_data = in_list[1]
    if "n_tile_len" in attrs:
        n_tile_len = attrs["n_tile_len"]
        n_tile_num = attrs["n_tile_num"]
    else:
        n_tile_num = None
        n_tile_len = None
    weight = torch.tensor(
        tt2nkn16k16tonk(weight_data, n_tile_len, n_tile_num), dtype=torch.float32
    )
    if "bias" in attrs and attrs["bias"]:
        bias = torch.tensor(
            in_list[2].reshape(in_list[2].shape[0], 2, -1).transpose(1, 0, 2).flatten(),
            dtype=torch.float32,
        )
    else:
        bias = None
    out = F.linear(feature, weight, bias)
    out = out.numpy()
    sum_n = out.shape[1]
    left_out = out[:, 0 : sum_n // 2]
    swish_out = lut_compute(left_out, "bf16", "bf16", "gelu")
    # swish_out = F.gelu(torch.tensor(left_out))
    # swish_out = swish_out.numpy()
    right_out = out[:, sum_n // 2 : sum_n]
    out = swish_out * right_out
    out = mntotnmn16(out, out_list[0].tile_map)
    write_data_to_bin(out.copy(), out_list[0])


def tkmk16totmk(ndarray):
    t, _, m, _ = ndarray.shape
    n1 = ndarray.transpose(0, 2, 1, 3)
    n2 = n1.reshape(t, m, -1)
    return n2


def t1nkn16k16totkn(ndarray):
    t, _, nh, kh, n16, k16 = ndarray.shape
    n1 = ndarray.transpose(0, 3, 5, 1, 2, 4)
    n2 = n1.reshape(t, kh * k16, nh * n16)
    return n2


def tmntotnmn16(ndarray):
    t, m, n = ndarray.shape
    t1 = ndarray.reshape(t, m, -1, 16)
    t2 = t1.transpose(0, 2, 1, 3)
    return t2


def pertile_gemm(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16totmk(in_list[0]), dtype=torch.float32)
    weight_data = in_list[1]
    weight = torch.tensor(t1nkn16k16totkn(weight_data), dtype=torch.float32)
    if "has_bais" in attrs and attrs["has_bias"]:  # TODO
        bias = torch.tensor(in_list[2], dtype=torch.float32)
    else:
        bias = None
    out = torch.bmm(feature, weight)
    out = tmntotnmn16(out.numpy())
    write_data_to_bin(out.copy(), out_list[0])


def ttntknhkhn16k162nk(data):
    t, tn, tk, nh, kh, nl, kl = data.shape
    each_kh = kh // t
    assert kh % t == 0, f"kn={kh}, t={t}"
    outer_list = []
    for i in range(t):
        inner_list = []
        for j in range(tk):
            inner_list.append(data[:, :, j : j + 1, :, i * each_kh : (i + 1) * each_kh])
        outer_list.append(np.concatenate(inner_list, axis=4))
    data = np.concatenate(outer_list, axis=4)
    data = data.transpose(0, 1, 3, 5, 2, 4, 6)
    data = data.reshape(-1, tk * kh * kl)
    return data


def full_collect_gemm(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    if "weight_quant_mode" in attrs and attrs["weight_quant_mode"] == 1:
        weight_data = pergroup_int2float(
            in_list[1].reshape(tensor_list[1].shape),
            in_list[-1].reshape(tensor_list[-1].shape),
        )
    elif "cast_type" in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        weight_data = fp8_to_fp32(in_list[1], fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        weight_data = in_list[1]
    weight = ttntknhkhn16k162nk(weight_data)
    if "bias" in attrs and attrs["bias"]:
        bias = torch.tensor(in_list[2].flatten(), dtype=torch.float32)
    else:
        bias = None
    if not torch.cuda.is_available():
        out = F.linear(feature, torch.tensor(weight, dtype=torch.float32), bias)
    else:
        if tensor_list[0].dtype == SHType.bf16:
            feature = feature.to(torch.bfloat16)
            weight = torch.tensor(weight).to(torch.bfloat16)
        elif tensor_list[0].dtype == SHType.fp16:
            feature = feature.to(torch.float16)
            weight = torch.tensor(weight).to(torch.float16)
        else:
            assert 0, "Awaiting support"

        out = DB500_CUDAOPS.linear(feature, weight, bias).float().cpu()

    out = mntotnmn16(out.numpy(), out_list[0].tile_map)
    if "act_fn" in attrs:
        if tensor_list[0].dtype == SHType.fp16:
            lut_type = "fp16"
        elif tensor_list[0].dtype == SHType.bf16:
            lut_type = "bf16"
        else:
            assert False
        out = lut_compute(out, lut_type, lut_type, attrs["act_fn"])
    if out_list[0].dtype == SHType.fp16:
        out = out.astype(np.float16)
    write_data_to_bin(out.copy(), out_list[0])


def tntnkn16k16tonk(data):
    tile, tn, _, nh, kh, n16, k16 = data.shape
    reorder_nd = []
    n_idx = [_ for _ in range(tile)]
    for i in range(tile):
        cur_n_idx = n_idx[-(i + 1) :] + n_idx[: -(i + 1)]
        reorder_nd.append(data[i : i + 1, :, cur_n_idx])
    n1 = np.concatenate(tuple(reorder_nd), axis=0)
    n2 = n1.transpose(1, 2, 3, 5, 0, 4, 6)
    n3 = n2.reshape(-1, tile * kh * k16)
    return n3


def out_round_gemm(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    weight = torch.tensor(tntnkn16k16tonk(in_list[1]), dtype=torch.float32)
    if "bias" in attrs and attrs["bias"]:
        bias = np.sum(in_list[2], axis=0)
        bias = torch.tensor(bias.reshape(-1), dtype=torch.float32)
    else:
        bias = None
    out = F.linear(feature, weight, bias)
    out = mntotnmn16(out.numpy(), out_list[0].tile_map)
    write_data_to_bin(out.copy(), out_list[0])


def broadcast_gemm(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    if "weight_quant_mode" in attrs and attrs["weight_quant_mode"] == 1:
        weight_data = pergroup_int2float(
            in_list[1].reshape(tensor_list[1].shape),
            in_list[-1].reshape(tensor_list[-1].shape),
        )
    elif "cast_type" in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        weight_data = fp8_to_fp32(in_list[1], fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        weight_data = in_list[1]
    weight = weight_data.transpose(0, 1, 3, 5, 2, 4, 6)
    weight = weight.reshape(-1, feature.shape[1])
    if "bias" in attrs and attrs["bias"]:
        bias = torch.tensor(in_list[2].flatten(), dtype=torch.float32)
    else:
        bias = None
    out = F.linear(feature, torch.tensor(weight, dtype=torch.float32), bias)
    out = mntotnmn16(out.numpy(), out_list[0].tile_map)
    if "act_fn" in attrs:
        if tensor_list[0].dtype == SHType.fp16:
            lut_type = "fp16"
        elif tensor_list[0].dtype == SHType.bf16:
            lut_type = "bf16"
        else:
            assert False
        out = lut_compute(out, lut_type, lut_type, attrs["act_fn"])
    if out_list[0].dtype == SHType.fp16:
        out = out.astype(np.float16)
    write_data_to_bin(out.copy(), out_list[0])


def full_collect_mlp_fused_gemm(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list)
    feature = torch.tensor(tkmk16tomk(in_list[0]), dtype=torch.float32)
    if "weight_quant_mode" in attrs and attrs["weight_quant_mode"] == 1:
        weight_data = pergroup_int2float(
            in_list[1].reshape(tensor_list[1].shape),
            in_list[-2].reshape(tensor_list[-2].shape),
        )
    elif "cast_type" in attrs:
        fp8_e_len = int(attrs["cast_type"][3])
        fp8_m_len = int(attrs["cast_type"][5])
        fp8_e_bias = attrs["cast_bias"]
        weight_data = fp8_to_fp32(in_list[1], fp8_e_bias, 8, 23, fp8_e_len, fp8_m_len)
    else:
        weight_data = in_list[1]
    _, _, _, nh, _, _, _ = weight_data.shape
    left_weight = ttntknhkhn16k162nk(weight_data[:, :, :, 0 : nh // 2])
    right_weight = ttntknhkhn16k162nk(weight_data[:, :, :, nh // 2 : nh])
    weight = np.concatenate([left_weight, right_weight], axis=0)
    if "bias" in attrs and attrs["bias"]:
        n = in_list[2].shape[1]
        bias_right, bias_left = in_list[2][:, 0 : n // 2], in_list[2][:, n // 2 :]
        # breakpoint()
        bias = np.concatenate((bias_right, bias_left)).reshape(-1)
        bias = torch.tensor(bias, dtype=torch.float32)
    else:
        bias = None
    out = F.linear(feature, torch.tensor(weight, dtype=torch.float32), bias)
    out = out.numpy()
    sum_n = out.shape[1]
    left_out = out[:, 0 : sum_n // 2]
    if "use_lut" in attrs and attrs["use_lut"] == True:
        swish_out = lut_compute(left_out, "fp32", "fp32", attrs["act_fn"])
    else:
        swish_out = F.silu(torch.tensor(left_out))
        swish_out = swish_out.numpy()
    right_out = out[:, sum_n // 2 : sum_n]
    out = swish_out * right_out
    out = mntotnmn16(out, out_list[0].tile_map)
    write_data_to_bin(out.copy(), out_list[0])


def bmm(tensor_in_list, tensor_out_list, attrs):
    i_list = read_data(tensor_in_list, use_torch=True)
    feature = npu_feature_to_torch(i_list[0], head=4, tile_parallelism=True)
    weight = npu_batch_weight_trans(i_list[1], use_batch=True)
    out = torch.einsum("thmk, thnk->thmn", feature, weight)
    npu_out = torch_feature_to_npu(out, tensor_out_list[0].dtype == SHType.bf16)
    write_data_to_bin(npu_out, tensor_out_list[0])


def mla(tensor_in_list, tensor_out_list, attrs):
    stage_flag = attrs["stage_flag"]
    if stage_flag == 0:
        i_list = read_data(tensor_in_list[:-2], use_torch=True)
    else:
        i_list = read_data(tensor_in_list[:-2], use_torch=False)
    if stage_flag == 0:
        times = (
            tensor_in_list[0].shape[1]
            * tensor_in_list[0].shape[-1]
            // attrs["kv_lora_rank"]
        )
        nope_q = npu_feature_to_torch(i_list[0], head=times, tile_parallelism=True)
        rope_q = npu_feature_to_torch(i_list[1], head=times, tile_parallelism=True)
        m = nope_q.shape[-2]
        pe_cache = npu_batch_weight_trans(i_list[2], use_batch=False).unsqueeze(dim=0)
        kv_cache = npu_batch_weight_trans(i_list[3], use_batch=False).unsqueeze(dim=0)
        attn_mask = torch.unsqueeze(i_list[4][..., : pe_cache.shape[-2]], dim=1)
        if m <= 256:
            first_part_scores = torch.einsum(
                "thmk,xnk->thmn", nope_q, kv_cache[:, :, : attrs["kv_lora_rank"]]
            )
            second_part_scores = torch.einsum(
                "thmk,xnk->thmn", rope_q, pe_cache[:, :, : attrs["qk_rope_head_dim"]]
            )
            scores = (first_part_scores + second_part_scores) * attrs["softmax_scale"]
            masked_scores = scores + attn_mask
            attn_weight = F.softmax(masked_scores, dim=-1)
            out = torch.einsum("thmn,xnk->thmk", attn_weight, kv_cache)
        else:
            out, tmp = flash_mla(
                nope_q,
                rope_q,
                kv_cache,
                pe_cache,
                kv_unit=128,
                mask=attn_mask,
                attrs=attrs,
            )
        out = torch_feature_to_npu(out, tensor_out_list[0].dtype == SHType.bf16)
        write_data_to_bin(out.copy(), tensor_out_list[0])
    else:
        mla_decode(i_list, tensor_out_list, attrs)


def mla_decode(i_list, o_list, attrs):
    batch = attrs["batch"]
    _ = [0] * batch
    _ = [i_list[0][:, :, i : i + 1, :] for i in range(batch)]
    __ = [i_list[1][:, :, i : i + 1, :] for i in range(batch)]
    i_list[0] = _
    i_list[1] = __
    # warning the foloww code is bug
    dim_mod = [(i + 15) // 16 for i in attrs["valid_len"]]
    cumsum_lengths = np.cumsum(dim_mod)
    split_indices = cumsum_lengths[:-1]
    _ = np.split(i_list[2], split_indices, axis=1)
    i_list[2] = _
    _ = np.split(i_list[3], split_indices, axis=1)
    i_list[3] = _

    res_list = []
    pertile_head = (
        i_list[0][0].shape[1] * i_list[0][0].shape[-1] // attrs["kv_lora_rank"]
    )
    for b in range(batch):
        tn, hk, m, lk = i_list[0][b].shape
        nope_q_ = (
            i_list[0][b]
            .reshape(tn, pertile_head, 32, m, 16)
            .transpose(0, 1, 3, 2, 4)
            .reshape(tn, pertile_head, m, 512)
        )
        rope_q_ = (
            i_list[1][b]
            .reshape(tn, pertile_head, 4, m, 16)
            .transpose(0, 1, 3, 2, 4)
            .reshape(tn, pertile_head, m, 64)
        )

        tmp_compressed_kv = i_list[3][b].transpose(0, 1, 3, 2, 4).reshape(1, -1, 512)
        tmp_pe = i_list[2][b].transpose(0, 1, 3, 2, 4).reshape(1, -1, 64)
        compressed_kv = np.tile(
            tmp_compressed_kv.transpose(1, 0, 2).reshape(1, -1, 512), (1, 1, 1)
        )
        pe = np.tile(tmp_pe.transpose(1, 0, 2).reshape(1, -1, 64), (1, 1, 1))
        first_part_scores = np.einsum(
            "thmk,xnk->thmn", nope_q_, compressed_kv[:, :, : attrs["kv_lora_rank"]]
        )
        second_part_scores = np.einsum(
            "thmk,xnk->thmn", rope_q_, pe[:, :, : attrs["qk_rope_head_dim"]]
        )
        scores = (first_part_scores + second_part_scores) * attrs["softmax_scale"]
        valid_len = attrs["valid_len"][b]
        _mask = np.zeros_like(scores)
        tile_num, _, m, k = _mask.shape
        for i in range(tile_num):
            for j in range(valid_len + 1, k):
                _mask[i, :, 0, valid_len + 1 : k] = torch.finfo(torch.float16).min
        mask = _mask
        masked_scores = scores + mask
        attn_weight = F.softmax(torch.tensor(masked_scores), dim=-1)
        mm2 = np.einsum("thmn,xnk->thmk", attn_weight.numpy(), tmp_compressed_kv)
        mm2 = mm2.reshape(tile_num, -1, 1, 16)
        res_list.append(torch.tensor(mm2))

    res = torch.cat(res_list, axis=-2)
    padded_tensor = torch.zeros(tile_num, res.shape[1], res.shape[2], res.shape[3])
    padded_tensor[: attrs["tile_used"], :, :, :] = res[: attrs["tile_used"], :, :, :]
    write_data_to_bin(padded_tensor.numpy().copy(), o_list[0])


def embbeding_mask(tensor_list, out_list, attrs):
    in_list = read_data(tensor_list[:1])
    stage_flag = attrs["stage_flag"]
    lower_bound = int(attrs["vocab_start_idx"])
    upper_bound = int(attrs["vocab_end_idx"])
    for i in range(1):
        arr = (
            tensor_list[1 + i]._pointer[0]._pointer[0].from_bin().get_value_as_ndarray()
        )
        in_list.append(arr.reshape(tensor_list[1 + i]._pointer[0]._pointer[0].shape))
    tile_num = in_list[0].shape[0]
    out = np.zeros_like(in_list[0])
    if stage_flag == 0:
        for t in range(tile_num):
            mask = (in_list[0][t] < lower_bound) | (in_list[0][t] >= upper_bound)
            out[t] = np.where(mask, 0, 1)
    else:
        batch = attrs["batch"]
        for t in range(tile_num):
            sizes = attrs["valid_len"]
            end_positions = np.cumsum(sizes)
            start_positions = np.concatenate([[0], end_positions[:-1]]).astype(np.int32)
            for b in range(batch):
                start, end = start_positions[b], end_positions[b]
                data = in_list[0][t][start:end]
                condition = (data < lower_bound) | (data >= upper_bound)
                out[t][start:end] = np.where(condition, 0.0, 1.0)
    write_data_to_bin(out.copy(), out_list[0])


def noc(chunks, out_list, intro_group_size, tile_num, qkv, m):
    for i in range(0, tile_num, intro_group_size):
        for j in range(intro_group_size):
            tmp_arr = []
            cur = chunks[i + j]
            tmp_arr.append(cur)
            for k in range(intro_group_size - 1):
                new_arr = chunks[
                    (i + j + intro_group_size - 1 - k) % intro_group_size + i
                ]
                tmp_arr.append(new_arr)
            if qkv == "q":
                new_cur = torch.cat(tmp_arr, dim=-2)
                cur = torch.reshape(new_cur, (1, m, -1))
            elif qkv == "k":
                new_cur = torch.cat(tmp_arr, dim=1)
                cur = torch.reshape(new_cur, (1, -1, m))
            elif qkv == "v":
                new_cur = torch.cat(tmp_arr, dim=-2)
                cur = torch.reshape(new_cur, (1, -1, m))
            out_list.append(cur)
    return out_list


def concate_q(ndarray, per_tile_head, TILE_NUM, attrs):
    m = ndarray.shape[2]
    """[M, tile_num, head_dims // 16, 16]"""
    arr = ndarray.transpose(2, 0, 1, 3)

    if arr.dtype == np.float16:
        torch_arr = torch.tensor(arr, dtype=torch.float16)
    else:
        torch_arr = torch.tensor(arr, dtype=torch.float32)
    """[M, 1, head_dims // 16, 16] * tile_num"""
    chunks = torch.chunk(torch_arr, chunks=torch_arr.shape[1], dim=1)
    out_list = []
    if isinstance(per_tile_head, int) == 1:
        for i in range(0, torch_arr.shape[1]):
            """[M, 1, head_dims // 16, 16]"""
            cur = chunks[i]
            cur = cur.reshape(m, per_tile_head, attrs["head_dim"] // 16, 16)
            cur = cur.transpose(0, 1)
            cur = cur.reshape(per_tile_head, m, -1)
            out_list.append(cur)

    else:
        intro_group_size = int(1 // per_tile_head)
        tile_num = len(chunks)
        out_list = noc(chunks, out_list, intro_group_size, tile_num, "q", m)

    res = torch.stack(out_list, dim=0)
    return res


def concate_k(ndarray, tile_num, k_head, attrs):
    t, nh, kh, n16, k16 = ndarray.shape
    m = nh * n16
    """[tile_num, M // 16, M16, head_dims // 16, 16]"""
    arr = ndarray.transpose(0, 2, 4, 1, 3)
    if arr.dtype == np.float16:
        torch_arr = torch.tensor(arr, dtype=torch.float16)
    else:
        torch_arr = torch.tensor(arr, dtype=torch.float32)
    """[1, M // 16, M16, head_dims // 16, 16] * tile_num"""
    chunks = torch.chunk(torch_arr, chunks=torch_arr.shape[0], dim=0)
    out_list = []
    intro_group_size = int(1 // k_head)
    tile_num = len(chunks)
    if (
        "num_key_value_heads" in attrs
        and attrs["num_heads"] == attrs["num_key_value_heads"]
    ):
        if isinstance(k_head, int):
            for i in range(0, torch_arr.shape[0]):
                cur = chunks[i].reshape(int(k_head), attrs["head_dim"], m)
                out_list.append(cur)
        else:
            out_list = noc(chunks, out_list, intro_group_size, tile_num, "k", m)
    else:
        out_list = noc(chunks, out_list, intro_group_size, tile_num, "k", m)

    res = torch.stack(out_list, dim=0)
    return res


def concate_v(ndarray, tile_num, v_head, attrs):
    t, nh, kh, n16, k16 = ndarray.shape
    m = nh * n16
    arr = ndarray.transpose(0, 1, 3, 2, 4)
    if arr.dtype == np.float16:
        torch_arr = torch.tensor(arr, dtype=torch.float16)
    else:
        torch_arr = torch.tensor(arr, dtype=torch.float32)
    chunks = torch.chunk(torch_arr, chunks=torch_arr.shape[0], dim=0)
    out_list = []
    intro_group_size = int(1 // v_head)
    tile_num = len(chunks)
    if (
        "num_key_value_heads" in attrs
        and attrs["num_heads"] == attrs["num_key_value_heads"]
    ):
        for i in range(0, torch_arr.shape[0]):
            if isinstance(v_head, int):
                cur = chunks[i].reshape(m, int(v_head), attrs["head_dim"])
                cur = cur.permute(1, 0, 2)
            else:
                cur = chunks[i].reshape(1, m, int(attrs["head_dim"] * v_head))
            out_list.append(cur)

    else:
        out_list = noc(
            chunks, out_list, intro_group_size, tile_num, "v", attrs["head_dim"]
        )
    res = torch.stack(out_list, dim=0)
    return res


def get_qkv(input_tensor, attrs):
    ten_list = []
    batch = attrs["batch"]
    head = attrs["num_key_value_heads"] // attrs["tile_used"]
    tile_used = attrs["tile_used"]
    for i in range(3):
        tile_num, kh, _, kl = input_tensor[i].shape
        M = _ // batch
        if head >= 1:
            ten = input_tensor[i].reshape(tile_num, head, kh // head, batch, M, kl)
            ten = torch.tensor(ten).permute(0, 1, 3, 4, 2, 5)
            ten = torch.reshape(ten, (tile_num, head * batch, M, -1))
        else:
            ten = input_tensor[i].reshape(tile_num, kh, batch, M, kl)
            ten = torch.tensor(ten).permute(0, 2, 3, 1, 4)
            ten = torch.reshape(ten, (tile_num, batch, M, -1))
        ten_list.append(ten)
    if M < 16384:
        intro_group_size = int(1 // (attrs["num_key_value_heads"] / attrs["tile_used"]))
        if intro_group_size == 0:
            tile_num, kh, _, kl = input_tensor[i].shape
            M = _ // batch
            for i in range(2):
                qk_list = [0] * tile_num
                for j in range(tile_num):
                    cur = ten_list[i][j]
                    qk_list[j] = cur
                if head >= 1:
                    ten_list[i] = torch.cat(qk_list, axis=0).reshape(
                        tile_num, head * batch, M, -1
                    )
        else:
            for i in range(2):
                qk_list = [0] * tile_num
                qk_list = [
                    torch.zeros(
                        (batch, M, intro_group_size * kh * kl), dtype=ten_list[i].dtype
                    )
                ] * tile_num
                tile_num, kh, _, kl = input_tensor[i].shape
                M = _ // batch
                for j in range(0, tile_used, intro_group_size):
                    for k in range(intro_group_size):
                        tmp_arr = []
                        cur = ten_list[i][j + k]
                        if head >= 1:
                            qk_list[j + k] = cur
                        else:
                            tmp_arr.append(cur)
                            for m in range(intro_group_size - 1):
                                new_arr = ten_list[i][
                                    (j + k + intro_group_size - 1 - m)
                                    % intro_group_size
                                    + j
                                ]
                                tmp_arr.append(new_arr)
                            qk_list[j + k] = torch.cat(tmp_arr, dim=2)
                if head >= 1:
                    ten_list[i] = torch.cat(qk_list, axis=0).reshape(
                        tile_num, head * batch, M, -1
                    )
                else:
                    ten_list[i] = torch.cat(qk_list, axis=0).reshape(
                        tile_num, batch, M, -1
                    )
    else:
        """ Collects channels on all tiles """
        if attrs["num_heads"] == 1 and attrs["tile_num"] > head:
            for i in range(2):
                cur = ten_list[i][0]
                for j in range(1, tile_num):
                    cur = torch.cat((cur, ten_list[i][j]), axis=2)
                ten_list[i] = cur.unsqueeze(0).repeat(tile_num, 1, 1, 1)
    ten_list[1] = ten_list[1].transpose(-2, -1)
    return ten_list


def sd_attention(i_list, out_list, attrs):
    q, k, v = get_qkv(i_list, attrs)
    if attrs["need_mask"] == True:
        mask = torch.tensor(i_list[3])
    if torch.cuda.is_available():
        q = q.to("cuda")
        k = k.to("cuda")
        v = v.to("cuda")
        if attrs["need_mask"] == True:
            mask = mask.to("cuda")
    seq_length = q.shape[-2]
    if seq_length <= 2048:
        score = torch.einsum("abij,abjk->abik", q, k)
        if attrs["need_mask"] == True and attrs["need_scale"] == False:
            scale = score * 1.0
            scale = scale + mask
        else:
            scale = score * np.float32(1 / np.sqrt(attrs["head_dim"]))
        if "valid_length" in attrs and attrs["valid_length"] != seq_length:
            scale = scale
        softmax_results = F.softmax(scale, dim=-1)
        output = torch.einsum("abij,abjk->abik", softmax_results, v)
    else:
        if "need_mask" in attrs and attrs["need_mask"] == False:
            output = F.scaled_dot_product_attention(
                q, k.permute(0, 1, 3, 2), v, attn_mask=None
            )
        else:
            output = F.scaled_dot_product_attention(
                q, k.permute(0, 1, 3, 2), v, attn_mask=mask
            )
    tile_num, batch, M, N = output.shape
    output = output.reshape(tile_num, batch, M, N // 16, 16)
    if len(i_list) == 5:
        output = output.permute(0, 1, 3, 2, 4)
    else:
        output = output.permute(0, 3, 1, 2, 4)
    if torch.cuda.is_available():
        output = output.to("cpu")
    write_data_to_bin(output.half().numpy().copy(), out_list[0])
    # if attrs['need_mask'] == True:
    #     fa_out = flash_attention(q, k, v, mask=mask)
    # else:
    #     fa_out = flash_attention(q, k, v)
    for i in range(1, len(out_list)):
        tmp_arr = np.zeros(out_list[i].shape).astype(np.float16)
        write_data_to_bin(tmp_arr.copy(), out_list[i])


def casual_decode(tensor_list, out_list, attrs):
    batch = tensor_list[0].shape[-2]
    res_list = []
    is_standard = attrs["num_key_value_heads"] == attrs["num_heads"]
    offset = 0
    for b in range(batch):
        tile_num, hk, m, lk = tensor_list[0].shape
        q_ = tensor_list[0][:, :, b : b + 1, :]
        k_ = tensor_list[1][
            :, offset : offset + (attrs["valid_len"][b] + 15) // 16, ...
        ]
        tile_num, hl, _, ll, lk = k_.shape
        v_ = tensor_list[2][
            :, offset : offset + (attrs["valid_len"][b] + 15) // 16, ...
        ]
        offset += (attrs["valid_len"][b] + 15) // 16
        if "tile_used" in attrs:
            q_ = q_[: attrs["tile_used"], ...]
            k_ = k_[: attrs["tile_used"], ...]
            v_ = v_[: attrs["tile_used"], ...]
        q = concate_q(q_, attrs["heads"][0], attrs["tile_used"], attrs)
        k = concate_k(k_, attrs["tile_used"], attrs["heads"][1], attrs)
        v = concate_v(v_, attrs["tile_used"], attrs["heads"][2], attrs)

        mm1 = torch.einsum("abcd, abde->abce", q, k)
        scalar = torch.tensor(1 / np.sqrt(attrs["head_dim"]), dtype=torch.float32)
        valid_len = attrs["valid_len"][b]
        _mask = np.zeros_like(mm1)
        tile_num, _, m, k = _mask.shape
        for i in range(tile_num):
            for j in range(valid_len + 1, k):
                _mask[i][0][0][j] = torch.finfo(torch.float16).min
        mask = _mask
        muls = mm1 * scalar + mask[:, : attrs["tile_used"], :, :]
        sm = F.softmax(torch.tensor(muls), dim=-1)
        if out_list[0].dtype == SHType.fp16:
            sm = sm.half()
        mm2 = torch.einsum("abcd, abde->abce", sm, v)
        if is_standard or attrs["heads"][0] >= 1:
            mm2 = mm2.reshape(attrs["tile_used"], hk, 1, lk)
        else:
            if attrs["heads"][0] < 1:
                mm2 = mm2.reshape(attrs["tile_used"], attrs["head_dim"] // lk, 1, lk)
        res_list.append(mm2)

    res = torch.cat(res_list, axis=2)
    if attrs["heads"][0] < 1 and not is_standard:
        slice = int(attrs["heads"][0] * attrs["head_dim"]) // 16
        tmp_tensor = torch.zeros((attrs["tile_used"], slice, res.shape[-2], 16))
        for i in range(0, attrs["tile_used"], int(1 // attrs["heads"][0])):
            for j in range(int(1 // attrs["heads"][0])):
                tmp_tensor[i + j, :slice] = res[i, j * slice : (j + 1) * slice]
        res = tmp_tensor

    tile_num = tensor_list[0].shape[0]
    padded_tensor = torch.zeros(tile_num, res.shape[1], res.shape[2], res.shape[3])
    padded_tensor[: attrs["tile_used"], :, :, :] = res
    write_data_to_bin(padded_tensor.numpy().copy(), out_list[0])


def attention(tensor_list, out_list, attrs):
    if len(tensor_list[1].shape) == 6:
        tensor_list[1].shape.pop(2)
        tensor_list[2].shape.pop(2)
    # if "heads" not in attrs:
    #     q_heads = int(attrs["num_heads"] / attrs["tile_used"])
    #     k_heads = attrs["num_key_value_heads"] / attrs["tile_used"]
    #     v_heads = attrs["num_key_value_heads"] / attrs["tile_used"]
    #     attrs['heads'] = [q_heads, k_heads, v_heads]

    if "num_key_value_heads" not in attrs:
        if "num_heads" in attrs:
            attrs["num_key_value_heads"] = attrs["num_heads"]
        else:
            attrs["num_key_value_heads"] = attrs["num_dim"]
    if "kv_trans" in attrs and attrs["kv_trans"] == False:
        in_list = read_data(tensor_list, attrs)
        return sd_attention(in_list, out_list, attrs)
    in_list = read_data(tensor_list[:4], attrs)
    tile_num = 64 if "tile_num" not in attrs else attrs["tile_num"]
    q_head, k_head, v_head = attrs["heads"]
    tile_num = in_list[0].shape[0]
    tile_num = 64 if "tile_num" not in attrs else attrs["tile_num"]
    if "stage_flag" in attrs and attrs["stage_flag"] == 1:
        return casual_decode(in_list, out_list, attrs)
    if "tile_used" in attrs:
        for i in range(3):
            in_list[i] = in_list[i][: attrs["tile_used"]]
    """Step0. round qkv"""
    qs = concate_q(in_list[0], q_head, tile_num, attrs)
    ks = concate_k(in_list[1], tile_num, k_head, attrs)
    vs = concate_v(in_list[2], tile_num, v_head, attrs)

    """debug"""
    # '''-----------qs-----------'''
    # padded_tensor = torch.zeros(tile_num, qs.shape[1], qs.shape[2], qs.shape[3])
    # padded_tensor[:attrs['tile_used'], :, :, :] = qs
    # tmp_val = padded_tensor.reshape(tile_num, 512, 8, 16)[:,:128,:,:].permute(0, 2, 1, 3).reshape(tile_num, 8, 8, 4, 4, 16)[:,:,:,:1,:,:]
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[1])
    # '''-----------ks-----------'''
    # tmpk = torch.from_numpy(in_list[1])[:,:8,:,:,:]
    # padded_tensor = torch.zeros(tile_num, tmpk.shape[1], tmpk.shape[2], tmpk.shape[3], tmpk.shape[4])
    # padded_tensor[:attrs['tile_used'], :, :, :, :] = tmpk
    # tmp_val = padded_tensor.reshape(tile_num, 8, 2, 4, 4, 16)[:,:,:,:1,:,:]
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[2])
    # '''-----------mm1_o-----------'''
    # scalar = np.float32(1 / np.sqrt(attrs['head_dim']))
    # # 8 512, 16
    # tmp_q = torch.from_numpy(in_list[0])[:,:,:128,:].permute(0, 2, 1, 3).reshape(32, 8, 4, 4, 128)[:,:,:1,:, :32].reshape(32, 1, 32, 32)
    # tmp_k = torch.from_numpy(in_list[1]).reshape(32, 32, 2, 16, 16)[:,0:8,:,:,:].reshape(32, 8, 2, 16, 16).permute(0, 2, 4, 1, 3).reshape(32, 1, 32, 128)
    # mm1_o = torch.einsum('abcd, abde->abce', tmp_q, tmp_k)
    # mm1_o = mm1_o * scalar
    # # tmpk = tmp_k.reshape(32, 2, 16, 8, 4).permute(0, 3, 1, 4, 2)
    # # padded_tensor = torch.zeros(tile_num, tmpk.shape[1], tmpk.shape[2], tmpk.shape[3], tmpk.shape[4])
    # # padded_tensor[:attrs['tile_used'], :, :, :] = tmpk
    # # tmp_val = padded_tensor#
    # # write_data_to_bin(tmp_val.numpy().copy(), out_list[2])

    # padded_tensor = torch.zeros(tile_num, mm1_o.shape[1], mm1_o.shape[2], mm1_o.shape[3])
    # padded_tensor[:attrs['tile_used'], :, :, :] = mm1_o
    # tmp_val = padded_tensor#.reshape(tile_num, 32, 4, 128)[:,:,:1,:]
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[1])
    """debug over"""

    """Step1. First online mamtul"""
    mm1_o = torch.einsum("abcd, abde->abce", qs, ks)

    var0 = mm1_o.shape[-2]
    var1 = mm1_o.shape[-1]
    """Step2. Muls"""
    scalar = np.float32(1 / np.sqrt(attrs["head_dim"]))
    mulsadd_o = (
        mm1_o * scalar
        + np.expand_dims(in_list[3], axis=1)[0 : attrs["tile_used"], :, :, :var1]
    )
    """debug"""
    # '''-----------mulsadd_o-----------'''
    # padded_tensor = torch.zeros(tile_num, mulsadd_o.shape[1], mulsadd_o.shape[2], mulsadd_o.shape[3])
    # padded_tensor[:attrs['tile_used'], :, :, :] = mulsadd_o
    # tmp_val = padded_tensor[:,:,:128,128:256].reshape(tile_num, 8, 4, 4, 128)[:,:,:1,:,:]
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[1])
    """debug over"""

    """Step3. Softmax"""
    softmax_o = F.softmax(mulsadd_o, dim=-1)

    """debug"""
    """-----------softmax_o----------"""
    # mask_add_o_0 = mulsadd_o[:,:,:128,128*0:128*1].reshape(32, 8, 4, 4, 128)[:,:,:1,:,:].reshape(32, 32, 128)
    # mask_add_o_1 = mulsadd_o[:,:,:128,128*1:128*2].reshape(32, 8, 4, 4, 128)[:,:,:1,:,:].reshape(32, 32, 128)
    # reducemax_o_o = torch.max(mask_add_o_0, dim=-1, keepdim=True)[0]
    # reducemax_o_1 = torch.max(mask_add_o_1, dim=-1, keepdim=True)[0]
    # reducemax_o = torch.maximum(reducemax_o_o, reducemax_o_1)
    # first_P_cur = torch.exp(mask_add_o_1 - reducemax_o)
    # first_l_i = torch.sum(first_P_cur, dim=-1, keepdim=True)

    # tmp_res = reducemax_o
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2])
    # padded_tensor[:attrs['tile_used'], :, :] = tmp_res
    # tmp_val = padded_tensor
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[2])

    # tmp_res = first_P_cur
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2])
    # padded_tensor[:attrs['tile_used'], :, :] = tmp_res
    # tmp_val = padded_tensor
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[3])

    # tmp_res = first_l_i
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2])
    # padded_tensor[:attrs['tile_used'], :, :] = tmp_res
    # tmp_val = padded_tensor
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[1])

    """debug over"""

    if out_list[0].dtype == SHType.fp16:
        softmax_o = softmax_o.half()
    """Step4. Second online matmul"""
    mm2_out = torch.einsum("abcd, abde->abce", softmax_o, vs)
    """debug"""
    """-----------mm2_out-----------"""
    # mask_add_o_0 = mulsadd_o[:,:,:128,:128].reshape(32, 8, 4, 4, 128)[:,:,:1,:,:].reshape(32, 32, 128)
    # reducemax_o_0 = torch.max(mask_add_o_0, dim=-1, keepdim=True)[0]
    # first_P_cur = (torch.exp(mask_add_o_0 - reducemax_o_0)).reshape(32, 1, 32, 128)
    # tmp_v  = torch.from_numpy(in_list[2])[:,:8,:,:,:].permute(0, 1, 3, 2, 4).reshape(32, 1, 128, 32)

    # mm2_out_0 = torch.einsum('abcd, abde->abce', first_P_cur, tmp_v)
    # breakpoint()

    # tmp_res = tmp_v.reshape(32, 8, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(32, 8, 2, 4, 4, 16)[:,:,:,:1,:,:].reshape(32, 8, 2, 4, 16)
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2], tmp_res.shape[3], tmp_res.shape[4])
    # padded_tensor[:attrs['tile_used'], :, :, :,:] = tmp_res
    # tmp_val = padded_tensor
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[1])

    # tmp_res = mm2_out_0.reshape(32, 32, 2, 16).permute(0, 2, 1, 3)
    # breakpoint()
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2], tmp_res.shape[3])
    # padded_tensor[:attrs['tile_used'], :, :, :] = tmp_res
    # tmp_val = padded_tensor
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[2])

    # tmp_res = first_P_cur
    # padded_tensor = torch.zeros(tile_num, tmp_res.shape[1], tmp_res.shape[2], tmp_res.shape[3])
    # padded_tensor[:attrs['tile_used'], :, :, :] = tmp_res
    # tmp_val = padded_tensor.reshape(tile_num, 32, 8, 16).permute(0, 2, 1, 3)
    # write_data_to_bin(tmp_val.numpy().copy(), out_list[3])
    """debug over"""

    if isinstance(q_head, float):
        if q_head == k_head:
            final_head = int(np.ceil(q_head))
            mm2_out = mm2_out.reshape(
                attrs["tile_used"], 1, var0, int(attrs["head_dim"] * q_head) // 16, 16
            )
            mm2_o = mm2_out.permute(0, 1, 3, 2, 4).reshape(
                attrs["tile_used"], int(attrs["head_dim"] * q_head) // 16, var0, 16
            )
        else:
            mm2_out = mm2_out.reshape(
                attrs["tile_used"], 1, var0, attrs["head_dim"] // 16, 16
            )
            mm2_o = mm2_out.permute(0, 1, 3, 2, 4).reshape(
                attrs["tile_used"], attrs["head_dim"] // 16, var0, 16
            )
            tmp_tensor = torch.zeros((attrs["tile_used"], 4, var0, 16))
            for i in range(0, attrs["tile_used"], 2):
                tmp_tensor[i, :4] = mm2_o[i, :4]
                tmp_tensor[i + 1, :4] = mm2_o[i, 4:]
            mm2_o = tmp_tensor
    else:
        final_head = q_head
        mm2_out = mm2_out.reshape(
            attrs["tile_used"], final_head, var0, attrs["head_dim"] // 16, 16
        )
        mm2_o = mm2_out.permute(0, 1, 3, 2, 4).reshape(
            attrs["tile_used"], final_head * attrs["head_dim"] // 16, var0, 16
        )

    padded_tensor = torch.zeros(
        tile_num, mm2_o.shape[1], mm2_o.shape[2], mm2_o.shape[3]
    )
    padded_tensor[: attrs["tile_used"], :, :, :] = mm2_o
    write_data_to_bin(padded_tensor.numpy().copy(), out_list[0])


def pd_fused_mha(tensor_list, out_list, attrs):
    """
    VarLenPageAttention Engine: Handles mixed prefill and decode requests.

    Inputs:
        tensor_list: [Q, K, V, KIdx, VIdx, q_valid_lens, kv_valid_lens, LUT, stage_flag]
        - Q: query tensor, shape (tile_num, heads[0]*head_dim//16, M, 16)
        - K: key tensor, shape (tile_num, M_pie, heads[1]*head_dim//16, 16, 16)
        - V: value tensor, shape (tile_num, M_pie, heads[2]*head_dim//16, 16, 16)
        - KIdx, VIdx: index tensors for paged attention
        - q_valid_lens: VarTensor containing q_lengths for each request
        - kv_valid_lens: VarTensor containing kv_lengths for each request
        - LUT: lookup table
        - stage_flag: stage flag tensor

    Outputs:
        out_list: [Out]
        - Out: output tensor, shape (tile_num, heads[-1]*head_dim//16, M, 16)

    Attrs:
        - heads: [q_heads_per_tile, k_heads_per_tile, v_heads_per_tile, o_heads_per_tile]
        - head_dim: dimension per head
        - tile_used: number of tiles actually used
        - q_valid_len: list of q_lengths for each request
        - kv_valid_len: list of kv_lengths for each request
        - stage_flags (optional): list indicating 0=prefill, 1=decode for each request
    """
    # Read input tensors
    in_list = read_data(tensor_list[:3], attrs)

    tile_num = in_list[0].shape[0]
    heads = attrs["heads"]
    head_dim = attrs["head_dim"]
    tile_used = attrs.get("tile_used", tile_num)
    q_lengths = attrs.get("q_valid_len", [])

    # Determine stage_flags from q_lengths if not provided
    # prefill: q_len > 1 -> stage_flag = 0
    # decode: q_len = 1 -> stage_flag = 1
    if "stage_flags" not in attrs:
        stage_flags = [1 if q == 1 else 0 for q in q_lengths]
    else:
        stage_flags = attrs["stage_flags"]

    batch = len(q_lengths)
    q_head, k_head, v_head = heads[0], heads[1], heads[2]
    o_head = heads[0]
    is_stand = attrs["num_heads"] == attrs["num_key_value_heads"]
    # Slice to tile_used
    q_data = in_list[0][:tile_used]
    k_data = in_list[1][:tile_used]
    v_data = in_list[2][:tile_used]

    # Calculate cumulative offsets for Q and KV
    q_cumsum = np.cumsum([0] + q_lengths)
    kv_lengths = attrs.get("kv_valid_len", attrs.get("kv_lengths", q_lengths))
    kv_block_lens = [(kv + 15) // 16 for kv in kv_lengths]
    kv_cumsum = np.cumsum([0] + kv_block_lens)

    res_list = []

    for b in range(batch):
        q_start, q_end = q_cumsum[b], q_cumsum[b + 1]
        kv_start, kv_end = kv_cumsum[b], kv_cumsum[b + 1]
        q_len = q_lengths[b]
        kv_len = kv_lengths[b] if isinstance(kv_lengths, list) else kv_lengths
        stage_flag = stage_flags[b]

        # Extract Q for this request: (tile_used, hk, q_len, 16)
        q_req = q_data[:, :, q_start:q_end, :]
        # Extract K, V for this request: (tile_used, kv_blocks, k_h, 16, 16)
        k_req = k_data[:, kv_start:kv_end, ...]
        v_req = v_data[:, kv_start:kv_end, ...]

        # Handle stage_flag = -1: Move operation (output = Q, no attention computation)
        if stage_flag == -1:
            # For move: directly pass Q to output without any computation
            # q_req shape: (tile_used, hk, q_len, 16)
            # Output needs same shape as attention output
            out_reshaped = torch.tensor(q_req)
            res_list.append(out_reshaped)
            continue

        # Use concate_q, concate_k, concate_v to handle both heads >= 1 and heads < 1 (noc) cases
        # concate_q expects: (tile_num, hk, M, 16) -> (tile_num, heads, M, head_dim)
        qs = concate_q(q_req, q_head, tile_used, attrs)

        # concate_k expects: (tile_num, M//16, head_dim*heads//16, 16, 16) -> (tile_num, heads, head_dim, M)
        ks = concate_k(k_req, tile_used, k_head, attrs)

        # concate_v expects: (tile_num, M//16, head_dim*heads//16, 16, 16) -> (tile_num, heads, M, head_dim)
        vs = concate_v(v_req, tile_used, v_head, attrs)

        # Trim K, V to actual kv_len
        ks = ks[:, :, :, :kv_len]
        vs = vs[:, :, :kv_len, :]

        # Compute attention
        scale = 1.0 / np.sqrt(head_dim)

        # QK^T: q(tile_used, heads, q_len, head_dim) @ k(tile_used, heads, head_dim, kv_len) -> (tile_used, heads, q_len, kv_len)
        scores = torch.einsum("thqd,thdk->thqk", qs, ks) * scale

        # Apply causal mask for prefill
        if stage_flag == 0:  # prefill
            mask = torch.zeros(q_len, kv_len)
            for i in range(q_len):
                for j in range(i + 1, kv_len):
                    mask[i, j] = float("-inf")
            scores = scores + mask.unsqueeze(0).unsqueeze(0)
        elif stage_flag == 2:  # chunk prefill
            # Chunk prefill: Q is a chunk of the full sequence, KV contains prefix cache
            # Query[i] can only attend to Key[0...i + dist] where dist = kv_len - q_len
            # Generate grid coordinates
            r = torch.arange(q_len).view(-1, 1)
            c = torch.arange(kv_len).view(1, -1)
            # dist is the offset for handling Q being the latter part of KV
            dist = kv_len - q_len
            mask = torch.where(c > (r + dist), float("-inf"), 0.0)
            scores = scores + mask.unsqueeze(0).unsqueeze(0)
        else:  # decode (stage_flag == 1)
            # For decode, mask positions beyond kv_len (padding positions)
            # Same as casual_decode: positions [kv_len+1, aligned_kv_len) should be -inf
            aligned_kv_len = scores.shape[-1]
            if kv_len < aligned_kv_len:
                mask = torch.zeros(q_len, aligned_kv_len)
                mask[:, kv_len:] = float("-inf")
                scores = scores + mask.unsqueeze(0).unsqueeze(0)

        if kv_len > 1024:
            if b == 0:
                flash_output = flash_attention(qs, ks, vs, k_unit=128, mask=mask)

        # Softmax
        attn_weights = F.softmax(scores, dim=-1)

        # Attention output: (tile_used, heads, q_len, kv_len) @ (tile_used, heads, kv_len, head_dim) -> (tile_used, heads, q_len, head_dim)
        attn_out = torch.einsum("thqk,thkd->thqd", attn_weights, vs)
        # Reshape output back to NPU format based on o_head type
        var0 = attn_out.shape[-2]  # q_len

        if isinstance(o_head, float) and o_head < 1:
            # Handle fractional heads (noc case)
            if is_stand:
                final_head = int(np.ceil(o_head))
                out_reshaped = attn_out.reshape(
                    tile_used, 1, var0, int(head_dim * o_head) // 16, 16
                )
                out_reshaped = out_reshaped.permute(0, 1, 3, 2, 4).reshape(
                    tile_used, int(head_dim * o_head) // 16, var0, 16
                )
            else:
                out_reshaped = attn_out.reshape(tile_used, 1, var0, head_dim // 16, 16)
                out_reshaped = out_reshaped.permute(0, 1, 3, 2, 4).reshape(
                    tile_used, head_dim // 16, var0, 16
                )
                # Split across tiles for noc
                tmp_tensor = torch.zeros(
                    (tile_used, int(head_dim * o_head) // 16, var0, 16)
                )
                intro_group_size = int(1 // o_head)
                for i in range(0, tile_used, intro_group_size):
                    for j in range(intro_group_size):
                        tmp_tensor[i + j] = out_reshaped[
                            i,
                            j * (head_dim // 16 // intro_group_size) : (j + 1)
                            * (head_dim // 16 // intro_group_size),
                        ]
                out_reshaped = tmp_tensor
        else:
            # Handle integer heads
            final_head = int(o_head) if o_head >= 1 else 1
            out_reshaped = attn_out.reshape(
                tile_used, final_head, var0, head_dim // 16, 16
            )
            out_reshaped = out_reshaped.permute(0, 1, 3, 2, 4).reshape(
                tile_used, final_head * head_dim // 16, var0, 16
            )

        res_list.append(out_reshaped)

    # Concatenate all request outputs along M dimension
    final_out = torch.cat(res_list, dim=2)

    # Pad to full tile_num if needed
    padded_out = torch.zeros(
        tile_num, final_out.shape[1], final_out.shape[2], final_out.shape[3]
    )
    padded_out[:tile_used] = final_out

    write_data_to_bin(padded_out.numpy().copy(), out_list[0])


def conv_3d(tensor_list, out_list, attrs):
    def tbthcw16tobcthw(ndarray):
        tile, b, t, h, c, w, c16 = ndarray.shape
        n1 = ndarray.transpose(1, 0, 4, 6, 2, 3, 5)
        n2 = n1.reshape(b, tile * c * c16, t, h, w)
        return n2

    def ttckckk1616tocckkk(ndarray):
        t, t, och, kt, ich, kh, kw, oc16, ic16 = ndarray.shape
        reorder_nd = []
        k_idx = [_ for _ in range(t)]
        for i in range(t):
            reorder_nd.append(ndarray[i : i + 1, k_idx])
            k_idx = k_idx[-1:] + k_idx[:-1]
        n1 = np.concatenate(tuple(reorder_nd), axis=0)
        n2 = n1.transpose(0, 2, 7, 1, 4, 8, 3, 5, 6)
        n3 = n2.reshape(t * och * oc16, t * ich * ic16, kt, kh, kw)
        return n3

    def bchwtotbthcw16(ndarray, tile_num):
        b, c, t, h, w = ndarray.shape
        n1 = ndarray.reshape(b, tile_num, c // tile_num // 16, 16, t, h, w)
        n2 = n1.transpose(1, 0, 4, 5, 2, 6, 3)
        return n2

    in_list = read_data(tensor_list)
    feature = torch.tensor(tbthcw16tobcthw(in_list[0]), dtype=torch.float32)
    weight = torch.tensor(ttckckk1616tocckkk(in_list[1]), dtype=torch.float32)
    if "bias" in attrs and attrs["bias"]:
        bias = torch.tensor(in_list[2].flatten(), dtype=torch.float32)
    else:
        bias = None
    hp, tp, lp, ep, bp, rp = attrs["pads"]
    torch_pads = (lp, rp, tp, bp, hp, ep, 0, 0, 0, 0)
    feature = F.pad(feature, torch_pads, "constant", 0)
    stride = attrs["strides"]
    out = F.conv3d(feature, weight, bias, stride=stride)
    out = bchwtotbthcw16(out.numpy(), out_list[0].tile_map.tile_num)
    write_data_to_bin(out.copy(), out_list[0])


def lut(tensor_list, out_list, attrs):
    if not torch.cuda.is_available():
        in_list = read_data(tensor_list)
        if tensor_list[0].dtype == SHType.fp16:
            lut_type = "fp16"
        elif tensor_list[0].dtype == SHType.bf16:
            lut_type = "bf16"
        else:
            assert False
        out = lut_compute(in_list[0], lut_type, lut_type, attrs["act_fn"])
    else:
        in_list = read_data(tensor_list, use_torch=True)
        if tensor_list[0].dtype == SHType.fp16:
            lut_type = "fp16"
        elif tensor_list[0].dtype == SHType.bf16:
            lut_type = "bf16"
        else:
            assert False
        out = DB500_CUDAOPS.lut(in_list[0].cuda(), attrs["act_fn"]).cpu()
        if in_list[0].dtype == torch.bfloat16:
            out = out.float()
        out = out.numpy()

    write_data_to_bin(out.copy(), out_list[0])


def recurrent_gated_delta_rule(tensor_list, out_list, attrs):
    """
    RecurrentGateDeltaRule 验证函数

    实现 Gated Delta Rule 递归计算，核心公式：
        S_t = g_t * S_{t-1} + k_t ⊗ (v_t - k_t^T @ S_{t-1}) * β_t
        o_t = q_t^T @ S_t

    输入张量:
        - query:  [tile_num, k_dim_, m, 16]
        - key:    [tile_num, k_dim_, m, 16]
        - value:  [tile_num, v_dim_, m, 16]
        - g:      [tile_num, m]
        - beta:   [tile_num, m]
        - initial_state: [tile_num, m, k_dim_, v_dim, 16]

    输出张量:
        - output: [tile_num, v_dim_, m, 16]
        - final_state: [tile_num, m, k_dim_, v_dim, 16]
    """
    in_list = read_data(tensor_list, attrs)

    # 解析输入
    query_npu = in_list[0]      # [tile_num, k_dim_, m, 16]
    key_npu = in_list[1]        # [tile_num, k_dim_, m, 16]
    value_npu = in_list[2]      # [tile_num, v_dim_, m, 16]
    g_npu = in_list[3]          # [tile_num, m]
    beta_npu = in_list[4]       # [tile_num, m]
    state_npu = in_list[5]      # [tile_num, m, k_dim_, v_dim, 16]

    tile_num, k_dim_, m, k16 = query_npu.shape
    v_dim_ = value_npu.shape[1]
    v_dim = state_npu.shape[3]
    k_dim = k_dim_ * k16

    scale = attrs.get("scale")

    # 转换输入格式: [tile_num, k_dim_, m, 16] -> [tile_num, m, k_dim]
    query = query_npu.transpose(0, 2, 1, 3).reshape(tile_num, m, k_dim)
    key = key_npu.transpose(0, 2, 1, 3).reshape(tile_num, m, k_dim)
    value = value_npu.transpose(0, 2, 1, 3).reshape(tile_num, m, v_dim_ * k16)

    # g, beta: [tile_num, m]
    g = g_npu
    beta = beta_npu

    # initial_state: [tile_num, m, k_dim_, v_dim, 16] -> [tile_num, m, k_dim, v_dim]
    state = state_npu.transpose(0, 1, 2, 4, 3).reshape(tile_num, m, k_dim, v_dim)

    # 转为 torch tensor
    query = torch.from_numpy(query).float()
    key = torch.from_numpy(key).float()
    value = torch.from_numpy(value).float()
    g = torch.from_numpy(g).float()
    beta = torch.from_numpy(beta).float()
    state = torch.from_numpy(state).float()

    # L2 Norm for Q/K
    if attrs.get("use_qk_l2norm", False):
        eps = 1e-6
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + eps)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + eps)

    # 输出张量
    output = torch.zeros(tile_num, m, v_dim, dtype=torch.float32)

    # 逐 token 递归计算
    for t in range(m):
        # 获取当前 token 的输入
        q_t = query[:, t, :]        # [tile_num, k_dim]
        k_t = key[:, t, :]          # [tile_num, k_dim]
        v_t = value[:, t, :]        # [tile_num, v_dim]
        g_t = g[:, t]               # [tile_num]
        beta_t = beta[:, t]         # [tile_num]
        state_t = state[:, t, :, :] # [tile_num, k_dim, v_dim]

        # 1. g_t = exp(g) - 门控衰减
        g_t_exp = torch.exp(g_t)    # [tile_num]

        # 2. state = g_t * state - 衰减历史
        state_t = g_t_exp.unsqueeze(-1).unsqueeze(-1) * state_t  # [tile_num, k_dim, v_dim]

        # 3. kv_mem = einsum('k,kv->v', k, state) - 检索预测值
        kv_mem = torch.einsum('tk,tkv->tv', k_t, state_t)  # [tile_num, v_dim]

        # 4. delta = (v - kv_mem) * beta - 预测误差
        delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)  # [tile_num, v_dim]

        # 5. state = state + outer(k, delta) - 更新状态
        state_t = state_t + torch.einsum('tk,tv->tkv', k_t, delta)  # [tile_num, k_dim, v_dim]

        # 6. output = einsum('k,kv->v', q * scale, state) - 计算输出
        output[:, t, :] = torch.einsum('tk,tkv->tv', q_t * scale, state_t)  # [tile_num, v_dim]

        # 更新 state 用于下一个 token
        state[:, t, :, :] = state_t

    # 转换输出格式
    # output: [tile_num, m, v_dim] -> [tile_num, v_dim_, m, 16]
    output_npu = output.numpy().reshape(tile_num, m, v_dim_, k16).transpose(0, 2, 1, 3)

    # final_state: [tile_num, m, k_dim, v_dim] -> [tile_num, m, k_dim_, v_dim, 16]
    final_state_npu = state.numpy().reshape(tile_num, m, k_dim_,  k16, v_dim).transpose(0, 1, 2, 4, 3)

    write_data_to_bin(output_npu.copy(), out_list[0])
    write_data_to_bin(final_state_npu.copy(), out_list[1])
