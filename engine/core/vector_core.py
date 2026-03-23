import ctypes
import struct
import os
from decimal import *
from ctypes import *
import numpy as np
import torch
from AGOPS.lib import bf16skl
from AGOPS.utility import SHType, lut_compute

dll_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
sim_mul = CDLL("".join(dll_dir + '/lib/libfp32.so'))
sim_mul.c_fp32_mul.argtypes = [ctypes.c_float, ctypes.c_float]
sim_mul.c_fp32_add.argtypes = [ctypes.c_float, ctypes.c_float]


def fp32tobf16_round(tensor):
    operand_tensor = tensor.flatten()
    res = bf16skl.fp32tobf16_round(operand_tensor).astype(tensor.dtype).reshape(tensor.shape)
    return res


def s_add(op1, op2):
    _op1 = op1.flatten()
    tmp_array = []
    if not isinstance(op2, np.ndarray):
        for i in range(_op1.shape[0]):
            tmp = sim_mul.c_fp32_add(_op1[i], op2)
            tmp = struct.pack("i", tmp)
            tmp, = struct.unpack("f", tmp)
            tmp_array.append(tmp)
    else:
        _op2 = op2.flatten()
        if op1.shape == op2.shape:
            for i in range(_op1.shape[0]):
                tmp = sim_mul.c_fp32_add(_op1[i], _op2[i])
                tmp = struct.pack("i", tmp)
                tmp, = struct.unpack("f", tmp)
                tmp_array.append(tmp)
        elif op1.shape[-1] != op2.shape[-1]:
            for j in range(op1.shape[0]):
                for i in range(op1.shape[-1]):
                    tmp = sim_mul.c_fp32_add(_op1[j][i], _op2[j][0])
                    tmp = struct.pack('i', tmp)
                    tmp, = struct.unpack('f', tmp)
                    tmp_array.append(tmp)
        elif op1.shape[0] != op2.shape[0] and op1.shape[1] == op2.shape[1]:
            for j in range(op1.shape[0]):
                for i in range(op1.shape[1]):
                    tmp = sim_mul.c_fp32_add(op1[j][i], op2[0][i])
                    tmp = struct.pack('i', tmp)
                    tmp, = struct.unpack('f', tmp)
                    tmp_array.append(tmp)

    return np.array(tmp_array).reshape(op1.shape)


def vvv_executor(compute, t1: np.ndarray, t2: np.ndarray, out_type: SHType):
    t1_ = completion_data(t1, t2)
    t2_ = completion_data(t2, t1)

    res = compute(t1_, t2_)

    if out_type == SHType.bf16:
        return fp32tobf16_round(res).astype(np.float32)
    elif out_type == SHType.fp32:
        return res
    elif out_type == SHType.fp16:
        ...
    else:
        assert False, '[engine][executor] nonsupport data type.'


def top_k(t1, k, dims=None):
    t_t1 = torch.from_numpy(t1)
    out = torch.topk(t_t1, k, dims)
    out = list(out)
    out[0] = out[0].numpy()
    out[1] = out[1].numpy().astype(np.int32)

    return out


def argmax(t1, axis=-1):
    if axis != -1:
        raise AssertionError('[engine][argmax] only support axis=-1 now.')
    if t1.ndim == 4:
        t_global = t1.transpose(2, 0, 1, 3).reshape(t1.shape[2], -1)
        idx = np.argmax(t_global, axis=-1)
        res = np.broadcast_to(idx[np.newaxis, :], (t1.shape[0], t1.shape[2]))
    else:
        res = np.argmax(t1, axis=axis)
    return res.astype(np.int32)


def add(t1, t2, out_type):

    def __compute__(t1, t2):
        res = s_add(t1, t2)

        return res

    res = vvv_executor(__compute__, t1, t2, out_type)

    return res


def mul(t1, t2, out_type):
    res = t1 * t2
    return res


def dadd(t1, out_type):
    t2 = t1
    t3 = t1

    return [t2, t3]


def dmul(t1, t2, t3, out_type):
    t4 = t1 * t3
    t5 = t1 * t2

    return [t4, t5]


def muls_add(t1, t2, scalar, out_type):
    res = np.multiply(t1, scalar)
    res = np.add(res, t2)
    return res


def adds(t1, scalar, out_type):
    res = np.add(t1, scalar)
    return res


def subs(t1, scalar, out_type):
    res = np.subtract(t1, scalar)
    return res


def muls(t1, scalar, out_type):
    res = np.multiply(t1, scalar)
    return res


def dmulsadd(t1, scalar, output_type):
    res = np.multiply(t1, scalar)
    return res


def divs(t1, scalar, out_type):
    res = np.dividen(t1, scalar)
    return res


def adamw(weight, grad, m_i, v_i, weight_size, lr, beta0, beta1, step, eps, weight_decay, out_type):

    #update m and v
    m_i = beta0 * m_i + (1 - beta0) * grad
    v_i = beta1 * v_i + (1 - beta1) * (grad * grad)

    m_hat = m_i / (1 - beta0**step)
    v_hat = v_i / (1 - beta1**step)

    #update weight
    weight_out = weight - lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * weight)
    return [weight_out, m_i, v_i]


# def gradclipnorm(grad, weight_size, max_norm, scale, eps, norm_type=2):
#     """
#     Clips the gradient if its norm exceeds max_norm.
#     Processes weight_size number of gradient groups from flattened input.
#     Modifies grad_scale in-place to avoid extra memory allocation.

#     Args:
#         grad (np.ndarray): The gradient array with shape (TILE_NUM, weight_size * k_P * m * K16)
#         weight_size (np.ndarray): Weight size matrix with shape (32, 32), dtype=float32
#         max_norm (float): The maximum allowed norm of the gradient
#         scale (float): Scaling factor for the gradient
#         eps (float): Small constant to avoid division by zero
#         norm_type (float or int): Type of the used norm. Can be np.inf for infinity norm

#     Returns:
#         np.ndarray: The clipped gradient with same shape as input
#     """
#     def basic_norm(grad, norm_type):
#         """
#         Calculate the norm of the gradient using basic operations.
#         """
#         if norm_type == np.inf:
#             return np.max(np.abs(grad))
#         elif norm_type == 1:
#             return np.sum(np.abs(grad))
#         elif norm_type == 2:
#             return np.sqrt(np.sum(grad * grad))
#         else:
#             return np.power(np.sum(np.power(np.abs(grad), norm_type)), 1.0 / norm_type)

#     # Get weight_size value from the matrix (first element)
#     w_size = int(weight_size[0, 0])  # Convert from float32 to int

#     # Get dimensions
#     TILE_NUM = grad.shape[0]
#     total_size = grad.shape[1]
#     size_per_weight = total_size // w_size

#     # Calculate k_P, m, K16 from size_per_weight
#     # Assuming these values are available or passed as parameters
#     m = 64
#     K16 = 16
#     k_P = size_per_weight // m // K16

#     # Scale the entire gradient outside the loop
#     grad_scale = grad * (1/scale)
#     wt_norm = []
#     # Process each weight group
#     for w_idx in range(w_size):
#         # Calculate slice indices for current weight group
#         start_idx = w_idx * size_per_weight
#         end_idx = (w_idx + 1) * size_per_weight

#         # Get current portion and transform
#         grad_portion = grad_scale[:, start_idx:end_idx].reshape(TILE_NUM,k_P,m,K16)

#         grad_trans = grad_portion.transpose(1, 0, 2, 3).reshape(m, TILE_NUM * k_P * K16).copy()

#         # Calculate the norm
#         norm = basic_norm(grad_trans, norm_type)
#         wt_norm.append(norm)

#     total_norm = basic_norm(wt_norm,norm_type)
#     # Calculate the clipping coefficient
#     clip_coef = max_norm / (total_norm + eps)

#     # If the norm exceeds max_norm, clip the gradient in-place
#     if clip_coef < 1:
#         grad_scale[:, start_idx:end_idx] *= clip_coef

#     return grad_scale


def compute_norm(data, norm_type=2.0):
    """
    Args:
        data: numpy array or list
        norm_type: float, 
            - norm_type = 2.0: L2
            - norm_type = 1.0: L1
            - norm_type = float('inf'): L∞
            - norm_type = float: other Lp
    
    Returns:
        norm: float,
    """
    #  numpy array
    if isinstance(data, list):
        data = np.array(data, dtype=np.float32)
    data = data.reshape(-1)

    if norm_type == float('inf'):
        # L∞
        norm = float(np.max(np.abs(data)))
    elif norm_type == 1.0:
        # L1
        norm = float(np.sum(np.abs(data)))
    elif norm_type == 2.0:
        # L2
        norm = float(np.sqrt(np.sum(data * data)))
    else:
        # Lp
        norm = float(np.power(np.sum(np.power(np.abs(data), norm_type)), 1.0 / norm_type))

    return norm


def compute_l2_norm_square(data):
    """
    Args:
        data: tensor or numpy array
    Returns:
        float: L2
    """
    return np.sum(data * data)


def gradclipnorm(grad, weight_size, max_norm, scale, eps, norm_type=2.0):
    """
    Args:
        tensor_out: shape (32, 32768) 
        max_norm: float,
        norm_type: float
        
    Returns:
        final_tensor: 
    """
    one_weight_size = weight_size[0][0]
    weight_count = int(grad.shape[0] * grad.shape[1] // one_weight_size)
    # 1. 4D
    temp = grad.reshape(32, weight_count * 8, 64, 16)
    # Scale the entire gradient outside the loop
    temp_scale = temp * (1 / scale)
    # 2. 4
    chunks = np.split(temp_scale, weight_count, axis=1)  # 4  (32, 8, 64, 16)

    max_norm_per_layer = 0
    for chunk in chunks:
        # 3.reshape
        chunk_reshaped = chunk.transpose(0, 2, 1, 3).reshape(64, 4096)

        if norm_type == np.inf:
            chunk_norm = compute_norm(chunk_reshaped, norm_type)  # float
            max_norm_per_layer = max(max_norm_per_layer, chunk_norm)
        elif norm_type == 2.0:
            # L2
            chunk_norm_square = compute_l2_norm_square(chunk_reshaped)
            max_norm_per_layer += chunk_norm_square
        else:
            max_norm_per_layer = np.sqrt(max_norm_per_layer**2 + chunk_norm**2)
    if norm_type == 2.0:
        max_norm_per_layer = np.sqrt(max_norm_per_layer)

    scale = np.minimum(max_norm / (max_norm_per_layer + eps), 1.0)
    final_tensor = temp_scale * scale

    return final_tensor


def grad_clip_norm(grad, wt_size, attrs):
    grad = torch.as_testor(grad)
    wt_size = torch.as_tensor(wt_size)
    max_norm = attrs.max_norm_f
    norm_type = attrs.max_norm_f
    eps = attrs.max_norm_f
    scale = attrs.scale_f
    if grad.dtype == torch.float16:
        left = 0
        right = wt_size[0]
        for i in range(0, len(wt_size)):
            grad[left:right] = grad[left:right] * scale
            left = right
            if i != len(wt_size) - 1:
                right += wt_size[i + 1]
    norms = []
    left = 0
    right = wt_size[0]
    for i in range(0, len(wt_size)):
        norms.append(torch.linalg.vector_norm(grad[left:right], norm_type).to(torch.float32))
        left = right
        if i != len(wt_size) - 1:
            right += wt_size[i + 1]
    if norm_type == torch.inf:
        total_norm = norms[0] if len(norms) == 1 else torch.max(torch.stack(norms))
    else:
        total_norm = torch.linalg.vector_norm(torch.stack(norms), norm_type).to(torch.float32)
    clip_coef = max_norm / (total_norm + eps)
    clip_coef = clip_coef.to(torch.float32)
    clip_coef = clip_coef.to(torch.float32)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    clip_coef_clamped = clip_coef_clamped.to(torch.float32)
    _grad = grad.to(torch.float32)
    Y = _grad * clip_coef_clamped
    Y = Y.to(torch.float32)
    Y = Y.numpy()
    return Y


def rms_norm(t1, weight, out_type, is_lora=False):
    tmp = np.sum(np.square(t1), -1)
    rms = 1 / np.sqrt(np.add(np.multiply(tmp, 1 / t1.shape[-1]).reshape(t1.shape[0], 1), 1e-5))
    a = np.multiply(t1, rms)
    res = np.multiply(a, weight)
    if out_type == SHType.fp16:
        res = res.astype(np.float16)
    if is_lora:
        return res, a, rms
    else:
        return res


def dit_mod(t1, scale, shift, out_type):
    s = t1.shape
    _t1 = t1.reshape(s[0], s[1], s[2], s[3])
    if len(scale.shape) >= 3 and scale.shape[2] == 16 or scale.shape[2] == 1:
        # hardcode: when scale/shift shape[2] == 16, use broadcast rule for first row only
        # This is a graph compilation convention
        _scale = scale[:, :, 0:1, :]
        _shift = shift[:, :, 0:1, :]
    else:
        assert False, '[engine][dit_mod] scale/shift shape[2] must be 16 or 1.'
    temp_1 = np.add(_scale, 1)
    temp_2 = np.multiply(_t1, temp_1)
    res = np.add(temp_2, _shift)
    res = res.reshape(t1.shape)
    return res


def dit_fused_gate_add(t1, new, gate, out_type):
    s = t1.shape
    _t1 = t1.reshape(s[0], s[1] * 2, s[2] // 2, s[3])
    _new = new.reshape(_t1.shape)
    _gate = gate.reshape(s[0], s[1] * 2, 1, s[3])
    temp_1 = np.multiply(_new, _gate)
    res = np.add(_t1, temp_1)
    return res


def layernorm(t1, weight=None, bias=None, epsilon=1e-5, out_type=None, num_channels=None):
    original_shape = t1.shape
    ndim = t1.ndim

    if ndim == 2:
        normalized_axis = -1
        normalized_shape = t1.shape[-1]

        if num_channels is not None and num_channels != normalized_shape:
            # Padding-aware path: use num_channels for normalization denominator
            total_channels = normalized_shape
            channel_diff = total_channels - num_channels

            # mean: sum(all) / num_channels (padding=0 does not contribute to sum)
            _sum = np.sum(t1, axis=normalized_axis, keepdims=True)
            _mean = _sum / num_channels
            sub_mean = np.subtract(t1, _mean)

            # var: need channel_difference compensation
            _var_sum = np.sum(np.power(sub_mean, 2), axis=normalized_axis, keepdims=True)
            _var_sum_corrected = _var_sum - channel_diff * np.power(_mean, 2)
            _var = _var_sum_corrected / num_channels
            rsqrt = 1 / np.sqrt(np.add(_var, epsilon))

            normalized = np.multiply(sub_mean, rsqrt)

            if weight is not None:
                weight_reshaped = weight.reshape(1, normalized_shape) if weight.ndim == 1 else weight
                normalized = np.multiply(normalized, weight_reshaped)
            if bias is not None:
                bias_reshaped = bias.reshape(1, normalized_shape) if bias.ndim == 1 else bias
                normalized = np.add(normalized, bias_reshaped)

            res = normalized
        else:
            # Original path: use np.mean for all channels
            _mean = np.mean(t1, axis=normalized_axis, keepdims=True)
            sub_mean = np.subtract(t1, _mean)

            _var = np.mean(np.power(sub_mean, 2), axis=normalized_axis, keepdims=True)
            rsqrt = 1 / np.sqrt(np.add(_var, epsilon))

            normalized = np.multiply(sub_mean, rsqrt)

            if weight is not None:
                weight_reshaped = weight.reshape(1, normalized_shape) if weight.ndim == 1 else weight
                normalized = np.multiply(normalized, weight_reshaped)
            if bias is not None:
                bias_reshaped = bias.reshape(1, normalized_shape) if bias.ndim == 1 else bias
                normalized = np.add(normalized, bias_reshaped)

            res = normalized
        
    elif ndim == 5:
        reduce_sum_HW = t1.sum(axis=-2)
        reduce_sum_C2 = reduce_sum_HW.sum(axis=1)
        reduce_sum_C1 = reduce_sum_C2.sum(axis=0)
        reduce_sum_C16 = reduce_sum_C1.sum(axis=-1)
        _mean = np.multiply(reduce_sum_C16, 1 / (t1.shape[0] * t1.shape[1] * t1.shape[-1] * t1.shape[-2]))
        _mean = _mean.reshape(1, 1, t1.shape[-3], 1, 1)
        sub_mean = np.subtract(t1, _mean)

        sub_mean_pow = np.power(sub_mean, 2)
        var_reduce_sum_HW = sub_mean_pow.sum(axis=-2)
        var_reduce_sum_C2 = var_reduce_sum_HW.sum(axis=1)
        var_reduce_sum_C1 = var_reduce_sum_C2.sum(axis=0)
        var_reduce_sum_C16 = var_reduce_sum_C1.sum(axis=-1)

        _var_mean = np.multiply(var_reduce_sum_C16, 1 / (t1.shape[0] * t1.shape[1] * t1.shape[-1] * t1.shape[-2]))
        _var_mean = _var_mean.reshape(1, 1, t1.shape[-3], 1, 1)
        add_eps = np.add(_var_mean, epsilon)
        rsqrt = 1 / np.sqrt(add_eps)

        div_var = np.multiply(sub_mean, rsqrt)
        if weight is not None:
            mul_weight = np.multiply(div_var, weight.reshape(t1.shape[0], t1.shape[1], 1, 1, t1.shape[-1]))
            add_bias = np.add(mul_weight, bias.reshape(t1.shape[0], t1.shape[1], 1, 1, t1.shape[-1]))
            res = add_bias
        else:
            res = div_var
    else:
        normalized_axis = -1
        _mean = np.mean(t1, axis=normalized_axis, keepdims=True)
        sub_mean = np.subtract(t1, _mean)
        
        _var = np.mean(np.power(sub_mean, 2), axis=normalized_axis, keepdims=True)
        rsqrt = 1 / np.sqrt(np.add(_var, epsilon))
        
        normalized = np.multiply(sub_mean, rsqrt)
        
        if weight is not None:
            normalized = np.multiply(normalized, weight)
        if bias is not None:
            normalized = np.add(normalized, bias)
        
        res = normalized
    
    if out_type == SHType.fp16:
        res = res.astype(np.float16)
    elif out_type == SHType.bf16:
        res = fp32tobf16_round(res).astype(np.float32)
    
    return res


def groupnorm(t1, weight, bias, c_num, g_num, H, W, core_pad=0, padded_per_group=None, out_type=None):
    t1 = t1.astype(np.float32)
    tile = t1.shape[0]  # 获取实际的 tile 数量
    g_per_tile = g_num // 16  # 16 tile
    c_per_group = c_num // g_num
    # Calculate padded_per_group if not provided (for backward compatibility)
    if padded_per_group is None:
        padded_per_group = c_per_group
    dirty_channel = 16 - core_pad
    _sum = t1.sum(-1)
    if core_pad == 0:
        _mean = np.multiply(_sum, 1 / (H * W * padded_per_group))
    else:
        _mean = np.multiply(_sum, 1 / (H * W * core_pad))
    _mean = _mean.reshape(*t1.shape[:-1], 1)
    var_reduce = np.power(np.subtract(t1, _mean), 2).sum(-1)
    if core_pad != 0:
        dirty_data = np.multiply((padded_per_group - core_pad) * H * W, np.power(_mean, 2)).reshape(_mean.shape[:-1])
        var_reduce = np.subtract(var_reduce, dirty_data)
    if core_pad == 0:
        _var = np.multiply(var_reduce, 1 / (padded_per_group * W * H))
        _var = 1 / np.sqrt(np.add(np.multiply(var_reduce, 1 / (padded_per_group * W * H)), 1e-5))
    else:
        _var = np.multiply(var_reduce, 1 / (core_pad * W * H))
        _var = 1 / np.sqrt(np.add(np.multiply(var_reduce, 1 / (core_pad * W * H)), 1e-5))

    _var = _var.reshape(*t1.shape[:-1], 1)
    norm = np.subtract(t1, _mean)
    if padded_per_group >= 16:
        if t1.shape[-1] // H // W > 16:  # group axis with channel.
            _weight = weight.reshape(tile, 1, g_per_tile, 1, c_per_group)
            _bias = bias.reshape(tile, 1, g_per_tile, 1, c_per_group)
            norm = np.multiply(norm, _var).reshape(tile, g_per_tile, H, W, c_per_group).transpose((0, 2, 1, 3, 4))
        else:
            gc_dim = weight.shape[1]  # Get actual GC dimension from weight shape
            _weight = weight.reshape(tile, 1, gc_dim, 1, 16)
            _bias = bias.reshape(tile, 1, gc_dim, 1, 16)
            norm = np.multiply(norm, _var).reshape(tile, gc_dim, H, W, 16).transpose((0, 2, 1, 3, 4))
    else:
        _weight = weight.reshape(tile, 1, 1, 16)
        _bias = bias.reshape(tile, 1, 1, 16)
        norm = np.multiply(norm, _var).reshape(tile, g_per_tile, W, H, 16 // g_per_tile).transpose((0, 3, 2, 1, 4))
        norm = norm.reshape(tile, H, W, 16)
    _mul_weight = np.multiply(norm, _weight)
    _add_bias = np.add(_mul_weight, _bias)
    if padded_per_group >= 16:
        if t1.shape[-1] // H // W > 16:
            res = _add_bias.reshape(tile, H, g_per_tile, W, c_per_group).transpose((0, 2, 1, 3, 4))
        else:
            res = _add_bias.reshape(tile, H, gc_dim, W, 16).transpose((0, 2, 1, 3, 4))
    else:
        res = _add_bias.reshape(tile, H, W, g_per_tile, 16 // g_per_tile).transpose((0, 3, 2, 1, 4))

    if out_type == SHType.fp16:
        res = res.astype(np.float16)
    return res


def drms_norm(grad_output, x_hold, x, weight, s_scale, out_type, epsilon=1e-5):

    TILE_NUM, k1, m, k16 = grad_output.shape
    T, _, inv_leng, _ = s_scale.shape
    assert k16 == 16, "w16 should be 16"
    k = k1 * k16
    # Transpose Reshape
    grad_output_trans = grad_output.transpose(0, 2, 1, 3).reshape(TILE_NUM, m, k)
    x_trans = x.transpose(0, 2, 1, 3).reshape(TILE_NUM, m, k)
    inv_rms_t = s_scale.reshape(T, inv_leng // 32, 32)[:, :, 0:16].reshape(T, m, 1)

    weight_trans = weight[:, :, :, :16].transpose(0, 2, 1, 3).reshape(TILE_NUM, 1, 8 * 16)

    dx_norm_trans = grad_output_trans * weight_trans
    drms_t = dx_norm_trans * x_trans

    sub_part_1 = dx_norm_trans * inv_rms_t

    drms_t_trans = drms_t.transpose(1, 0, 2).reshape(m, TILE_NUM * k1 * k16)
    drms = np.sum(drms_t_trans, axis=-1, keepdims=True)
    drms_expand = np.tile(np.expand_dims(drms, axis=0), (32, 1, 1))

    result = (dx_norm_trans - x_trans * drms_expand / (TILE_NUM * k1 * k16)) * inv_rms_t
    # t6 = drms_expand.copy()
    # t6 = np.sum(drms_t.reshape(TILE_NUM,m,k1,k16).transpose(0,2,1,3),axis=-1, keepdims=True)
    # dout = x_trans * TILE_drms
    # dout = drms_t.reshape(TILE_NUM,m,k1,k16).transpose(0,2,1,3)
    t5 = result.reshape(TILE_NUM, m, k1, k16).transpose(0, 2, 1, 3).copy()

    return t5.copy()


def dlayer_norm(dout, x_normalized, gamma, rstd, out_type, epsilon=1e-5):
    ndim = dout.ndim
    if ndim == 2:
        axis = (0,)
    elif ndim == 3:
        axis = (0, 1)
    else:
        raise ValueError("Unsupported number of dimensions: {}".format(ndim))
    # gamma_padded = np.tile(gamma, (x_normalized.shape[0], 1))
    dgamma = np.sum(dout * x_normalized, axis=axis, keepdims=True)
    dbeta = np.sum(dout, axis=axis, keepdims=True)

    dx_normalized = dout * gamma

    dx_1 = dx_normalized - np.sum(dx_normalized, axis=-1, keepdims=True)
    dx_2 = x_normalized * np.sum(dx_normalized * x_normalized, axis=-1, keepdims=True)
    # dx = dx_normalized-np.mean(dx_normalized,axis=-1, keepdims=True) - x_normalized * np.mean(dx_normalized * x_normalized,axis=-1, keepdims=True)
    dx = dx_1 - dx_2
    dx *= rstd
    return dx


def softmax(t1, out_type, bias=None, scalar=None):
    if bias is not None:
        t1 = np.multiply(t1, scalar)
        t1 = np.add(t1, bias)

    _max = np.max(t1, -1).reshape((t1.shape[0], 1))
    _exp = np.exp(np.subtract(t1, _max))

    # _sum = np.sum(_exp, -1).reshape((t1.shape[0], 1))
    _sum = 1 / np.sum(_exp, -1).reshape((t1.shape[0], 1))
    res = np.multiply(_exp, _sum)

    # torch_arr = torch.tensor(t1, dtype=torch.float32)

    # res = F.softmax(torch_arr, dim=-1)
    if out_type == SHType.fp16:
        res = res.astype(np.fp16)


# res = res.numpy()
    return res


def dsoftmax(grad_output, s, out_type):
    TILE_NUM, k1, m, k16 = grad_output.shape
    assert k16 == 16, "w16 should be 16"
    k = k1 * k16
    # Transpose Reshape
    grad_output_trans = grad_output.transpose(0, 2, 1, 3).reshape(TILE_NUM, m, k).copy()
    s_trans = s.transpose(0, 2, 1, 3).reshape(TILE_NUM, m, k)
    dA_a = np.sum(grad_output_trans * s_trans, axis=-1, keepdims=True)
    result = s_trans * grad_output_trans - s_trans * dA_a
    # Transpose Reshape
    final_outputs = result.reshape(TILE_NUM, m, k1, k16).transpose(0, 2, 1, 3).copy()
    return final_outputs.copy()


def dgelu(s, grad_output, out_type):
    #lut
    dgelu = lut_compute(s, 'bf16', 'bf16', 'dgelu')
    dx = grad_output * dgelu
    return dx


def dswitch(condition, grad_output, out_type):
    grad_x1 = grad_output * condition
    # dx2 = grad_output * (1 - condition)
    grad_x2 = grad_output * (1 - condition)
    return [grad_x1, grad_x2]


def completion_data(t1, t2):
    zero_array = np.zeros(shape=t2.shape, dtype=t2.dtype)
    complete_data = np.add(t1, zero_array)
    return complete_data


def dswish(grad, s, out_type):
    #numpy
    # sigmoid = 1 / (1 + np.exp(-s))
    # dswish = sigmoid * (1 + s * (1 - sigmoid))
    # dx =  grad * dswish
    #lut
    dswish = lut_compute(s, 'bf16', 'bf16', 'dswish')
    dx = grad * dswish

    return dx


def swish(s, out_type):
    res = lut_compute(s, 'bf16', 'bf16', 'swish')
    return res


def dcross_entropy(outputs, labels, out_type):
    outputs_ori = outputs
    labels_ori = labels
    outputs = np.array(outputs_ori.reshape(outputs.shape[1], outputs.shape[0] * outputs.shape[2]))
    labels = np.array(labels_ori.reshape(labels.shape[1], labels.shape[0] * labels.shape[2]))
    exps = np.exp(outputs - np.max(outputs, axis=1, keepdims=True))
    # softmax_outputs = exps / np.sum(exps, axis=1, keepdims=True)
    softmax_outputs = np.sum(exps, axis=1, keepdims=True)
    return softmax_outputs


def vrope(in0, in1, in2):
    cos_res = np.multiply(in0, in1)
    sin_res = np.multiply(in0, in2)
    c_a, c_b = np.split(cos_res, 2, axis=1)
    s_a, s_b = np.split(sin_res, 2, axis=1)
    res_a = np.subtract(c_a, s_b)
    res_b = np.add(c_b, s_a)
    res = np.concatenate((res_a, res_b), axis=1)
    return res


def clip(in0, max_value, min_value, out_type=None):
    res = np.where(in0 > min_value, in0, min_value)
    res = np.where(res > max_value, max_value, res)
    return res


def online_softmax(t1, out_type=None):
    m_i = np.max(t1, -1)
    m_i = np.expand_dims(m_i, axis=-1)
    p_cur = np.exp(t1 - m_i)
    l_i = np.sum(p_cur, axis=-1)
    return p_cur, m_i, l_i


def mul_add(t1, t2, t3, out_type=None):
    out = t1 * t2 + t3
    return out


def add_mul(t1, t2, t3, out_type=None):
    out = (t1 + t2) * t3
    return out


def sub_exp(t1, t2, out_type=None):
    out = np.exp(t1 - t2)
    return out


def exp(t1, out_type=None):
    out = np.exp(t1)
    if out_type == SHType.bf16:
        out = fp32tobf16_round(out).astype(np.float32)
    return out


def update_global_max(t1, t2, out_type=None):
    m_i = np.expand_dims(np.max(t1, -1), axis=-1)
    m_new = np.maximum(m_i, t2)
    return m_new


def div(t1, t2, out_type=None):
    """Element-wise division supporting arbitrary dimensions and broadcasting.
    
    Args:
        t1: Dividend tensor (numerator)
        t2: Divisor tensor (denominator)
        out_type: Output data type (SHType.bf16/fp16/fp32)
    
    Returns:
        Result tensor with element-wise division t1 / t2
    """
    def __compute__(t1, t2):
        return np.divide(t1, t2)

    res = vvv_executor(__compute__, t1, t2, out_type)
    return res


def max(t1, t2, out_type=None):
    return np.maximum(t1, t2)


def reducesum(t1, axis=-1, keepdims=True, out_type=None):
    res = np.sum(t1, axis=axis, keepdims=keepdims)
    return res

def rms_norm(t1, weight, out_type, is_lora=False):
    tmp = np.sum(np.square(t1), -1)
    rms = 1 / np.sqrt(np.add(np.multiply(tmp, 1 / t1.shape[-1]).reshape(t1.shape[0], 1), 1e-5))
    a = np.multiply(t1, rms)
    res = np.multiply(a, weight)
    if out_type == SHType.fp16:
        res = res.astype(np.float16)
    if is_lora:
        return res, a, rms
    else:
        return res


def rms_pow_reduce(t1, out_type=None):
    """RMSPowReduceKernel golden: Compute sum(x^2) along last dimension

    Args:
        t1: Input tensor, shape [tile_num, c1, m, 16] or [tile_num, m, k]
        out_type: Output data type (fp16/bf16/fp32)

    Returns:
        sum_squared: Tensor with shape [..., m, 1]
    """
    sum_squared = np.sum(t1 ** 2, axis=-1, keepdims=True).astype(np.float32)
    if out_type == SHType.fp16:
        sum_squared = sum_squared.astype(np.float16)
    elif out_type == SHType.bf16:
        sum_squared = fp32tobf16_round(sum_squared).astype(np.float32)
    return sum_squared


def rms_muls_adds_rsqrt(sum_squared, valid_length, eps=1e-5, out_type=None):
    """RMSMulsAddsRsqrtKernel golden: rsqrt(sum * scale + eps)

    Fused operation: muls (multiply scalar) + adds (add scalar) + rsqrt (reciprocal square root)

    Args:
        sum_squared: Sum of squares, shape [..., m, 1]
        valid_length: Length of the dimension that was reduced
        eps: Small constant for numerical stability
        out_type: Output data type (fp16/bf16/fp32)

    Returns:
        rms_factor: RMS normalization factor, shape [..., m, 1]
    """
    mean = sum_squared / valid_length
    rms_factor = (1.0 / np.sqrt(mean + eps)).astype(np.float32)
    if out_type == SHType.fp16:
        rms_factor = rms_factor.astype(np.float16)
    elif out_type == SHType.bf16:
        rms_factor = fp32tobf16_round(rms_factor).astype(np.float32)
    return rms_factor


def rms_mul_mul(input_data, rms, weight, out_type=None):
    """RMSMulMul golden function: (input × rms) × weight

    Fused two broadcast multiplications to reduce memory access.

    Args:
        input_data: Input tensor, shape [M, N]
        rms: RMS factor, shape [M, 1] - broadcasts along N dimension
        weight: Weight tensor, shape [1, N] - broadcasts along M dimension
        out_type: Output data type (fp16/bf16/fp32)

    Returns:
        output: Result tensor, shape [M, N]
    """
    # Step 1: input × rms (M维广播)
    intermediate = np.multiply(input_data, rms)

    # Step 2: intermediate × weight (N维广播)
    output = np.multiply(intermediate, weight)

    if out_type == SHType.fp16:
        output = output.astype(np.float16)
    elif out_type == SHType.bf16:
        output = fp32tobf16_round(output).astype(np.float32)

    return output

def top_k(t1, k, dims=None):
    t_t1 = torch.from_numpy(t1)
    out = torch.topk(t_t1, k, dims)
    out = list(out)
    out[0] = out[0].numpy()
    out[1] = out[1].numpy().astype(np.int32)

    return out
def rms_norm_fused_add(x, weight, residual, out_type=None, eps=1e-5):
    """RMSNormFusedAdd golden: output = RMSNorm(x) + residual

    Computes output = (x * rsqrt(mean(x²) + eps) * weight) + residual

    Args:
        x: Input tensor, shape (M, N)
        weight: Weight tensor, shape (N,) - broadcasts along M dimension
        residual: Residual tensor, shape (M, N)
        out_type: Output data type (SHType.bf16, SHType.fp16, or None)
        eps: Small constant for numerical stability (default: 1e-5)

    Returns:
        output: Result tensor, shape (M, N)
    """
    # Step 1: Compute sum of squares along last dimension
    sum_sq = np.sum(x ** 2, axis=-1, keepdims=True)

    # Step 2: Compute RMS normalization factor: 1/sqrt(mean + eps)
    rms = 1.0 / np.sqrt(sum_sq / x.shape[-1] + eps)

    # Step 3: Normalize input: x * rms
    normalized = np.multiply(x, rms)

    # Step 4: Scale by weight
    scaled = np.multiply(normalized, weight)

    # Step 5: Add residual
    output = np.add(scaled, residual)

    # Step 6: Type conversion
    if out_type == SHType.fp16:
        output = output.astype(np.float16)
    elif out_type == SHType.bf16:
        output = fp32tobf16_round(output).astype(np.float32)

    return output


def rms_norm_gated(x, weight, gate, out_type=None, eps=1e-5):
    """RMSNormGated golden: output = RMSNorm(x) * SiLU(gate)

    Args:
        x: Input tensor, shape (M, N)
        weight: RMSNorm weight tensor, shape (N,)
        gate: Gate tensor, shape (M, N)
        out_type: Output data type (SHType.bf16, SHType.fp16, or None)
        eps: Small constant for numerical stability (default: 1e-5)

    Returns:
        output: Result tensor, shape (M, N)
    """
    sum_sq = np.sum(x ** 2, axis=-1, keepdims=True)
    rms = 1.0 / np.sqrt(sum_sq / x.shape[-1] + eps)
    normalized = np.multiply(x, rms)
    scaled = np.multiply(normalized, weight)
    # NOTE: use 'swish' (not 'silu') - lut_compute uses this name for SiLU
    silu_gate = lut_compute(gate, 'bf16', 'bf16', 'swish')
    output = np.multiply(scaled, silu_gate)
    if out_type == SHType.bf16:
        output = fp32tobf16_round(output).astype(np.float32)
    elif out_type == SHType.fp16:
        output = output.astype(np.float16)
    return output


def top_k_sampling(probs_k16, k_values, uniform_samples, max_rounds=32):
    tile_num, vocab_size_, num_tokens, _ = probs_k16.shape
    per_tile_vocab = vocab_size_ * 16
    global_vocab = tile_num * per_tile_vocab

    probs_flat = probs_k16.transpose(0, 2, 1, 3).reshape(tile_num, num_tokens, per_tile_vocab)
    probs_global = np.concatenate([probs_flat[t] for t in range(tile_num)], axis=-1)
    # probs_global: (num_tokens, global_vocab)

    output = np.zeros((tile_num, num_tokens), dtype=np.int32)

    import struct

    def _to_bf16(val):
        """将fp32截断为bf16精度（匹配NPU的bf16比较）。"""
        bits = struct.unpack('I', struct.pack('f', np.float32(val)))[0]
        return struct.unpack('f', struct.pack('I', (bits >> 16) << 16))[0]

    for n in range(num_tokens):
        p = probs_global[n].astype(np.float32)  # use fp32 to match NPU precision
        k = int(k_values[0, n])

        # 初始化: low = 0, high = max(p)
        low = np.float32(0.0)
        high = np.float32(np.max(p))
        accepted = False
        sampled_id = 0

        for r in range(max_rounds):
            if accepted:
                break

            u = np.float32(uniform_samples[0, n, r])

            # --- Step 1: FilteredReduceSum ---
            # NPU使用bf16比较: _bfv > _low_bf16
            low_bf16 = _to_bf16(low)
            mask_low = p > low_bf16
            s_total = np.float32(np.sum(p[mask_low]))

            if s_total <= 0:
                break

            # --- Step 3: 逆变换采样 ---
            # 阈值 = u * S_total (fp32乘法，匹配软件浮点)
            threshold = np.float32(u * s_total)
            cum = np.float32(0.0)
            sampled_j = -1
            pivot_1 = np.float32(0.0)

            for i in range(global_vocab):
                if p[i] > low_bf16:
                    cum = np.float32(cum + p[i])
                    if cum > threshold:
                        sampled_j = i
                        pivot_1 = np.float32(p[i])
                        break

            # 回退: 取最后一个p > low的元素
            if sampled_j < 0:
                for i in range(global_vocab - 1, -1, -1):
                    if p[i] > low_bf16:
                        sampled_j = i
                        pivot_1 = np.float32(p[i])
                        break

            if sampled_j < 0:
                break

            # --- Step 5: 计算pivot_2 = (pivot_1 + high) / 2 ---
            pivot_2 = np.float32((pivot_1 + high) / 2.0)

            # --- Step 6: FilteredCount ---
            # NPU使用bf16比较: _bfv > _pivot_bf16
            p1_bf16 = _to_bf16(pivot_1)
            p2_bf16 = _to_bf16(pivot_2)
            gc1 = int(np.sum(p > p1_bf16))
            gc2 = int(np.sum(p > p2_bf16))

            # --- Step 8: 双枢轴更新 ---
            # f(pivot) = 1 iff count(p_i > pivot) < k
            if gc1 < k:
                accepted = True
                sampled_id = sampled_j
            elif gc2 <= k:
                if pivot_1 > low:
                    low = pivot_1
                if pivot_2 < high:
                    high = pivot_2
            else:
                if pivot_2 > low:
                    low = pivot_2

        if not accepted:
            # 回退: 选择概率最高的元素 (argmax)
            sampled_id = int(np.argmax(p))

        # 所有tile输出相同结果（tile 0决定，广播到其他tile）
        for t in range(tile_num):
            output[t, n] = sampled_id

    return output


def top_p_sampling(probs_k16, p_values, uniform_samples, max_rounds=32):
    tile_num, vocab_size_, num_tokens, _ = probs_k16.shape
    per_tile_vocab = vocab_size_ * 16
    global_vocab = tile_num * per_tile_vocab

    probs_flat = probs_k16.transpose(0, 2, 1, 3).reshape(tile_num, num_tokens, per_tile_vocab)
    probs_global = np.concatenate([probs_flat[t] for t in range(tile_num)], axis=-1)

    output = np.zeros((tile_num, num_tokens), dtype=np.int32)

    import struct

    def _to_bf16(val):
        bits = struct.unpack('I', struct.pack('f', np.float32(val)))[0]
        return struct.unpack('f', struct.pack('I', (bits >> 16) << 16))[0]

    for n in range(num_tokens):
        p = probs_global[n].astype(np.float32)
        p_threshold = np.float32(p_values[0, n])

        low = np.float32(0.0)
        high = np.float32(np.max(p))
        accepted = False
        sampled_id = 0

        for r in range(max_rounds):
            if accepted:
                break

            u = np.float32(uniform_samples[0, n, r])

            # --- Step 1: FilteredReduceSum ---
            low_bf16 = _to_bf16(low)
            mask_low = p > low_bf16
            s_total = np.float32(np.sum(p[mask_low]))

            if s_total <= 0:
                break

            # --- Step 3: 逆变换采样 ---
            threshold = np.float32(u * s_total)
            cum = np.float32(0.0)
            sampled_j = -1
            pivot_1 = np.float32(0.0)

            for i in range(global_vocab):
                if p[i] > low_bf16:
                    cum = np.float32(cum + p[i])
                    if cum > threshold:
                        sampled_j = i
                        pivot_1 = np.float32(p[i])
                        break

            if sampled_j < 0:
                for i in range(global_vocab - 1, -1, -1):
                    if p[i] > low_bf16:
                        sampled_j = i
                        pivot_1 = np.float32(p[i])
                        break

            if sampled_j < 0:
                break

            # --- Step 5: pivot_2 = (pivot_1 + high) / 2 ---
            pivot_2 = np.float32((pivot_1 + high) / 2.0)

            # --- Step 6: FilteredSum (Top-P: 浮点求和替代整数计数) ---
            p1_bf16 = _to_bf16(pivot_1)
            p2_bf16 = _to_bf16(pivot_2)
            gs1 = np.float32(np.sum(p[p > p1_bf16]))
            gs2 = np.float32(np.sum(p[p > p2_bf16]))

            # --- Step 8: 双枢轴更新 ---
            # f(pivot) = 1 iff sum(p_i > pivot) <= P
            if gs1 <= p_threshold:
                accepted = True
                sampled_id = sampled_j
            elif gs2 <= p_threshold:
                if pivot_1 > low:
                    low = pivot_1
                if pivot_2 < high:
                    high = pivot_2
            else:
                if pivot_2 > low:
                    low = pivot_2

        if not accepted:
            sampled_id = int(np.argmax(p))

        for t in range(tile_num):
            output[t, n] = sampled_id

    return output


def l2_norm(t1, out_type, eps=1e-5):
    """
    L2 Normalization: y = x / sqrt(sum(x²) + eps)

    Args:
        t1: Input tensor, shape (M, N)
        out_type: Output data type
        eps: epsilon for numerical stability

    Returns:
        Normalized tensor, same shape as input
    """
    # sum(x²) along last dimension
    sum_sq = np.sum(np.square(t1), axis=-1, keepdims=True)
    # rsqrt(sum + eps)
    inv = 1.0 / np.sqrt(sum_sq + eps)
    # x * inv
    res = np.multiply(t1, inv)

    if out_type == SHType.fp16:
        res = res.astype(np.float16)
    elif out_type == SHType.bf16:
        res = fp32tobf16_round(res).astype(np.float32)

    return res
