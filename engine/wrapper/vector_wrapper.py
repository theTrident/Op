import torch
import numpy as np
from AGOPS.engine.core import read_data, write_data_to_bin
from AGOPS.engine.core import vector_core
from AGOPS.utility import SHType, VectorAttrs
if torch.cuda.is_available():
    import DB500_CUDAOPS as cops


def reducesum(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        axis = attrs.get('axis', -1)
        keepdims = attrs.get('keepdims', True)
        res = vector_core.reducesum(i_list[0], axis=axis, keepdims=keepdims, out_type=tensor_out_list[0].dtype)
    else:
        i_list = read_data(tensor_list, use_torch=True)
        x1 = i_list[0]
        out = torch.empty_like(x1)
        out = cops.reducesum(x1.reshape(-1, x1.shape[-1]))
        if (out.dtype == torch.bfloat16):
            out = out.to(torch.float32)
        res = out.numpy()

    write_data_to_bin(res.copy(), tensor_out_list[0])

def topk_reducesum_topk(tensor_in_list, tensor_out_list, attrs: dict = {}):
    i_list = read_data(tensor_in_list)  # 4, m , 8, 32
    t_t1 = torch.from_numpy(i_list[0])
    topk2 = torch.topk(t_t1, 2, -1)  # 4, m, 8, 2
    rds = torch.sum(topk2[0], dim=-1)  # 4, m, 8
    topk4 = torch.topk(rds, 4, -1)  # 4, m, 4
    write_data_to_bin(topk4[0].numpy().copy(), tensor_out_list[0])
    # write_data_to_bin(i_list[0][:,:4,:,:].copy(), tensor_out_list[1])
    write_data_to_bin(topk2[0][:, :4].numpy().copy(), tensor_out_list[1])


def reducesum_div_muls(tensor_in_list, tensor_out_list, attrs: dict = {}):
    i_list = read_data(tensor_in_list)  # m 256
    t_t1 = torch.from_numpy(i_list[0])
    rds = torch.sum(t_t1, dim=-1, keepdim=True)  # m 1
    div = torch.div(t_t1, rds)  # m 256
    muls = div * attrs['scalar']  # m 256
    write_data_to_bin(muls.numpy().copy(), tensor_out_list[0])
    '''debug'''
    # m = i_list[0].shape[-2]
    # write_data_to_bin(t_t1.reshape(4, 4, 4, 4, 256)[:,:,:1,:,:].numpy().copy(), tensor_out_list[1])
    # write_data_to_bin(rds.reshape(4, m//16, 4, 4, 1)[:,:,:1,:,:].numpy().copy(), tensor_out_list[1])
    # write_data_to_bin(muls[:,:i_list[0].shape[1]//4,:].numpy().copy(), tensor_out_list[2])


def vvv(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        if attrs['vvv_op'] == 'Mul':
            res = torch.mul(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
        elif attrs['vvv_op'] == 'Sub':
            res = torch.sub(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
        elif attrs['vvv_op'] == 'Add':
            res = torch.add(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
        elif attrs['vvv_op'] == 'Div':
            res = torch.div(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
        # write_data_to_bin(i_list[0].reshape(4, 3, 4, 16, 16)[:,0,0,:,:].copy(), tensor_out_list[1])
        # write_data_to_bin(i_list[1][:,0,:,:].copy(), tensor_out_list[2])
        # write_data_to_bin(res.reshape(4, 3, 4,16, 16)[:, 0, 0, :, :].numpy().copy(), tensor_out_list[3])

        # write_data_to_bin(res.reshape(4, 16, 4,16, 16)[:, 0, 0, :, :].numpy().copy(), tensor_out_list[3])
        # write_data_to_bin(i_list[0].reshape(4, 16, 4, 4, 448)[:,:,:1,:,:].copy(), tensor_out_list[1])
        # write_data_to_bin(i_list[1][:,:,:].copy(), tensor_out_list[1])
        # write_data_to_bin(res.reshape(4, 16, 4, 4, 448)[:, :, :1, :, :].numpy().copy(), tensor_out_list[1])
    else:
        i_list = read_data(tensor_list, use_torch=1)

        lop_tensor = i_list[0]
        rop_tensor = i_list[1]
        out = torch.empty_like(i_list[0])

        if attrs['vvv_op'] == 'Mul':
            res = cops.mul(lop_tensor, rop_tensor, out)
        elif attrs['vvv_op'] == 'Sub':
            res = cops.sub(lop_tensor, rop_tensor, out)
        elif attrs['vvv_op'] == 'Add':
            res = cops.add(lop_tensor, rop_tensor, out)
        elif attrs['vvv_op'] == 'Div':
            res = cops.div(lop_tensor, rop_tensor, out)

        if i_list[0].dtype == torch.bfloat16:
            res = res.float()
    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])

def divs(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        scalar = attrs['scalar']
        res = torch.div(torch.from_numpy(i_list[0]), scalar)
    else:
        i_list = read_data(tensor_list, use_torch=1)
        out = torch.empty_like(i_list[0])
        res = cops.divs(i_list[0], scalar, out).to(torch.float32)
    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])

def add(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        res = torch.add(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
    else:
        i_list = read_data(tensor_list, use_torch=1)
        out = torch.empty_like(i_list[0])
        res = cops.add(i_list[0], i_list[1], out).to(torch.float32)

    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])

def div(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        res = torch.div(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
    else:
        i_list = read_data(tensor_list, use_torch=1)
        out = torch.empty_like(i_list[0])
        res = cops.div(i_list[0], i_list[1], out).to(torch.float32)
    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])


def exp(tensor_list, tensor_out_list, attrs: dict = {}):
    i_list = read_data(tensor_list)
    res = vector_core.exp(i_list[0], out_type=tensor_out_list[0].dtype)
    write_data_to_bin(res.copy(), tensor_out_list[0])


def mul(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        res = torch.mul(torch.from_numpy(i_list[0]), torch.from_numpy(i_list[1]))
    else:
        i_list = read_data(tensor_list, use_torch=1)
        out = torch.empty_like(i_list[0])
        res = cops.mul(i_list[0], i_list[1], out).to(torch.float32)

    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])


def vsv(tensor_list, tensor_out_list, attrs: dict = {}):
    if not torch.cuda.is_available():
        i_list = read_data(tensor_list)
        scalar = attrs['scalar']
        if attrs['vsv_op'] == 'Muls':
            res = torch.mul(torch.from_numpy(i_list[0]), scalar)
        elif attrs['vsv_op'] == 'Subs':
            res = torch.sub(torch.from_numpy(i_list[0]), scalar)
        elif attrs['vsv_op'] == 'Adds':
            res = torch.add(torch.from_numpy(i_list[0]), scalar)
        
        # write_data_to_bin(i_list[0][:,:8, :].copy(), tensor_out_list[1])

    else:
        i_list = read_data(tensor_list, use_torch=1)

        lop_tensor = i_list[0]
        out = torch.empty_like(i_list[0])

        if attrs['vsv_op'] == 'Muls':
            res = cops.muls(lop_tensor, scalar, out)
        elif attrs['vsv_op'] == 'Subs':
            res = cops.subs(lop_tensor, scalar, out)
        elif attrs['vsv_op'] == 'Adds':
            res = cops.adds(lop_tensor, scalar, out)
        elif attrs['vsv_op'] == 'Divs':
            res = cops.divs(lop_tensor, scalar, out)

        if i_list[0].dtype == torch.bfloat16:
            res = res.float()

    write_data_to_bin(res.numpy().copy(), tensor_out_list[0])


def cast(tensor_list, tensor_out_list, attrs: dict = {}):
    i_list = read_data(tensor_list)
    res = i_list[0].astype(np.float32)
    write_data_to_bin(res.copy(), tensor_out_list[0])


def softmax(tensor_list, out_list, attrs = {}):
    if attrs.get('mode') == 'global':
        # Cross-tile global softmax
        nd_list = read_data(tensor_list)
        data = nd_list[0]  # (tile_num, c1, m, c16), float32
        tile_num, c1, m_dim, c16 = data.shape
        # (tile_num, c1, m, c16) -> (tile_num, m, c1, c16) -> (tile_num, m, c1*c16)
        data = np.transpose(data, [0, 2, 1, 3]).reshape(tile_num, m_dim, c1 * c16)
        # -> (m, tile_num, c1*c16) -> (m, tile_num*c1*c16) for global softmax
        data = np.transpose(data, [1, 0, 2]).reshape(m_dim, tile_num * c1 * c16)
        _res = torch.nn.functional.softmax(torch.tensor(data, dtype=torch.float32), dim=-1)
        # (m, tile_num*c1*c16) -> (m, tile_num, c1, c16) -> (tile_num, c1, m, c16)
        res = np.transpose(_res.numpy().reshape(m_dim, tile_num, c1, c16), [1, 2, 0, 3]).copy()
        write_data_to_bin(res, out_list[0])
        return

    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)

        nd_list[0] = np.transpose(nd_list[0], [0, 2, 1, 3])
        nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], nd_list[0].shape[1], np.prod(nd_list[0].shape[2:])))
        # res = vector_core.softmax(nd_list[0], out_list[0].dtype)
        if 'scalar' in attrs:
            muls =  torch.mul(torch.tensor(nd_list[0]), attrs['scalar'])
            _res = torch.nn.functional.softmax(muls, dim=-1)
        else:
            _res = torch.nn.functional.softmax(torch.tensor(nd_list[0]), dim=-1)
        __res = _res.reshape(_res.shape[0], _res.shape[1], _res.shape[2] // 16, 16)
        res = np.transpose(__res.numpy(), [0, 2, 1, 3]).copy()
    else:
        i_list = read_data(tensor_list, use_torch=True)

        i_list[0] = np.transpose(i_list[0], [0, 2, 1, 3])
        i_list[0] = i_list[0].reshape((i_list[0].shape[0], i_list[0].shape[1], np.prod(i_list[0].shape[2:])))

        x1 = i_list[0]

        if 'scalar' in attrs:
            muls = cops.muls(x1, attrs['scalar'])
            _res = cops.softmax(muls, muls)
        else:
            _res = cops.softmax(x1, x1)

        __res = _res.reshape(_res.shape[0], _res.shape[1], _res.shape[2] // 16, 16)
        res = np.transpose(__res.numpy(), [0, 2, 1, 3]).copy()

    write_data_to_bin(res, out_list[0])


def layernorm(tensor_list, out_list, attrs: dict = {}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    original_shape = input_data.shape

    weight = nd_list[1] if len(nd_list) > 1 else None
    bias = nd_list[2] if len(nd_list) > 2 else None

    epsilon = attrs.get(VectorAttrs.eps, 1e-5)
    num_channels = attrs.get(VectorAttrs.num_channels, None)

    if len(original_shape) == 4:
        input_data = np.transpose(input_data, (2, 0, 1, 3))
        input_data = input_data.reshape((input_data.shape[0], np.prod(input_data.shape[1:])))
        if weight is not None:
            weight = weight.reshape(np.prod(weight.shape))
        if bias is not None:
            bias = bias.reshape(np.prod(bias.shape))

    res = vector_core.layernorm(input_data, weight, bias, epsilon, out_list[0].dtype, num_channels=num_channels)

    if len(original_shape) == 4:
        s = original_shape
        res = res.reshape((res.shape[0], s[0], s[1], s[-1]))
        res = np.transpose(res, (1, 2, 0, 3))

    write_data_to_bin(res.copy(), out_list[0])

def group_norm(tensor_list, out_list, attrs = {}):
    use_torch = False
    nd_list = read_data(tensor_list)
    channel_num = attrs[VectorAttrs.num_channels]
    group_num = attrs[VectorAttrs.num_groups]
    channel_per_G = channel_num // group_num
    group_num_per_tile = group_num // 16

    # Calculate elements_per_group from tile layout (C16 = 16 is fixed)
    # This ensures consistent behavior regardless of global padding in num_channels
    elements_per_group = 16 // group_num_per_tile

    # Calculate padded_per_group (8-aligned, independent of channel_per_G)
    c_valid = attrs.get(VectorAttrs.pergroup_valid_len, 0)
    pergroup_valid = c_valid if c_valid > 0 else elements_per_group
    padded_per_group = ((pergroup_valid + 7) // 8) * 8
    with_batch = 1 if VectorAttrs.with_batch in attrs else 0
    batch_num = 1 if VectorAttrs.with_batch not in attrs else nd_list[0].shape[attrs[VectorAttrs.with_batch]]
    # for with batch group norm.
    input_ops = [nd_list[0]]
    res_ops = []
    if use_torch:
        nd_list[0] = nd_list[0].transpose((1, 0, 2, 3, 4, 5)).copy(order='C')
        B, tile, H, GC, W, C16 = nd_list[0].shape
        if padded_per_group < 16: # g at last axis
            nd_list[0] = nd_list[0].reshape(B, tile, H, GC, W, group_num_per_tile, C16 // group_num_per_tile)
            nd_list[0] = nd_list[0].transpose((0, 1, 5, 3, 4, 2, 6))
            nd_list[0] = nd_list[0].reshape(B, tile, group_num_per_tile, H * W * GC * (C16 // group_num_per_tile))
            nd_list[1] = nd_list[1].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
            nd_list[2] = nd_list[2].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
        else:
            if GC != group_num_per_tile: # both has channel and group at GC.
                nd_list[0] = nd_list[0].reshape(B, tile, H, group_num_per_tile, GC // group_num_per_tile, W, C16)
                nd_list[0] = nd_list[0].transpose(0, 1, 3, 2, 5, 4, 6)
                nd_list[0] = nd_list[0].reshape(B, tile, group_num_per_tile, H, GC // group_num_per_tile, W, C16)
                nd_list[1] = nd_list[1].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
                nd_list[2] = nd_list[2].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
            else: # GC only has G.
                valid_len = attrs[VectorAttrs.pergroup_valid_len]
                nd_list[0] = nd_list[0][:,:,:,:,:,:valid_len]
                nd_list[0] = nd_list[0].transpose(0, 1, 3, 5, 2, 4)
                nd_list[0] = nd_list[0].reshape(B, tile * GC * valid_len, H, W)

                nd_list[1] = nd_list[1].reshape(tile, GC, C16)
                nd_list[1] = nd_list[1][:, :, :valid_len]
                nd_list[1] = nd_list[1].reshape(tile*GC*valid_len)

                nd_list[2] = nd_list[2].reshape(tile, GC, C16)
                nd_list[2] = nd_list[2][:, :, :valid_len]
                nd_list[2] = nd_list[2].reshape(tile*GC*valid_len)

        t_in = torch.from_numpy(nd_list[0])
        t_weight = torch.from_numpy(nd_list[1])
        t_bias = torch.from_numpy(nd_list[2])
        
        out = torch.nn.functional.group_norm(t_in, 32, t_weight, t_bias, 1e-5)
        out = out.reshape(B, tile, GC, valid_len, H, W)
        out = out.permute(1, 0, 4, 2, 5, 3)
        out = torch.nn.functional.pad(out, (0, C16-valid_len))
        res = out.detach().numpy()
        write_data_to_bin(res, out_list)
    else:
        if with_batch:
            nd_list[0] = nd_list[0].transpose((1, 0, 2, 3, 4, 5)).copy(order='C')
            _s = nd_list[0].shape
            nd_list[0] = nd_list[0].reshape((*_s[:2], 1, *_s[2:]))
            input_ops = np.split(nd_list[0], nd_list[0].shape[0], axis=0)
            for i, t in enumerate(input_ops):
                input_ops[i] = np.squeeze(t, axis=0)
        for i in range(batch_num):
            nd_list[0] = input_ops[i]
            if padded_per_group < 16: # g at last axis
                tile, B, H, GC, W, C16 = nd_list[0].shape
                nd_list[0] = nd_list[0].reshape(tile, B, H, GC, W, group_num_per_tile, C16 // group_num_per_tile)
                nd_list[0] = nd_list[0].transpose((0, 1, 5, 3, 4, 2, 6))
                nd_list[0] = nd_list[0].reshape(tile, group_num_per_tile, H * W * (C16//group_num_per_tile))
                nd_list[1] = nd_list[1].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
                nd_list[2] = nd_list[2].reshape(tile, group_num_per_tile, C16 // group_num_per_tile)
                c_pad = attrs[VectorAttrs.pergroup_valid_len] if VectorAttrs.pergroup_valid_len in attrs else 0
                res = vector_core.groupnorm(nd_list[0], nd_list[1], nd_list[2],
                                        attrs[VectorAttrs.num_channels],
                                        attrs[VectorAttrs.num_groups], H, W, c_pad,
                                        padded_per_group=padded_per_group,
                                        out_type=out_list[0].dtype)

                res = res.reshape(tile, B, group_num_per_tile, W, H, C16 // group_num_per_tile)
                res = res.transpose((0, 1, 4, 3, 2, 5)).reshape(out_list[0].shape).copy(order='C')
                res = np.expand_dims(res, axis =0)
                res_ops.append(res)
            else:
                tile, B, H, GC, W, C16 = nd_list[0].shape
                if GC > group_num_per_tile:
                    nd_list[0] = nd_list[0].reshape(tile, B, H, group_num_per_tile, GC // group_num_per_tile, W, C16)
                    nd_list[0] = nd_list[0].transpose((0, 1, 3, 2, 5, 4, 6)).squeeze(axis=1)
                    nd_list[0] = nd_list[0].reshape(tile, group_num_per_tile, np.prod(nd_list[0].shape[2:]))
                    nd_list[1] = nd_list[1].reshape(tile, group_num_per_tile, channel_per_G)
                    nd_list[2] = nd_list[2].reshape(nd_list[1].shape)
                    c_pad = attrs[VectorAttrs.pergroup_valid_len] if VectorAttrs.pergroup_valid_len in attrs else 0
                    res = vector_core.groupnorm(nd_list[0], nd_list[1], nd_list[2],
                                             attrs[VectorAttrs.num_channels],
                                             attrs[VectorAttrs.num_groups], H, W, c_pad,
                                             padded_per_group=padded_per_group,
                                             out_type=out_list[0].dtype)

                    res = res.reshape(tile, B, group_num_per_tile, H, W, GC//group_num_per_tile, C16)
                    res = res.transpose(0, 1, 3, 2, 5, 4, 6).reshape((tile, B, H, GC, W, C16)).copy(order='C')
                    res = np.expand_dims(res, 0)
                    res_ops.append(res)
                else:
                    nd_list[0] = nd_list[0].transpose((0, 1, 3, 2, 4, 5))
                    nd_list[0] = nd_list[0].reshape((tile, GC, H * W * C16))
                    nd_list[1] = nd_list[1].reshape(tile, GC, C16)
                    nd_list[2] = nd_list[2].reshape(tile, GC, C16)
                    c_pad = attrs[VectorAttrs.pergroup_valid_len] if VectorAttrs.pergroup_valid_len in attrs else 0
                    res = vector_core.groupnorm(nd_list[0], nd_list[1], nd_list[2],
                                             attrs[VectorAttrs.num_channels],
                                             attrs[VectorAttrs.num_groups], H, W, c_pad,
                                             padded_per_group=padded_per_group,
                                             out_type=out_list[0].dtype)

                    res = res.reshape(tile, B, GC, H, W, C16)
                    res = res.transpose((0, 1, 3, 2, 4, 5)).reshape((tile, B, H, GC, W, C16)).copy(order='C')
                    res = np.expand_dims(res, 0)
                    res_ops.append(res)

        res = np.concatenate(res_ops, 0)
        if with_batch:
            res = np.squeeze(res.transpose((1, 0, 2, 3, 4, 5, 6)).copy(order='C'), axis=2)
        else:
            res = np.squeeze(res, axis=0)

        write_data_to_bin(res, out_list[0])

def RMSNorm(tensor_list, out_list, attrs = {}):
    nd_list = read_data(tensor_list)
    is_lora = False #if len(out_list) == 1 else True
    if 'mode' in attrs and attrs['mode'] == 'group':
        if 'group_num' in attrs and attrs['group_num'] >=1:
            group_num = attrs['group_num']
            s = nd_list[0].shape
            if len(s) == 5:
                nd_list[0] = nd_list[0].reshape(s[0], s[1], s[2]*s[3], s[4])
                s = nd_list[0].shape
            t, b = s[0], s[2]

            tile_used = attrs.get('tile_used', t)
            group_num_int = int(group_num)
            valid_data = nd_list[0][:tile_used]

            q = valid_data.reshape(tile_used // group_num_int, s[1] * group_num_int, s[2], s[3])
            qs = np.repeat(q, repeats=group_num, axis=0)
            qs = np.transpose(qs, (0, 2, 1, 3))

            s = qs.shape
            qs = qs.reshape(s[0], s[1], np.prod(s[2:]))
            orign_q = np.transpose(valid_data, (0, 2, 1, 3))
            orign_q = orign_q.reshape(tile_used, b, np.prod(orign_q.shape[2:]))
            ws = nd_list[1][:tile_used]

            tmp = np.sum(np.square(qs), -1)
            rms = 1 / np.sqrt(np.add(np.multiply(tmp, 1 / qs.shape[-1]).reshape(qs.shape[0], qs.shape[1],1), attrs['eps']))

            a = np.multiply(orign_q, rms)
            weight_dim = ws.shape[-1]
            res = np.multiply(a, ws.reshape(ws.shape[0], 1, weight_dim))

            out_dtype = out_list[0].dtype
            if out_dtype == SHType.fp16:
                res = res.astype(np.float16)
            elif out_dtype == SHType.bf16:
                res = vector_core.fp32tobf16_round(res).astype(np.float32)

            s_orig = valid_data.shape
            real_res = res.reshape(tile_used, b, s_orig[1], s_orig[3])
            real_res = np.transpose(real_res, (0, 2, 1, 3))

            if tile_used < t:
                output_shape = (t, real_res.shape[1], real_res.shape[2], real_res.shape[3])
                output = np.zeros(output_shape, dtype=real_res.dtype)
                output[:tile_used] = real_res
                write_data_to_bin(output.copy(), out_list[0])
            else:
                write_data_to_bin(real_res.copy(), out_list[0])
        elif'group_num' in attrs and attrs['group_num'] <1:
            group_num = attrs['group_num']
            s = nd_list[0].shape
            t, C1, b, C2 = s[0], s[1], s[2], s[3]

            tile_used = attrs.get('tile_used', t)
            valid_data = nd_list[0][:tile_used]
            ws = nd_list[1][:tile_used]

            group_per_c1 = int(1 / group_num)

            # DLT interleaving for RMS computation
            x = valid_data.reshape(tile_used, int(C1 * group_num), group_per_c1, b, C2)
            x = x.transpose(0, 3, 2, 1, 4)
            x = x.reshape(tile_used, int(b / group_num), int(C1 * group_num), C2)
            qs = x.reshape(tile_used, int(b / group_num), int(C1 * C2 * group_num))

            # Compute RMS per group (float32 for precision)
            qs_f32 = qs.astype(np.float32)
            tmp = np.sum(np.square(qs_f32), -1, keepdims=True)
            rms = 1 / np.sqrt(np.add(np.multiply(tmp, 1/attrs['valid_length']), attrs['eps']))

            normalized = np.multiply(qs_f32, rms)

            # Inverse DLT back to original layout
            normalized = normalized.reshape(tile_used, int(b / group_num), int(C1 * group_num), C2)
            normalized = normalized.reshape(tile_used, b, group_per_c1, int(C1 * group_num), C2)
            normalized = normalized.transpose(0, 3, 2, 1, 4)
            normalized = normalized.reshape(tile_used, C1, b, C2)

            # Apply weight in original layout
            ws_f32 = ws.astype(np.float32)
            ws_reshaped = ws_f32.reshape(tile_used, C1, C2)[:, :, np.newaxis, :]
            res = np.multiply(normalized, ws_reshaped)

            out_dtype = out_list[0].dtype
            if out_dtype == SHType.fp16:
                real_res = res.astype(np.float16)
            elif out_dtype == SHType.bf16:
                real_res = vector_core.fp32tobf16_round(res).astype(np.float32)
            else:
                real_res = res

            if tile_used < t:
                output = np.zeros((t, C1, b, C2), dtype=real_res.dtype)
                output[:tile_used] = real_res
                write_data_to_bin(output.copy(), out_list[0])
            else:
                write_data_to_bin(real_res.copy(), out_list[0])

    
    else:
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            if tensor_list[0].shape[-1] != tensor_list[1].shape[-1]:
                nd_list[1] = nd_list[1][:,:,:nd_list[0].shape[-1]]
            nd_list[0] = np.transpose(nd_list[0], (2, 0, 1, 3))
            nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], np.prod(nd_list[0].shape[1:])))
            nd_list[1] = nd_list[1].reshape(np.prod(nd_list[1].shape))
        res = vector_core.rms_norm(nd_list[0], nd_list[1], out_list[0].dtype, is_lora=is_lora)
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            real_res = res[0] if is_lora else res
            s = tensor_list[0].shape
            real_res = real_res.reshape((real_res.shape[0], s[0], s[1], s[-1]))
            real_res = np.transpose(real_res, (1, 2, 0, 3))
            if is_lora:
                res = list(res)
                res[0] = real_res
            else:
                res = real_res

        if is_lora:
            s = tensor_list[0].shape
            res[1] = res[1].reshape(s[2], s[0], s[1], s[3])
            res[1] = np.transpose(res[1], (1, 2, 0, 3))
            res[2] = res[2].reshape((1, res[2].shape[0] // 16, 16))
            res[2] = np.repeat(res[2], res[1].shape[0], 0)
            res_1_width = out_list[1].ele_bytes
            pad_length = (res[2].shape[-1] * res_1_width + 127) // 128 * 128 // res_1_width - res[2].shape[-1]
            res[2] = np.pad(res[2], ((0, 0), (0, 0), (0, pad_length)), 'constant', constant_values= 0)
            write_data_to_bin(res[0].copy(order='C'), [out_list[0]])
            write_data_to_bin(res[1].copy(order='C'), [out_list[1]])
            write_data_to_bin(res[2].copy(order='C'), [out_list[2]])
        else:
            write_data_to_bin(res.copy(), out_list[0])

def rms_pow_reduce(tensor_list, out_list, attrs: dict = {}):
    """RMSPowReduceKernel wrapper: Compute sum(x^2) along last dimension

    Args:
        tensor_list: List containing input tensor
        out_list: List containing output tensor for sum_squared
        attrs: Attributes dict (optional)
    """
    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)
        res = vector_core.rms_pow_reduce(nd_list[0], out_list[0].dtype)
    else:
        # CUDA implementation (if available)
        nd_list = read_data(tensor_list, use_torch=True)
        res = vector_core.rms_pow_reduce(nd_list[0].cpu().numpy(), out_list[0].dtype)

    write_data_to_bin(res.copy(), out_list[0])


def rms_muls_adds_rsqrt(tensor_list, out_list, attrs: dict = {}):
    """RMSMulsAddsRsqrtKernel wrapper: rsqrt(sum * scale + eps)

    Fused operation: muls + adds + rsqrt

    Args:
        tensor_list: List containing sum_squared tensor
        out_list: List containing output tensor for rms_factor
        attrs: Attributes dict with 'valid_length' and 'eps' (optional)
    """
    valid_length = attrs.get(VectorAttrs.valid_len, tensor_list[0].shape[-1])
    eps = attrs.get(VectorAttrs.eps, 1e-5)

    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)
        res = vector_core.rms_muls_adds_rsqrt(nd_list[0], valid_length, eps, out_list[0].dtype)
    else:
        # CUDA implementation (if available)
        nd_list = read_data(tensor_list, use_torch=True)
        res = vector_core.rms_muls_adds_rsqrt(nd_list[0].cpu().numpy(), valid_length, eps, out_list[0].dtype)

    write_data_to_bin(res.copy(), out_list[0])

def top_k(tensor_list, out_list, attrs = {}):
    nd_list = read_data(tensor_list)
    out = vector_core.top_k(nd_list[0], attrs['K'], -1)
    write_data_to_bin(out[0], out_list[0])
    write_data_to_bin(out[1], out_list[1])


def global_top_k(tensor_list, out_list, attrs = {}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    k = attrs['K']
    tile_num = input_data.shape[0]
    input_len = input_data.shape[1]
    t_input = torch.from_numpy(input_data)

    # local topk
    local_topk = torch.topk(t_input, k, dim=-1)
    local_values = local_topk.values
    local_indices = local_topk.indices
    
    # collect
    all_values = local_values.flatten()
    
    # global topk
    global_topk = torch.topk(all_values, k)
    global_top_values = global_topk.values
    positions = global_topk.indices
    
    # global_index
    final_global_indices = torch.zeros(k, dtype=torch.long)
    for i in range(k):
        pos = positions[i].item()
        tile_id = pos // k
        value_rank = pos % k
        local_index = local_indices[tile_id, value_rank].item()
        global_index = local_index + tile_id * input_len
        final_global_indices[i] = global_index
    
    # broadcast
    out_values = global_top_values.unsqueeze(0).repeat(tile_num, 1).numpy().astype(np.float32)
    out_indices = final_global_indices.unsqueeze(0).repeat(tile_num, 1).numpy().astype(np.int32)
    
    write_data_to_bin(out_values, out_list[0])
    write_data_to_bin(out_indices, out_list[1])


def topk_new(tensor_list, out_list, attrs: dict = {}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    k = attrs['K']
    
    tile_num = input_data.shape[0]
    c1 = input_data.shape[1]
    m = input_data.shape[2]
    vocab_size = c1 * 16
    
    t_input = torch.from_numpy(input_data)
    t_reshaped = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size)
    
    topk_result = torch.topk(t_reshaped, k, dim=-1)
    top_values = topk_result.values
    top_indices = topk_result.indices
    
    out_values = top_values.numpy().astype(np.float32)
    out_indices = top_indices.numpy().astype(np.int32)
    
    write_data_to_bin(out_values, out_list[0])
    write_data_to_bin(out_indices, out_list[1])


def global_topk_m(tensor_list, out_list, attrs: dict ={}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    k = attrs['K']

    tile_num = input_data.shape[0]
    c1 = input_data.shape[1]
    m = input_data.shape[2]
    vocab_size = c1 * input_data.shape[3]

    t_input = torch.from_numpy(input_data)
    t_reshaped = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size)
    local_topk = torch.topk(t_reshaped, k, dim=-1)
    local_values = local_topk.values
    local_indices = local_topk.indices

    all_values = local_values.permute(1, 0, 2).reshape(m, tile_num * k)
    global_topk = torch.topk(all_values, k, dim=-1)
    global_top_values = global_topk.values
    positions = global_topk.indices

    tile_ids = positions // k
    value_ranks = positions % k
    m_ids = torch.arange(m, device=positions.device).unsqueeze(1).expand(m, k)
    local_indices_m = local_indices.permute(1, 0, 2)
    final_local_indices = local_indices_m[m_ids, tile_ids, value_ranks]
    final_global_indices = final_local_indices + tile_ids * vocab_size

    out_values = global_top_values.unsqueeze(0).repeat(tile_num, 1, 1).numpy().astype(np.float32)
    out_indices = final_global_indices.unsqueeze(0).repeat(tile_num, 1, 1).numpy().astype(np.int32)

    write_data_to_bin(out_values, out_list[0])
    write_data_to_bin(out_indices, out_list[1])
    

def top2048(tensor_list, out_list, attrs: dict = {}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    k = attrs.get('K', 2048)

    tile_num = input_data.shape[0]
    c1 = input_data.shape[1]
    m = input_data.shape[2]
    vocab_size = c1 * input_data.shape[3]

    t_input = torch.from_numpy(input_data)
    t_reshaped = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size)

    topk_result = torch.topk(t_reshaped, k, dim=-1)
    top_values = topk_result.values
    top_indices = topk_result.indices

    out_values = top_values.numpy().astype(np.float32)
    out_indices = top_indices.numpy().astype(np.int32)

    write_data_to_bin(out_values, out_list[0])
    write_data_to_bin(out_indices, out_list[1])


# def optim_top2048(tensor_list, out_list, attrs: dict = {}):
#     nd_list = read_data(tensor_list)
#     input_data = nd_list[0]
#     k = attrs.get('K', 2048)
#     bin_num = int(attrs.get('bin_num', 4096))

#     tile_num = input_data.shape[0]
#     c1 = input_data.shape[1]
#     m = input_data.shape[2]
#     vocab_size = c1 * input_data.shape[3]

#     assert k <= vocab_size, "K must be <= vocab size"
#     assert bin_num > 1, "bin_num must be > 1"

#     t_input = torch.from_numpy(input_data)
#     flat = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size).numpy()

#     out_values = np.empty((tile_num, m, k), dtype=np.float32)
#     out_indices = np.empty((tile_num, m, k), dtype=np.int32)

#     for tile_id in range(tile_num):
#         for row_id in range(m):
#             row = flat[tile_id, row_id]

#             min_v = float(np.min(row))
#             max_v = float(np.max(row))
#             if max_v <= min_v:
#                 vals = np.full((k,), row[0], dtype=np.float32)
#                 idx = np.arange(k, dtype=np.int32)
#                 out_values[tile_id, row_id] = vals
#                 out_indices[tile_id, row_id] = idx
#                 continue

#             scale = bin_num / (max_v - min_v + 1.0e-12)
#             bins = ((row - min_v) * scale).astype(np.int32)
#             bins = np.clip(bins, 0, bin_num - 1)
#             counts = np.bincount(bins, minlength=bin_num)

#             acc = 0
#             threshold_bin = 0
#             for b in range(bin_num - 1, -1, -1):
#                 c = int(counts[b])
#                 if acc + c >= k:
#                     threshold_bin = b
#                     break
#                 acc += c

#             hi_mask = bins > threshold_bin
#             hi_idx = np.nonzero(hi_mask)[0]
#             hi_vals = row[hi_idx]

#             need = k - hi_idx.size
#             th_idx = np.nonzero(bins == threshold_bin)[0]
#             th_vals = row[th_idx]

#             if need > 0:
#                 # Pick only what is needed from threshold bin.
#                 part = np.argpartition(-th_vals, need - 1)[:need]
#                 pick_idx = th_idx[part]
#                 pick_vals = th_vals[part]
#                 sel_idx = np.concatenate([hi_idx, pick_idx])
#                 sel_vals = np.concatenate([hi_vals, pick_vals])
#             else:
#                 sel_idx = hi_idx[:k]
#                 sel_vals = hi_vals[:k]

#             # Deterministic ordering: value desc, index asc.
#             order = np.lexsort((sel_idx, -sel_vals))
#             final_idx = sel_idx[order][:k].astype(np.int32)
#             final_vals = row[final_idx].astype(np.float32)
#             out_values[tile_id, row_id] = final_vals
#             out_indices[tile_id, row_id] = final_idx

#     write_data_to_bin(out_values, out_list[0])
#     write_data_to_bin(out_indices, out_list[1])


# def optim_top2048(tensor_list, out_list, attrs: dict = {}):
#     nd_list = read_data(tensor_list)
#     input_data = nd_list[0]
#     k = attrs.get('K', 2048)
#     bin_num = int(attrs.get('bin_num', 256))

#     tile_num = input_data.shape[0]
#     c1 = input_data.shape[1]
#     m = input_data.shape[2]
#     vocab_size = c1 * input_data.shape[3]

#     assert k <= vocab_size, "K must be <= vocab size"
#     assert bin_num > 1, "bin_num must be > 1"

#     t_input = torch.from_numpy(input_data)
#     flat = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size).numpy()

#     out_values = np.empty((tile_num, m, k), dtype=np.float32)
#     out_indices = np.empty((tile_num, m, k), dtype=np.int32)

#     for tile_id in range(tile_num):
#         for row_id in range(m):
#             row = flat[tile_id, row_id]

#             # Bit-based bucket mapping (same as optim_top2048 kernel)
#             v_bits = row.view(np.uint32)
#             u_bits = v_bits.copy()
#             neg_mask = (u_bits & 0x80000000) != 0
#             u_bits[neg_mask] = ~u_bits[neg_mask]
#             u_bits[~neg_mask] |= 0x80000000

#             bin_bits = int(np.log2(bin_num))
#             bin_shift = 32 - bin_bits
#             bins = (u_bits >> bin_shift).astype(np.int32)
#             bins = np.clip(bins, 0, bin_num - 1)
#             counts = np.bincount(bins, minlength=bin_num)

#             acc = 0
#             threshold_bin = 0
#             for b in range(bin_num - 1, -1, -1):
#                 c = int(counts[b])
#                 if acc + c >= k:
#                     threshold_bin = b
#                     break
#                 acc += c

#             hi_mask = bins > threshold_bin
#             hi_idx = np.nonzero(hi_mask)[0]
#             high_cnt = hi_idx.size
#             th_cnt = k - high_cnt
#             if th_cnt < 0:
#                 th_cnt = 0

#             out_vals = np.empty((k,), dtype=np.float32)
#             out_idxs = np.empty((k,), dtype=np.int32)

#             # High-bin elements: write directly (unordered)
#             if high_cnt > 0:
#                 high_take = min(high_cnt, k)
#                 out_idxs[:high_take] = hi_idx[:high_take].astype(np.int32)
#                 out_vals[:high_take] = row[hi_idx[:high_take]].astype(np.float32)
#                 write_pos = high_take
#             else:
#                 write_pos = 0

#             # Threshold-bin elements: pick best th_cnt (unordered)
#             if th_cnt > 0:
#                 th_idx = np.nonzero(bins == threshold_bin)[0]
#                 if th_idx.size > 0:
#                     th_vals = row[th_idx]
#                     th_take = min(th_cnt, th_idx.size)
#                     if th_take > 0:
#                         part = np.argpartition(-th_vals, th_take - 1)[:th_take]
#                         pick_idx = th_idx[part].astype(np.int32)
#                         out_idxs[write_pos:write_pos + th_take] = pick_idx
#                         out_vals[write_pos:write_pos + th_take] = row[pick_idx].astype(np.float32)
#                         write_pos += th_take

#             # Fill remaining with -inf/invalid index if any
#             if write_pos < k:
#                 out_vals[write_pos:] = -np.inf
#                 out_idxs[write_pos:] = -1

#             out_values[tile_id, row_id] = out_vals
#             out_indices[tile_id, row_id] = out_idxs

#     write_data_to_bin(out_values, out_list[0])
#     write_data_to_bin(out_indices, out_list[1])


def optim_top2048(tensor_list, out_list, attrs: dict = {}):
    nd_list = read_data(tensor_list)
    input_data = nd_list[0]
    k = attrs.get('K', 2048)

    tile_num = input_data.shape[0]
    c1 = input_data.shape[1]
    m = input_data.shape[2]
    vocab_size = c1 * input_data.shape[3]

    t_input = torch.from_numpy(input_data)
    t_reshaped = t_input.permute(0, 2, 1, 3).reshape(tile_num, m, vocab_size)

    topk_result = torch.topk(t_reshaped, k, dim=-1, sorted=False)
    top_values = topk_result.values
    top_indices = topk_result.indices

    out_values = top_values.numpy().astype(np.float32)
    out_indices = top_indices.numpy().astype(np.int32)

    write_data_to_bin(out_values, out_list[0])
    write_data_to_bin(out_indices, out_list[1])


def global_optim_top2048(tensor_list, out_list, attrs: dict):
    # TODO
    pass


def argmax(tensor_list, out_list, attrs: dict = {}):
    # ArgMax returns global index across tile axis for 4D inputs.
    nd_list = read_data(tensor_list)
    axis = attrs.get('axis', -1)
    res = vector_core.argmax(nd_list[0], axis=axis)
    write_data_to_bin(res, out_list[0])


def rms_mul_mul(tensor_list, out_list, attrs: dict = {}):
    """RMSMulMul wrapper: (input × rms) × weight

    Fused two broadcast multiplications.
    
    Supports both 3D and 4D input shapes:
    - 3D: (tile_num, m, k), rms: (tile_num, m, 1), weight: (tile_num, 1, k_w)
    - 4D: (tile_num, c, m, k), rms: (m, 1), weight: (tile_num, c, k_w)

    Args:
        tensor_list: List containing [input, rms, weight] tensors
        out_list: List containing output tensor
        attrs: Attributes dict (optional)
    """
    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)
        original_shape = tensor_list[0].shape
        ndim = len(original_shape)
        
        # 添加和 RMSNorm 相同的预处理逻辑
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            # 处理 weight：检查并裁剪最后一维
            if tensor_list[0].shape[-1] != tensor_list[2].shape[-1]:
                if nd_list[2].ndim == 2:
                    # 2D weight: reshape to 3D then slice
                    c1 = tensor_list[0].shape[1]
                    k = tensor_list[0].shape[-1]
                    nd_list[2] = nd_list[2].reshape(nd_list[2].shape[0], c1, -1)
                    nd_list[2] = nd_list[2][:, :, :k]
                else:  # ndim == 3
                    # 3D weight: (tile_num, c1, k*4) -> (tile_num, c1, k)
                    target_size = tensor_list[0].shape[-1]
                    nd_list[2] = nd_list[2][:, :, :target_size]

            if ndim == 4:
                # 4D 输入: (tile_num, c, m, k) -> (m, tile_num*c*k)
                nd_list[0] = np.transpose(nd_list[0], (2, 0, 1, 3))
                nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], np.prod(nd_list[0].shape[1:])))
                
                # Weight: reshape 成 (1, N)
                nd_list[2] = nd_list[2].reshape(1, np.prod(nd_list[2].shape))
                
            elif ndim == 3:
                # 3D 输入: (tile_num, m, k) -> (tile_num*m, k)
                nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0] * nd_list[0].shape[1], nd_list[0].shape[2]))
                
                # RMS: (tile_num, m, 1) -> (tile_num*m, 1)
                nd_list[1] = nd_list[1].reshape((nd_list[1].shape[0] * nd_list[1].shape[1], 1))
                
                # Weight: (tile_num, 1, k) -> (1, k) 
                # 因为第二维是1，所有tile共享相同的weight，取第一个tile
                nd_list[2] = nd_list[2][0, 0, :].reshape(1, -1)
        
        res = vector_core.rms_mul_mul(nd_list[0], nd_list[1], nd_list[2], out_list[0].dtype)
    else:
        # CUDA implementation (if available)
        nd_list = read_data(tensor_list, use_torch=True)
        original_shape = tensor_list[0].shape
        ndim = len(original_shape)
        
        # 添加和 RMSNorm 相同的预处理逻辑
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            # 处理 weight：检查并裁剪最后一维
            if tensor_list[0].shape[-1] != tensor_list[2].shape[-1]:
                nd_list[2] = nd_list[2][:,:,:nd_list[0].shape[-1]]
            
            if ndim == 4:
                # 4D 输入处理
                nd_list[0] = nd_list[0].permute(2, 0, 1, 3)
                new_shape_1_prod = 1
                for dim_size in nd_list[0].shape[1:]:
                    new_shape_1_prod *= dim_size
                nd_list[0] = nd_list[0].reshape(nd_list[0].shape[0], new_shape_1_prod)
                
                # Weight: reshape 成 (1, N)
                nd_list[2] = nd_list[2].reshape(1, -1)
                
            elif ndim == 3:
                # 3D 输入: (tile_num, m, k) -> (tile_num*m, k)
                nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0] * nd_list[0].shape[1], nd_list[0].shape[2]))
                
                # RMS: (tile_num, m, 1) -> (tile_num*m, 1)
                nd_list[1] = nd_list[1].reshape((nd_list[1].shape[0] * nd_list[1].shape[1], 1))
                
                # Weight: (tile_num, 1, k) -> (1, k)
                nd_list[2] = nd_list[2][0, 0, :].reshape(1, -1)
        
        res = vector_core.rms_mul_mul(nd_list[0].cpu().numpy(), nd_list[1].cpu().numpy(),
                                       nd_list[2].cpu().numpy(), out_list[0].dtype)

    # 还原输出形状到原始格式
    if 'mode' not in attrs or attrs['mode'] != 'tile_m':
        if ndim == 4:
            # 4D: (m, N) -> (tile_num, c, m, k)
            s = original_shape
            res = res.reshape((res.shape[0], s[0], s[1], s[-1]))
            res = np.transpose(res, (1, 2, 0, 3))
        elif ndim == 3:
            # 3D: (tile_num*m, k) -> (tile_num, m, k)
            s = original_shape
            res = res.reshape((s[0], s[1], s[2]))
    
    write_data_to_bin(res.copy(), out_list[0])


def dit_mod(tensor_list, out_list, attrs: dict = {}):
    """DitModKernel wrapper: (input * (scale + 1)) + shift

    Args:
        tensor_list: List containing [input, scale, shift] tensors
        out_list: List containing output tensor
        attrs: Attributes dict (optional)
    """
    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)
        res = vector_core.dit_mod(nd_list[0], nd_list[1], nd_list[2], out_list[0].dtype)
    else:
        # CUDA implementation (if available)
        nd_list = read_data(tensor_list, use_torch=True)
        res = vector_core.dit_mod(
            nd_list[0].cpu().numpy(),
            nd_list[1].cpu().numpy(),
            nd_list[2].cpu().numpy(),
            out_list[0].dtype
        )

    write_data_to_bin(res.copy(), out_list[0])


def RMSNormFusedAdd(tensor_list, out_list, attrs: dict = {}):
    """RMSNorm Fused Add wrapper: output = RMSNorm(x) + residual

    Args:
        tensor_list: [x, weight, residual]
        out_list: [output]
        attrs: attributes dict
    """
    if not torch.cuda.is_available():
        nd_list = read_data(tensor_list)
        original_shape = tensor_list[0].shape
        ndim = len(original_shape)

        # Preprocessing: transpose and reshape (same as RMSNorm)
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            # Handle weight: check and trim last dimension
            if tensor_list[0].shape[-1] != tensor_list[1].shape[-1]:
                nd_list[1] = nd_list[1][:,:,:nd_list[0].shape[-1]]

            # x: (tile, c1, m, 16) -> (m, tile*c1*16)
            nd_list[0] = np.transpose(nd_list[0], (2, 0, 1, 3))
            nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], np.prod(nd_list[0].shape[1:])))

            # weight: flatten
            nd_list[1] = nd_list[1].reshape(np.prod(nd_list[1].shape))

            # residual: same processing as x
            nd_list[2] = np.transpose(nd_list[2], (2, 0, 1, 3))
            nd_list[2] = nd_list[2].reshape((nd_list[2].shape[0], np.prod(nd_list[2].shape[1:])))

        res = vector_core.rms_norm_fused_add(nd_list[0], nd_list[1], nd_list[2], out_list[0].dtype)

    else:
        # CUDA implementation (if available)
        nd_list = read_data(tensor_list, use_torch=True)
        original_shape = tensor_list[0].shape
        ndim = len(original_shape)

        # Preprocessing: same as NumPy path
        if 'mode' not in attrs or attrs['mode'] != 'tile_m':
            # Handle weight: check and trim last dimension
            if tensor_list[0].shape[-1] != tensor_list[1].shape[-1]:
                nd_list[1] = nd_list[1][:,:,:nd_list[0].shape[-1]]

            # x and residual: permute + reshape
            nd_list[0] = nd_list[0].permute(2, 0, 1, 3)
            new_shape_0_prod = 1
            for dim_size in nd_list[0].shape[1:]:
                new_shape_0_prod *= dim_size
            nd_list[0] = nd_list[0].reshape(nd_list[0].shape[0], new_shape_0_prod)

            # weight: flatten
            nd_list[1] = nd_list[1].reshape(-1)

            # residual
            nd_list[2] = nd_list[2].permute(2, 0, 1, 3)
            new_shape_2_prod = 1
            for dim_size in nd_list[2].shape[1:]:
                new_shape_2_prod *= dim_size
            nd_list[2] = nd_list[2].reshape(nd_list[2].shape[0], new_shape_2_prod)

        res = vector_core.rms_norm_fused_add(nd_list[0].cpu().numpy(),
                                              nd_list[1].cpu().numpy(),
                                              nd_list[2].cpu().numpy(),
                                              out_list[0].dtype)

    # Postprocessing: reshape back to original shape
    if 'mode' not in attrs or attrs['mode'] != 'tile_m':
        s = original_shape
        res = res.reshape((res.shape[0], s[0], s[1], s[-1]))
        res = np.transpose(res, (1, 2, 0, 3))

    write_data_to_bin(res.copy(), out_list[0])


def RMSNormGated(tensor_list, out_list, attrs: dict = {}):
    """RMSNormGated wrapper: output = RMSNorm(x) * SiLU(gate)

    Args:
        tensor_list: [x, weight, gate, lut_table]  (lut_table ignored in engine)
        out_list: [output]
        attrs: attributes dict
    """
    nd_list = read_data(tensor_list[:3])
    original_shape = tensor_list[0].shape

    if 'mode' not in attrs or attrs['mode'] != 'tile_m':
        if tensor_list[0].shape[-1] != tensor_list[1].shape[-1]:
            nd_list[1] = nd_list[1][:, :, :nd_list[0].shape[-1]]

        # x: (tile, c1, m, 16) -> (m, tile*c1*16)
        nd_list[0] = np.transpose(nd_list[0], (2, 0, 1, 3))
        nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], np.prod(nd_list[0].shape[1:])))

        # weight: flatten
        nd_list[1] = nd_list[1].reshape(np.prod(nd_list[1].shape))

        # gate: same preprocessing as x
        nd_list[2] = np.transpose(nd_list[2], (2, 0, 1, 3))
        nd_list[2] = nd_list[2].reshape((nd_list[2].shape[0], np.prod(nd_list[2].shape[1:])))

    res = vector_core.rms_norm_gated(nd_list[0], nd_list[1], nd_list[2], out_list[0].dtype)

    if 'mode' not in attrs or attrs['mode'] != 'tile_m':
        s = original_shape
        res = res.reshape((res.shape[0], s[0], s[1], s[-1]))
        res = np.transpose(res, (1, 2, 0, 3))

    write_data_to_bin(res.copy(), out_list[0])


def top_k_sampling(tensor_list, tensor_out_list, attrs: dict = {}):
    """FlashInfer Dual Pivot Rejection Sampling Top-K采样 (CPU wrapper)。

    输入tensor（与NPU算子shape一致）:
        tensor_list[0]: probs  — (tile_num, vocab_size_, num_tokens, 16) bf16/fp32
        tensor_list[1]: k      — (tile_num, num_tokens) int32
        tensor_list[2]: uniform_samples — (tile_num, num_tokens, max_rounds) fp32

    输出tensor:
        tensor_out_list[0]: output — (tile_num, num_tokens) int32
    """
    i_list = read_data(tensor_list)
    max_rounds = attrs.get('max_rounds', 32)
    probs = i_list[0].astype(np.float32)
    k_values = i_list[1].astype(np.int32)
    uniform = i_list[2].astype(np.float32)
    res = vector_core.top_k_sampling(probs, k_values, uniform, max_rounds)
    write_data_to_bin(res.copy(), tensor_out_list[0])


def top_p_sampling(tensor_list, tensor_out_list, attrs: dict = {}):
    """FlashInfer Dual Pivot Rejection Sampling Top-P采样 (CPU wrapper)。

    输入tensor（与NPU算子shape一致）:
        tensor_list[0]: probs    — (tile_num, vocab_size_, num_tokens, 16) bf16/fp32
        tensor_list[1]: p_values — (tile_num, num_tokens) fp32
        tensor_list[2]: uniform_samples — (tile_num, num_tokens, max_rounds) fp32

    输出tensor:
        tensor_out_list[0]: output — (tile_num, num_tokens) int32
    """
    i_list = read_data(tensor_list)
    max_rounds = attrs.get('max_rounds', 32)
    probs = i_list[0].astype(np.float32)
    p_values = i_list[1].astype(np.float32)
    uniform = i_list[2].astype(np.float32)
    res = vector_core.top_p_sampling(probs, p_values, uniform, max_rounds)
    write_data_to_bin(res.copy(), tensor_out_list[0])


def L2Norm(tensor_list, out_list, attrs={}):
    """
    L2 Norm Wrapper

    tensor_list: [input]  - single input tensor
    out_list: [output]    - output tensor
    attrs: {'eps': 1e-5, 'mode': 'local'|'global'|'tile_m'}
    """
    nd_list = read_data(tensor_list)
    eps = attrs.get('eps', 1e-5)
    out_type = out_list[0].dtype

    if attrs.get('mode') == 'global':
        # Cross-tile global: (tile, c1, m, 16) -> (m, tile*c1*16)
        nd_list[0] = np.transpose(nd_list[0], (2, 0, 1, 3))
        nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], np.prod(nd_list[0].shape[1:])))

        result = vector_core.l2_norm(nd_list[0], out_type, eps)

        s = tensor_list[0].shape
        result = result.reshape((result.shape[0], s[0], s[1], s[-1]))
        result = np.transpose(result, (1, 2, 0, 3))
    elif attrs.get('mode') == 'tile_m':
        # Direct pass-through (no preprocessing)
        result = vector_core.l2_norm(nd_list[0], out_type, eps)
    else:
        # Local (default): per-tile normalization
        # (tile, c1, m, 16) -> (tile, m, c1, 16) -> (tile, m, c1*16)
        nd_list[0] = np.transpose(nd_list[0], (0, 2, 1, 3))
        nd_list[0] = nd_list[0].reshape((nd_list[0].shape[0], nd_list[0].shape[1], np.prod(nd_list[0].shape[2:])))

        result = vector_core.l2_norm(nd_list[0], out_type, eps)

        # (tile, m, c1*16) -> (tile, m, c1, 16) -> (tile, c1, m, 16)
        s = tensor_list[0].shape
        result = result.reshape((result.shape[0], result.shape[1], s[1], s[-1]))
        result = np.transpose(result, (0, 2, 1, 3))

    write_data_to_bin(result.copy(), out_list[0])
