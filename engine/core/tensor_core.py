import torch
import torch.nn.functional as F


def norm_attention(q, k, v, mask=None):
    d = q.size(-1)
    scale = 1.0 / (d**0.5)
    score = (torch.einsum('abij,abjk->abik', q, k)) * scale
    if mask != None:
        score = score + mask
    attn_weights = torch.softmax(score, dim=-1)
    attn_weights.retain_grad()
    out = (torch.einsum('abij,abjk->abik', attn_weights, v))
    return out, attn_weights


def norm_mla(q_nope, q_rope, kv_cache, pe_cache, mask=None, attrs=dict()):
    first_part_scores = (torch.einsum('thmk,xnk->thmn', q_nope, kv_cache[:, :, :attrs['kv_lora_rank']]))
    second_part_scores = torch.einsum('thmk,xnk->thmn', q_rope, pe_cache[:, :, :attrs['qk_rope_head_dim']])
    scores = (first_part_scores + second_part_scores) * attrs['softmax_scale']
    if mask != None:
        scores = scores + mask
    attn_weights = torch.softmax(scores, dim=-1)
    out = (torch.einsum('thmn,xnk->thmk', attn_weights, kv_cache))
    return out


def flash_attention(q, k, v, k_unit=256, mask=None, gpu_enable=True, train_enable=False):
    d = q.size(-1)
    m = q.shape[-2]
    scale = 1.0 / (d**0.5)
    # first block
    s_cur = (torch.einsum('abij,abjk->abik', q, k[..., 0:k_unit])) * scale
    if mask != None:
        s_cur = s_cur + mask[..., 0:k_unit]
    m_i = torch.max(s_cur, dim=-1)[0].unsqueeze(-1)
    p_cur = torch.exp(s_cur - m_i)
    l_i = torch.sum(p_cur, dim=-1).unsqueeze(-1)
    O_i = torch.zeros(q.shape[0], q.shape[1], q.shape[2], v.shape[-1])
    if gpu_enable:
        O_i = O_i.to('cuda')
    O_i_old = O_i.clone()
    l_i_old = l_i
    m_i_old = m_i
    L_i = torch.zeros(q.shape[0], q.shape[1], q.shape[2], 1)

    # deal all block
    for j in range(1, m // k_unit):
        O_i_tmp = torch.einsum('abij,abjk->abik', p_cur, v[..., (j - 1) * k_unit:j * k_unit, :])
        s_next = (torch.einsum('abij,abjk->abik', q, k[..., j * k_unit:(j + 1) * k_unit])) * scale
        if mask != None:
            s_next = s_next + mask[..., j * k_unit:(j + 1) * k_unit]
        m_i_new = torch.max(s_next, dim=-1)[0].unsqueeze(-1)
        m_i = torch.maximum(m_i_old, m_i_new)
        p_next = torch.exp(s_next - m_i)
        l_i_tmp = torch.sum(p_next, dim=-1).unsqueeze(-1)
        scale_o = torch.exp(m_i_old - m_i)
        scale_l_i = scale_o * l_i_old
        l_i = scale_l_i + l_i_tmp
        O_i = (O_i_old + O_i_tmp) * scale_o
        m_i_old = m_i
        l_i_old = l_i
        p_cur = p_next
        O_i_old = O_i

    if m % k_unit != 0:
        O_i_tmp = torch.einsum('abij,abjk->abik', p_cur, v[..., (m // k_unit - 1) * k_unit:m // k_unit * k_unit, :])
        s_next = (torch.einsum('abij,abjk->abik', q, k[..., m // k_unit * k_unit:])) * scale
        if mask != None:
            s_next = s_next + mask[..., m // k_unit * k_unit:]
        m_i_new = torch.max(s_next, dim=-1)[0].unsqueeze(-1)
        m_i = torch.maximum(m_i_old, m_i_new)
        p_next = torch.exp(s_next - m_i)
        l_i_tmp = torch.sum(p_next, dim=-1).unsqueeze(-1)
        scale_o = torch.exp(m_i_old - m_i)
        scale_l_i = scale_o * l_i_old
        l_i = scale_l_i + l_i_tmp
        O_i = (O_i_old + O_i_tmp) * scale_o
        m_i_old = m_i
        l_i_old = l_i
        p_cur = p_next
        O_i_old = O_i

        O_i_tmp = torch.einsum('abij,abjk->abik', p_cur, v[..., m // k_unit * k_unit:, :])
    else:
        O_i_tmp = torch.einsum('abij,abjk->abik', p_cur, v[..., (m // k_unit - 1) * k_unit:m // k_unit * k_unit, :])
    O_i = (O_i_old + O_i_tmp) / l_i_old
    L_i = m_i + torch.log(l_i)
    if train_enable:
        return O_i, L_i
    else:
        return O_i


def flash_mla(q_nope, q_rope, kv_cache, pe_cache, kv_unit=256, mask=None, attrs={}):
    tmp = None
    m = q_nope.shape[-2]
    if kv_unit > m:
        kv_unit = m
    # first block
    first_s_cur = (torch.einsum('thmk,xnk->thmn', q_nope, kv_cache[:, :kv_unit, :attrs['kv_lora_rank']]))
    second_s_cur = (torch.einsum('thmk,xnk->thmn', q_rope, pe_cache[:, :kv_unit, :attrs['qk_rope_head_dim']]))
    tmp = second_s_cur[:, :1, :64, :].reshape(4, 4, 4, 4, 128)[:, :, :1, :, :]
    
    s_cur = (first_s_cur + second_s_cur) * attrs['softmax_scale']
    tmp = s_cur[:, :1, :64, :].reshape(4, 4, 4, 4, 128)[:, :, :1, :, :]
    if mask != None:
        s_cur = s_cur + mask[..., 0:kv_unit]
    tmp = s_cur[:, :1, :32, :].reshape(4, 2, 4, 4, 128)[:, :, :1, :, :]
    m_i = torch.max(s_cur, dim=-1)[0].unsqueeze(-1)
    p_cur = torch.exp(s_cur - m_i)
    # tmp = p_cur[:, :1, :32, :].reshape(4, 2, 4, 4, 128)[:,:,:1,:,:]
    tmp = p_cur[:, :1, :32, :].reshape(4, 32, 8, 16).permute(0, 2, 1, 3).reshape(4, 8, 2, 4, 4, 16)[:,:, : ,:1, ...]
    l_i = torch.sum(p_cur, dim=-1).unsqueeze(-1)
    # tmp = l_i[:, :1, :64,:].reshape(4, 4, 4, 4, 1)[:, :, :1, :, :]
    O_i = torch.zeros(q_nope.shape[0], q_nope.shape[1], q_nope.shape[2], q_nope.shape[-1])
    O_i_old = O_i.clone()
    l_i_old = l_i
    m_i_old = m_i

    # deal all block
    for j in range(1, m // kv_unit):
        O_i_tmp = torch.einsum('thmn,xnk->thmk', p_cur, kv_cache[..., (j - 1) * kv_unit:j * kv_unit, :])
        if j==1:
            tmp = O_i_tmp[:,:1, :32, :].reshape(4, 2, 4, 4, 512)[:,:, :1, :, :]
        first_s_next = (torch.einsum('thmk,xnk->thmn', q_nope, kv_cache[:, j * kv_unit:(j + 1) * kv_unit, :attrs['kv_lora_rank']]))
        second_s_next = (torch.einsum('thmk,xnk->thmn', q_rope, pe_cache[:, j * kv_unit:(j + 1) * kv_unit, :attrs['qk_rope_head_dim']]))
        s_next = (first_s_next + second_s_next) * attrs['softmax_scale']
        if mask != None:
            s_next = s_next + mask[..., j * kv_unit:(j + 1) * kv_unit]
        m_i_new = torch.max(s_next, dim=-1)[0].unsqueeze(-1)
        m_i = torch.maximum(m_i_old, m_i_new)
        p_next = torch.exp(s_next - m_i)
        l_i_tmp = torch.sum(p_next, dim=-1).unsqueeze(-1)
        scale_o = torch.exp(m_i_old - m_i)
        scale_l_i = scale_o * l_i_old
        l_i = scale_l_i + l_i_tmp
        O_i = (O_i_old + O_i_tmp) * scale_o
        if j==1:
            # tmp = O_i[:,:1, :32, :].reshape(4, 2, 4, 4, 512)[:,:, :1, :, :]
            tmp = l_i[:,:1, :32, :].reshape(4, 2, 4, 4, 1)[:,:, :1, :, :]
        m_i_old = m_i
        l_i_old = l_i
        p_cur = p_next
        O_i_old = O_i

    if m % kv_unit != 0:
        O_i_tmp = torch.einsum('thmn,xnk->thmk', p_cur, kv_cache[..., (m // kv_unit - 1) * kv_unit:m // kv_unit * kv_unit, :])
        first_s_next = (torch.einsum('thmk,xnk->thmn', q_nope, kv_cache[:, m // kv_unit * kv_unit:, :attrs['kv_lora_rank']]))
        second_s_next = (torch.einsum('thmk,xnk->thmn', q_rope, pe_cache[:, m // kv_unit * kv_unit:, :attrs['qk_rope_head_dim']]))
        s_next = (first_s_next + second_s_next) * attrs['softmax_scale']
        if mask != None:
            s_next = s_next + mask[..., m // kv_unit * kv_unit:]
        m_i_new = torch.max(s_next, dim=-1)[0].unsqueeze(-1)
        m_i = torch.maximum(m_i_old, m_i_new)
        p_next = torch.exp(s_next - m_i)
        l_i_tmp = torch.sum(p_next, dim=-1).unsqueeze(-1)
        scale_o = torch.exp(m_i_old - m_i)
        scale_l_i = scale_o * l_i_old
        l_i = scale_l_i + l_i_tmp
        O_i = (O_i_old + O_i_tmp) * scale_o
        m_i_old = m_i
        l_i_old = l_i
        p_cur = p_next
        O_i_old = O_i

        O_i_tmp = torch.einsum('thmn,xnk->thmk', p_cur, kv_cache[..., m // kv_unit * kv_unit:, :])
        
    else:
        O_i_tmp = torch.einsum('thmn,xnk->thmk', p_cur, kv_cache[..., (m // kv_unit - 1) * kv_unit:m // kv_unit * kv_unit, :])
        # tmp = O_i_tmp[:,:1, :32, :].reshape(4, 2, 4, 4, 512)[:,:, :1, :, :]
    O_i = (O_i_old + O_i_tmp) / l_i_old
    # tmp = (O_i_old + O_i_tmp)[:,:1, :32, :].reshape(4, 2, 4, 4, 512)[:,:, :1, :, :]
    tmp = O_i[:,:1, :32, :512].reshape(4, 32, 32, 16).permute(0, 2, 1, 3).reshape(4, 32, 2, 4, 4, 16)[:,:, :, :1, :, :]
    # tmp = l_i_old[:,:1, :32,:].reshape(4, 2, 4, 4, 1)[:,:,:1,:, :] 
    return O_i, tmp


def flash_attention_backward(grad, q, k, v, O, L_i, k_unit=256, mask=None, gpu_enable=True):
    d = q.size(-1)
    m = q.shape[-2]
    scale = 1.0 / (d**0.5)
    D = torch.sum((grad * O), dim=-1)
    D = D.unsqueeze(dim=-1)
    dV = torch.zeros(q.shape[0], q.shape[1], m, d)
    dK = torch.zeros(q.shape[0], q.shape[1], m, d)
    dQ = torch.zeros(q.shape[0], q.shape[1], m, d)

    for j in range(m // k_unit):
        S_i_j = (q @ k[..., j * k_unit:(j + 1) * k_unit]) * scale
        if mask != None:
            S_i_j = S_i_j + mask[..., j * k_unit:(j + 1) * k_unit]
        P_i_j = torch.exp(S_i_j - L_i)
        dV[:, :, j * k_unit:(j + 1) * k_unit, :] = dV[:, :, j * k_unit:(j + 1) * k_unit, :] + (P_i_j.permute(0, 1, 3, 2)) @ grad
        dP = grad @ (v[:, :, j * k_unit:(j + 1) * k_unit, :].permute(0, 1, 3, 2))
        dS_i_j = P_i_j * (dP - D) * scale
        dQ = dQ + dS_i_j @ (k[..., j * k_unit:(j + 1) * k_unit].permute(0, 1, 3, 2))
        dK[:, :, j * k_unit:(j + 1) * k_unit, :] = dK[:, :, j * k_unit:(j + 1) * k_unit, :] + (dS_i_j.permute(0, 1, 3, 2)) @ q

    if m % k_unit != 0:
        S_i_j = (q @ k[..., m // k_unit * k_unit:]) * scale
        if mask != None:
            S_i_j = S_i_j + mask[..., m // k_unit * k_unit:]
        P_i_j = torch.exp(S_i_j - L_i)
        dV[:, :, m // k_unit * k_unit:, :] = dV[:, :, m // k_unit * k_unit:, :] + (P_i_j.permute(0, 1, 3, 2)) @ grad
        dP = grad @ (v[:, :, m // k_unit * k_unit:, :].permute(0, 1, 3, 2))
        dS_i_j = P_i_j * (dP - D) * scale
        dQ = dQ + dS_i_j @ (k[..., m // k_unit * k_unit:].permute(0, 1, 3, 2))
        dK[:, :, m // k_unit * k_unit:, :] = dK[:, :, m // k_unit * k_unit:, :] + (dS_i_j.permute(0, 1, 3, 2)) @ q

    dK = dK.permute(0, 1, 3, 2)
    return dQ, dK, dV


def test_no_remain():
    q = torch.randn(2, 32, 512, 128)
    k = torch.randn(2, 32, 128, 512)
    v = torch.randn(2, 32, 512, 128)
    _q = q.clone()
    _k = k.clone()
    _v = v.clone()
    mask = torch.randn(2, 32, 512, 512)
    _mask = mask.clone()

    q.requires_grad = True
    q.retain_grad()
    k.requires_grad = True
    k.retain_grad()
    v.requires_grad = True
    v.retain_grad()
    mask.requires_grad = True
    mask.retain_grad()

    norm_o, p = norm_attention(q, k, v, mask)
    flash_o, L_i = flash_attention(_q, _k, _v, mask=_mask, gpu_enable=False)
    norm_o.retain_grad()

    criterion = torch.nn.MSELoss()
    target = torch.rand(2, 32, 512, 128)

    mse = criterion(norm_o, target)
    mse.backward()
    grad = norm_o.grad
    dQ, dK, dV = flash_attention_backward(grad, _q, _k, _v, flash_o, L_i, mask=_mask)
    v_grad_cos_sim = F.cosine_similarity(dV.flatten(), v.grad.flatten(), dim=0)
    v_grad_mse = F.mse_loss(dV.flatten(), v.grad.flatten())

    q_grad_cos_sim = F.cosine_similarity(dQ.flatten(), q.grad.flatten(), dim=0)
    q_grad_mse = F.mse_loss(dQ.flatten(), q.grad.flatten())

    k_grad_cos_sim = F.cosine_similarity(dK.flatten(), k.grad.flatten(), dim=0)
    k_grad_mse = F.mse_loss(dK.flatten(), k.grad.flatten())


def test_mask_remain():
    q = torch.randn(2, 4, 522, 128)
    k = torch.randn(2, 4, 128, 522)
    v = torch.randn(2, 4, 522, 128)
    _q = q.clone()
    _k = k.clone()
    _v = v.clone()
    mask = torch.randn(2, 4, 522, 522)
    _mask = mask.clone()

    q.requires_grad = True
    q.retain_grad()
    k.requires_grad = True
    k.retain_grad()
    v.requires_grad = True
    v.retain_grad()
    mask.requires_grad = True
    mask.retain_grad()

    norm_o, p = norm_attention(q, k, v, mask)
    flash_o, L_i = flash_attention(_q, _k, _v, mask=_mask, gpu_enable=False)
    norm_o.retain_grad()

    criterion = torch.nn.MSELoss()
    target = torch.rand(2, 4, 522, 128)

    mse = criterion(norm_o, target)
    mse.backward()
    grad = norm_o.grad
    dQ, dK, dV = flash_attention_backward(grad, _q, _k, _v, flash_o, L_i, mask=_mask)
    v_grad_cos_sim = F.cosine_similarity(dV.flatten(), v.grad.flatten(), dim=0)
    v_grad_mse = F.mse_loss(dV.flatten(), v.grad.flatten())

    q_grad_cos_sim = F.cosine_similarity(dQ.flatten(), q.grad.flatten(), dim=0)
    q_grad_mse = F.mse_loss(dQ.flatten(), q.grad.flatten())

    k_grad_cos_sim = F.cosine_similarity(dK.flatten(), k.grad.flatten(), dim=0)
    k_grad_mse = F.mse_loss(dK.flatten(), k.grad.flatten())


def test_concate_attn():
    batch = 1
    head = 24
    seq = 442
    context_length = 28
    head_dim = 32
    ori_q = torch.randn(batch, head, seq, head_dim)
    ori_k = torch.randn(batch, head, head_dim, seq)
    ori_v = torch.randn(batch, head, seq, head_dim)
    ori_q.requires_grad = True
    ori_k.requires_grad = True
    ori_v.requires_grad = True
    ori_q.retain_grad()
    ori_k.retain_grad()
    ori_v.retain_grad()
    context_q = torch.randn(batch, head, context_length, head_dim)
    context_k = torch.randn(batch, head, head_dim, context_length)
    context_v = torch.randn(batch, head, context_length, head_dim)
    context_q.requires_grad = True
    context_q.retain_grad()
    context_k.requires_grad = True
    context_k.retain_grad()
    context_v.requires_grad = True
    context_v.retain_grad()
    new_q = torch.cat([ori_q, context_q], dim=2)
    new_k = torch.cat([ori_k, context_k], dim=3)
    new_v = torch.cat([ori_v, context_v], dim=2)
    new_q.retain_grad()
    new_k.retain_grad()
    new_v.retain_grad()

    norm_o, p = norm_attention(new_q, new_k, new_v)
    norm_o.retain_grad()

    final_o = norm_o[:, :, :seq, :]

    gradient_out = torch.rand(batch, head, seq, head_dim)
    final_o.backward(gradient=gradient_out)
    grad = norm_o.grad

    manaul_ori_v_grad = (p[:, :, :seq, :seq].permute(0, 1, 3, 2) @ grad[:, :, 0:seq, :] +
                         p[:, :, seq:, :seq].permute(0, 1, 3, 2) @ grad[:, :, seq:, :])
    cos_sim = F.cosine_similarity(manaul_ori_v_grad.flatten(), ori_v.grad.flatten(), dim=0)
    mse = F.mse_loss(manaul_ori_v_grad.flatten(), ori_v.grad.flatten())


if __name__ == '__main__':
    # test_mask_no_remain()
    test_concate_attn()
