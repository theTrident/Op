class FlashInferSampling:
    """FlashInfer 采样算法 RISC-V C代码生成器。
    Args:
        abs_base: L2绝对基地址 (int 或表达式)
        offsets: dict，包含所有L2偏移量:
            - partial_sum, count1, count2, prefix_sum
            - sampled_id, sampled_prob
            - global_sum, global_count1, global_count2
            - low, high, pivot1, pivot2
            - s_total, accepted, k_val, u_rounds, output
        vocab_total: 每tile词汇量 (vocab_size_ * 16)
        probs_addr: L2中概率数据的绝对地址
    """

    def __init__(self, abs_base, offsets, vocab_total, probs_addr):
        self.abs_base = abs_base
        self.o = offsets
        self.vocab_total = vocab_total
        self.probs_addr = probs_addr

    # =================================================================
    # 软件浮点辅助函数（GCC嵌套函数，放在生成函数体开头）
    # =================================================================

    @staticmethod
    def software_float_helpers():
        """
        DB500 的 cv32e40p RISC-V核心不支持硬件浮点指令，
        所有float运算必须通过 uint32_t IEEE754 位操作实现。
        采用 GCC 嵌套函数扩展（与框架中 enable_float() 模式一致）。
        生成的函数:
          - sf_mul(a, b): 正数fp32乘法
          - sf_add(a, b): 正数fp32加法
          - sf_div2(a):   fp32除以2（指数减1）
        """
        code = ""

        # --- sf_mul: IEEE754 正数浮点乘法 ---
        code += "// 软件浮点乘法: 正数 IEEE754 fp32\n"
        code += "uint32_t sf_mul(uint32_t a, uint32_t b) {\n"
        code += "    if(a == 0 || b == 0) return 0;\n"
        code += "    uint32_t ea=(a>>23)&0xFF, eb=(b>>23)&0xFF;\n"
        code += "    uint32_t ma=(a&0x7FFFFF)|0x800000, mb=(b&0x7FFFFF)|0x800000;\n"
        code += "    uint64_t prod=(uint64_t)ma*mb;\n"
        code += "    uint32_t exp=ea+eb-127;\n"
        code += "    if(prod&((uint64_t)1<<47)){prod>>=24;exp++;} else{prod>>=23;}\n"
        code += "    return (exp<<23)|((uint32_t)prod&0x7FFFFF);\n"
        code += "}\n"

        # --- sf_add: IEEE754 正数浮点加法 ---
        code += "// 软件浮点加法: 正数 IEEE754 fp32\n"
        code += "uint32_t sf_add(uint32_t a, uint32_t b) {\n"
        code += "    if(a == 0) return b;\n"
        code += "    if(b == 0) return a;\n"
        code += "    uint32_t ea=(a>>23)&0xFF, eb=(b>>23)&0xFF;\n"
        code += "    uint32_t ma=(a&0x7FFFFF)|0x800000, mb=(b&0x7FFFFF)|0x800000;\n"
        code += "    if(ea < eb) { uint32_t t=ea;ea=eb;eb=t; t=ma;ma=mb;mb=t; }\n"
        code += "    uint32_t shift=ea-eb;\n"
        code += "    if(shift < 24) { mb >>= shift; } else { mb = 0; }\n"
        code += "    uint32_t m=ma+mb;\n"
        code += "    if(m&0x1000000){m>>=1;ea++;}\n"
        code += "    return (ea<<23)|(m&0x7FFFFF);\n"
        code += "}\n"

        # --- sf_div2: IEEE754 除以2（指数减1）---
        code += "// 软件浮点除以2: 指数减1\n"
        code += "uint32_t sf_div2(uint32_t a) {\n"
        code += "    if(a == 0) return 0;\n"
        code += "    uint32_t e = (a >> 23) & 0xFF;\n"
        code += "    return (e > 1) ? ((a & 0x807FFFFF) | ((e - 1) << 23)) : 0;\n"
        code += "}\n"

        return code

    # =================================================================
    # bf16 K16布局读取宏（所有扫描L2的方法共用）
    # =================================================================

    @staticmethod
    def _bf16_read_expr(probs_addr, vi_var="_vi"):
        """生成从K16布局L2读取单个bf16值的C代码片段。

        K16布局: 每16个元素占32字节(16*2B), 按32字节对齐。
        元素 _vi 的字节偏移: (_vi >> 4) * 32 + (_vi & 15) * 2
        每次读4字节(uint32_t), 根据奇偶位取高16位或低16位。

        Args:
            probs_addr: L2概率数据基地址
            vi_var: 循环变量名

        Returns:
            (声明代码, 值变量名) 的元组
        """
        decl = f"    uint32_t _boff = ({vi_var} >> 4) * 32 + ({vi_var} & 15) * 2;\n"
        decl += f"    uint32_t _w = reg32({probs_addr} + (_boff & ~3u));\n"
        decl += f"    uint32_t _bfv = ({vi_var} & 1) ? ((_w >> 16) & 0xFFFF) : (_w & 0xFFFF);\n"
        return decl

    # =================================================================
    # Step 3: 逆变换采样扫描
    # =================================================================

    def _its_scan_body(self, threshold_src, round_idx):
        """生成ITS扫描的核心循环代码

        扫描bf16概率数据，累加 p_i > low 的元素直到超过阈值。

        Args:
            threshold_src: 阈值来源 ('prefix_sum' 或 's_total')
            round_idx: 当前轮次变量

        Returns:
            C代码字符串（不含外层花括号）
        """
        B = self.abs_base
        o = self.o
        code = ""

        # 读取分布总和和随机数u，计算阈值
        code += f"uint32_t _dist_total = reg32({B + o[threshold_src]});\n"
        code += f"uint32_t u = reg32({B + o['u_rounds']} + {round_idx}*4);\n"
        code += "uint32_t threshold = sf_mul(u, _dist_total);\n"

        # 扫描bf16概率，累加filtered元素
        code += "int32_t local_id = -1;\n"
        code += "uint32_t sampled_p = 0;\n"
        code += "uint32_t cum = 0;\n"
        code += f"uint32_t _low_bf16 = (reg32({B + o['low']}) >> 16) & 0xFFFF;\n"
        code += f"for(int32_t _vi = 0; _vi < {self.vocab_total}; _vi++) {{\n"
        code += self._bf16_read_expr(self.probs_addr)
        code += "    if(_bfv > _low_bf16) {\n"
        code += "        uint32_t fp32_val = _bfv << 16;\n"
        code += "        cum = sf_add(cum, fp32_val);\n"
        code += "        if(cum > threshold) {\n"
        code += "            local_id = _vi;\n"
        code += "            sampled_p = fp32_val;\n"
        code += "            break;\n"
        code += "        }\n"
        code += "    }\n"
        code += "}\n"

        # 回退：若没有元素超过阈值，取最后一个满足条件的元素
        code += "if(local_id < 0) {\n"
        code += f"    for(int32_t _vi = {self.vocab_total} - 1; _vi >= 0; _vi--) {{\n"
        code += "    " + self._bf16_read_expr(self.probs_addr)
        code += "        if(_bfv > _low_bf16) {\n"
        code += "            local_id = _vi;\n"
        code += "            sampled_p = _bfv << 16;\n"
        code += "            break;\n"
        code += "        }\n"
        code += "    }\n"
        code += "}\n"

        return code

    def riscv_its_local_scan(self, round_idx):
        """生成多tile逆变换采样扫描代码。

        在本地tile的概率数据上执行ITS:
        1. 计算阈值 threshold = u * prefix_sum（VE输出的本tile条件求和）
        2. 扫描 bf16 概率，累加 p_i > low 的元素
        3. 当累加和 > threshold 时，记录采样元素
        4. 写出 sampled_id, sampled_prob(prefix_sum + sampled_p) 供tile0汇聚

        Args:
            round_idx: 当前轮次变量（Var表达式或字符串）

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += self._its_scan_body('prefix_sum', round_idx)

        # 写出结果: sampled_id, sampled_prob=[prefix_sum, sampled_p]
        code += f"reg32({B + o['sampled_id']}) = (uint32_t)local_id;\n"
        code += f"reg32({B + o['sampled_prob']}) = _dist_total;\n"
        code += f"reg32({B + o['sampled_prob']} + 4) = sampled_p;\n"
        code += "}\n"
        return code

    def riscv_its_single_tile(self, round_idx):
        """生成单tile ITS代码（包含阈值计算+扫描+写pivot1）。

        与多tile版本的区别：
          - 阈值使用 u * s_total（而非 u * prefix_sum）
          - 直接写 pivot1（无需跨tile全局解析）
          - 无需写 sampled_prob 的 prefix_sum 字段

        Args:
            round_idx: 当前轮次变量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += self._its_scan_body('s_total', round_idx)

        # 写出结果（单tile直接写pivot1，无需全局解析）
        code += f"reg32({B + o['sampled_id']}) = (uint32_t)local_id;\n"
        code += f"reg32({B + o['pivot1']}) = sampled_p;\n"
        code += "}\n"
        return code

    def riscv_its_global_resolve(self, round_idx, tile_num):
        """生成多tile全局ITS解析代码（仅tile 0执行）。

        在tile 0上累加各tile的prefix_sum，通过跨tile CDF
        定位采样元素所在的tile，计算全局token ID。

        Args:
            round_idx: 当前轮次变量
            tile_num: tile数量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"

        # 计算全局阈值 = u * s_total
        code += f"uint32_t s_total = reg32({B + o['s_total']});\n"
        code += f"uint32_t u = reg32({B + o['u_rounds']} + {round_idx}*4);\n"
        code += "uint32_t threshold = sf_mul(u, s_total);\n"

        # 累加各tile的prefix_sum，找到超过阈值的tile
        code += "int32_t global_id = -1;\n"
        code += "uint32_t pivot_1 = 0;\n"
        code += "uint32_t cum = 0;\n"
        code += "uint32_t t;\n"
        code += f"for(t=0; t<{tile_num}; t++) {{\n"
        code += f"    uint32_t ps = reg32({B + o['sampled_prob']} + t*128);\n"
        code += "    cum = sf_add(cum, ps);\n"
        code += "    if(cum > threshold) {\n"
        code += f"        int32_t _lid = (int32_t)reg32({B + o['sampled_id']} + t*128);\n"
        code += "        if(_lid >= 0) {\n"
        code += f"            global_id = (int32_t)(t * {self.vocab_total}) + _lid;\n"
        code += f"            pivot_1 = reg32({B + o['sampled_prob']} + t*128 + 4);\n"
        code += "            break;\n"
        code += "        }\n"
        code += "    }\n"
        code += "}\n"

        # 回退：若没有tile超过阈值，取第一个有效采样的tile
        code += "if(global_id < 0) {\n"
        code += f"    for(t=0; t<{tile_num}; t++) {{\n"
        code += f"        int32_t _lid = (int32_t)reg32({B + o['sampled_id']} + t*128);\n"
        code += "        if(_lid >= 0) {\n"
        code += f"            global_id = (int32_t)(t * {self.vocab_total}) + _lid;\n"
        code += f"            pivot_1 = reg32({B + o['sampled_prob']} + t*128 + 4);\n"
        code += "            break;\n"
        code += "        }\n"
        code += "    }\n"
        code += "}\n"

        # 写出结果
        code += f"reg32({B + o['sampled_id']}) = (uint32_t)global_id;\n"
        code += f"reg32({B + o['pivot1']}) = pivot_1;\n"
        code += f"reg32({B + o['sampled_prob']}) = pivot_1;\n"
        code += "}\n"
        return code

    # =================================================================
    # Step 5: pivot_2 计算
    # =================================================================

    def riscv_compute_pivot2(self):
        """生成 pivot_2 = (pivot_1 + high) / 2 的代码。

        使用软件浮点加法和除2运算。

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"uint32_t _p1 = reg32({B + o['pivot1']});\n"
        code += f"uint32_t _h = reg32({B + o['high']});\n"
        code += f"reg32({B + o['pivot2']}) = sf_div2(sf_add(_p1, _h));\n"
        code += "}\n"
        return code

    # =================================================================
    # Step 6: bf16元素计数
    # =================================================================

    def riscv_filtered_count(self):
        """生成软件计数代码：count(p > pivot1) 和 count(p > pivot2)。

        VE的condition模块无法输出常数1.0（真值分支始终输出op0即概率值），
        因此计数操作只能在RISC-V上通过逐元素扫描L2中的bf16数据来完成。

        这是当前RISC-V最耗时的操作之一，遍历整个vocab。
        未来若VE支持常数输出，可迁移到VE以大幅加速。

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"uint32_t _pivot1_bf16 = (reg32({B + o['pivot1']}) >> 16) & 0xFFFF;\n"
        code += f"uint32_t _pivot2_bf16 = (reg32({B + o['pivot2']}) >> 16) & 0xFFFF;\n"
        code += "int32_t _cnt1 = 0, _cnt2 = 0;\n"
        code += f"for(int32_t _vi = 0; _vi < {self.vocab_total}; _vi++) {{\n"
        code += self._bf16_read_expr(self.probs_addr)
        code += "    if(_bfv > _pivot1_bf16) _cnt1++;\n"
        code += "    if(_bfv > _pivot2_bf16) _cnt2++;\n"
        code += "}\n"
        code += f"reg32({B + o['count1']}) = (uint32_t)_cnt1;\n"
        code += f"reg32({B + o['count2']}) = (uint32_t)_cnt2;\n"
        code += "}\n"
        return code

    def riscv_filtered_sum(self):
        """生成软件浮点求和代码：sum(p > pivot1) 和 sum(p > pivot2)。

        Top-P 场景使用：判定函数 f(pivot) = 1 iff sum(p_i > pivot) <= P。
        遍历bf16概率，对大于pivot的元素做软件浮点累加。
        输出fp32位模式(uint32_t)到count1/count2 offset（复用相同L2位置）。

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"uint32_t _pivot1_bf16 = (reg32({B + o['pivot1']}) >> 16) & 0xFFFF;\n"
        code += f"uint32_t _pivot2_bf16 = (reg32({B + o['pivot2']}) >> 16) & 0xFFFF;\n"
        code += "uint32_t _sum1 = 0, _sum2 = 0;\n"
        code += f"for(int32_t _vi = 0; _vi < {self.vocab_total}; _vi++) {{\n"
        code += self._bf16_read_expr(self.probs_addr)
        code += "    uint32_t fp32_val = _bfv << 16;\n"
        code += "    if(_bfv > _pivot1_bf16) _sum1 = sf_add(_sum1, fp32_val);\n"
        code += "    if(_bfv > _pivot2_bf16) _sum2 = sf_add(_sum2, fp32_val);\n"
        code += "}\n"
        code += f"reg32({B + o['count1']}) = _sum1;\n"
        code += f"reg32({B + o['count2']}) = _sum2;\n"
        code += "}\n"
        return code

    def riscv_filtered_count_and_sum(self):
        """生成联合计数+求和代码（Top-K+Top-P）。

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"uint32_t _pivot1_bf16 = (reg32({B + o['pivot1']}) >> 16) & 0xFFFF;\n"
        code += f"uint32_t _pivot2_bf16 = (reg32({B + o['pivot2']}) >> 16) & 0xFFFF;\n"
        code += "int32_t _cnt1 = 0, _cnt2 = 0;\n"
        code += "uint32_t _sum1 = 0, _sum2 = 0;\n"
        code += f"for(int32_t _vi = 0; _vi < {self.vocab_total}; _vi++) {{\n"
        code += self._bf16_read_expr(self.probs_addr)
        code += "    if(_bfv > _pivot1_bf16) {\n"
        code += "        _cnt1++;\n"
        code += "        _sum1 = sf_add(_sum1, _bfv << 16);\n"
        code += "    }\n"
        code += "    if(_bfv > _pivot2_bf16) {\n"
        code += "        _cnt2++;\n"
        code += "        _sum2 = sf_add(_sum2, _bfv << 16);\n"
        code += "    }\n"
        code += "}\n"
        code += f"reg32({B + o['count1']}) = (uint32_t)_cnt1;\n"
        code += f"reg32({B + o['count1']} + 4) = _sum1;\n"
        code += f"reg32({B + o['count2']}) = (uint32_t)_cnt2;\n"
        code += f"reg32({B + o['count2']} + 4) = _sum2;\n"
        code += "}\n"
        return code

    # =================================================================
    # Step 2/7: 跨tile归约
    # =================================================================

    def riscv_reduce_float_sum(self, src_offset, dst_offset, tile_num):
        """生成跨tile软件浮点求和归约代码。

        遍历gather buffer中各tile的fp32值，使用sf_add累加。

        Args:
            src_offset: gather buffer起始偏移
            dst_offset: 结果写入偏移
            tile_num: tile数量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        code = "{\n"
        code += "uint32_t s_total = 0;\n"
        code += f"for(uint32_t t=0; t<{tile_num}; t++) {{\n"
        code += f"    s_total = sf_add(s_total, reg32({B + src_offset} + t*128));\n"
        code += "}\n"
        code += f"reg32({B + dst_offset}) = s_total;\n"
        code += "}\n"
        return code

    def riscv_reduce_int_sum(self, src1_offset, src2_offset,
                           dst1_offset, dst2_offset, tile_num):
        """生成跨tile整数求和归约代码（用于count归约）。

        Args:
            src1_offset, src2_offset: 两个count的gather buffer偏移
            dst1_offset, dst2_offset: 结果写入偏移
            tile_num: tile数量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        code = "{\n"
        code += "int32_t gc1 = 0, gc2 = 0;\n"
        code += f"for(uint32_t t=0; t<{tile_num}; t++) {{\n"
        code += f"    gc1 += (int32_t)reg32({B + src1_offset} + t*128);\n"
        code += f"    gc2 += (int32_t)reg32({B + src2_offset} + t*128);\n"
        code += "}\n"
        code += f"reg32({B + dst1_offset}) = (uint32_t)gc1;\n"
        code += f"reg32({B + dst2_offset}) = (uint32_t)gc2;\n"
        code += "}\n"
        return code

    def riscv_reduce_float_sum_two(self, src1_offset, src2_offset,
                                   dst1_offset, dst2_offset, tile_num):
        """生成跨tile浮点双通道求和归约代码（Top-P Step 7）。

        对两组gather buffer分别做sf_add浮点累加（替代整数求和）。

        Args:
            src1_offset, src2_offset: 两个sum的gather buffer偏移
            dst1_offset, dst2_offset: 结果写入偏移
            tile_num: tile数量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        code = "{\n"
        code += "uint32_t gs1 = 0, gs2 = 0;\n"
        code += f"for(uint32_t t=0; t<{tile_num}; t++) {{\n"
        code += f"    gs1 = sf_add(gs1, reg32({B + src1_offset} + t*128));\n"
        code += f"    gs2 = sf_add(gs2, reg32({B + src2_offset} + t*128));\n"
        code += "}\n"
        code += f"reg32({B + dst1_offset}) = gs1;\n"
        code += f"reg32({B + dst2_offset}) = gs2;\n"
        code += "}\n"
        return code

    def riscv_reduce_int_and_float(self, src1_offset, src2_offset,
                                    dst1_offset, dst2_offset, tile_num):
        """生成跨tile联合整数+浮点归约代码（Top-K+Top-P）。

        对count做整数求和，对sum做sf_add浮点累加，结果写入dst。

        Returns:
            C代码字符串
        """
        B = self.abs_base
        code = "{\n"
        code += "int32_t gc1 = 0, gc2 = 0;\n"
        code += "uint32_t gs1 = 0, gs2 = 0;\n"
        code += f"for(uint32_t t=0; t<{tile_num}; t++) {{\n"
        code += f"    gc1 += (int32_t)reg32({B + src1_offset} + t*128);\n"
        code += f"    gs1 = sf_add(gs1, reg32({B + src1_offset} + t*128 + 4));\n"
        code += f"    gc2 += (int32_t)reg32({B + src2_offset} + t*128);\n"
        code += f"    gs2 = sf_add(gs2, reg32({B + src2_offset} + t*128 + 4));\n"
        code += "}\n"
        code += f"reg32({B + dst1_offset}) = (uint32_t)gc1;\n"
        code += f"reg32({B + dst1_offset} + 4) = gs1;\n"
        code += f"reg32({B + dst2_offset}) = (uint32_t)gc2;\n"
        code += f"reg32({B + dst2_offset} + 4) = gs2;\n"
        code += "}\n"
        return code

    def riscv_reduce_max(self, src_offset, dst_offset, tile_num):
        """生成跨tile最大值归约代码。

        利用正数IEEE754的uint32_t比较等价性，直接做整数比较。

        Args:
            src_offset: gather buffer起始偏移
            dst_offset: 结果写入偏移
            tile_num: tile数量

        Returns:
            C代码字符串
        """
        B = self.abs_base
        code = "{\n"
        code += "uint32_t _max = 0;\n"
        code += f"for(uint32_t t=0; t<{tile_num}; t++) {{\n"
        code += f"    uint32_t _v = reg32({B + src_offset} + t*128);\n"
        code += "    if(_v > _max) _max = _v;\n"
        code += "}\n"
        code += f"reg32({B + dst_offset}) = _max;\n"
        code += "}\n"
        return code

    # =================================================================
    # Step 8: DualPivotUpdate（参数化采样模式）
    # =================================================================

    def dual_pivot_update(self, token_idx, mode='top_k', output_token_idx=None):
        """生成双枢轴更新代码，支持不同采样模式。

        算法核心：根据判定函数 f(pivot) 决定接受或收窄区间。
          - f(pivot_1) = 1 → 接受，返回采样结果
          - f(pivot_1) = 0, f(pivot_2) = 1 → low←pivot_1, high←pivot_2
          - f(pivot_1) = 0, f(pivot_2) = 0 → low←pivot_2

        各采样模式的判定函数 f(pivot):
          - top_k:       count(p > pivot) < K
          - top_p:       sum(p > pivot) ≤ P
          - top_k_top_p: count < K 且 sum ≤ P
          - min_p:       无需迭代（单次采样）

        单调守卫：low只增不减，high只减不增，防止bf16精度导致的区间振荡。

        Args:
            token_idx: 当前token索引变量（用于k_val索引）
            mode: 采样模式 ('top_k', 'top_p', 'top_k_top_p')
            output_token_idx: 输出区偏移索引（默认None=使用token_idx）
                用于chunk模式下，输出写入L2 Group 7的相对偏移。

        Returns:
            C代码字符串
        """
        if output_token_idx is None:
            output_token_idx = token_idx
        B = self.abs_base
        o = self.o

        code = "{\n"
        code += f"int32_t gc1_i = (int32_t)reg32({B + o['global_count1']});\n"
        code += f"int32_t gc2_i = (int32_t)reg32({B + o['global_count2']});\n"
        code += f"int32_t k_val = (int32_t)reg32({B + o['k_val']} + ({token_idx} & 31)*4);\n"
        if mode == 'top_k_top_p':
            # 读取打包的sum值(offset+4)和独立的p_val
            code += f"uint32_t gs1 = reg32({B + o['global_count1']} + 4);\n"
            code += f"uint32_t gs2 = reg32({B + o['global_count2']} + 4);\n"
            code += f"uint32_t p_val = reg32({B + o['p_val']} + ({token_idx} & 31)*4);\n"
        code += f"uint32_t pivot_1 = reg32({B + o['pivot1']});\n"
        code += f"uint32_t pivot_2 = reg32({B + o['pivot2']});\n"
        code += f"int32_t sampled_gid = (int32_t)reg32({B + o['sampled_id']});\n"
        code += f"uint32_t cur_low = reg32({B + o['low']});\n"
        code += f"uint32_t cur_high = reg32({B + o['high']});\n"

        # 根据采样模式生成不同的接受条件
        if mode == 'top_k':
            # Top-K: f(pivot) = 1 iff count(p > pivot) < K
            accept_cond1 = "gc1_i < k_val"
            narrow_cond2 = "gc2_i <= k_val"
        elif mode == 'top_p':
            # Top-P: f(pivot) = 1 iff sum(p > pivot) <= P
            # gc1_i/gc2_i 存储 filtered_sum (fp32位模式)
            # k_val 存储 p_val (fp32位模式)
            # IEEE754 正数: uint32_t 比较等价于 float 比较
            accept_cond1 = "(uint32_t)gc1_i <= (uint32_t)k_val"
            narrow_cond2 = "(uint32_t)gc2_i <= (uint32_t)k_val"
        elif mode == 'top_k_top_p':
            # Top-K + Top-P: 联合判定
            # count和sum打包在同一L2位置: offset+0=count(int32), offset+4=sum(fp32)
            # p_val存储在p_val_offset（由调用者通过offsets['p_val']传入）
            # f(pivot) = 1 iff count(p > pivot) < K AND sum(p > pivot) <= P
            accept_cond1 = "(gc1_i < k_val) && (gs1 <= p_val)"
            narrow_cond2 = "(gc2_i <= k_val) && (gs2 <= p_val)"
        else:
            accept_cond1 = "gc1_i < k_val"
            narrow_cond2 = "gc2_i <= k_val"

        # 接受分支
        code += f"if({accept_cond1}) {{\n"
        code += f"    reg32({B + o['accepted']}) = 1;\n"
        code += f"    reg32({B + o['output']} + {output_token_idx}*4) = (uint32_t)sampled_gid;\n"

        # 收窄分支（单调守卫）
        code += f"}} else if({narrow_cond2}) {{\n"
        code += f"    if(pivot_1 > cur_low) reg32({B + o['low']}) = pivot_1;\n"
        code += f"    if(pivot_2 < cur_high) reg32({B + o['high']}) = pivot_2;\n"

        # 进一步收窄
        code += "} else {\n"
        code += f"    if(pivot_2 > cur_low) reg32({B + o['low']}) = pivot_2;\n"
        code += "}\n"
        code += "}\n"
        return code

    # =================================================================
    # Min-P 专用: 计算阈值并设置 low
    # =================================================================

    def riscv_compute_min_p_threshold(self, token_idx):
        """生成 Min-P 阈值计算代码: low = bf16_trunc(p_base × p_max)。

        Args:
            token_idx: 当前 token 索引变量（用于 k_val 块内偏移）

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"uint32_t _p_base = reg32({B + o['k_val']} + ({token_idx} & 31)*4);\n"
        code += f"uint32_t _p_max = reg32({B + o['high']});\n"
        code += "uint32_t _threshold = sf_mul(_p_base, _p_max);\n"
        code += "_threshold = _threshold & 0xFFFF0000u;\n"
        code += f"reg32({B + o['low']}) = _threshold;\n"
        code += "}\n"
        return code

    def riscv_write_output(self, token_idx, output_token_idx=None):
        """生成 Min-P 采样结果写出代码 直接将 sampled_id 写入输出区。

        Args:
            token_idx: 当前 token 索引变量
            output_token_idx: 输出区偏移索引（默认 None=使用 token_idx）

        Returns:
            C代码字符串
        """
        if output_token_idx is None:
            output_token_idx = token_idx
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"int32_t sampled_gid = (int32_t)reg32({B + o['sampled_id']});\n"
        code += f"reg32({B + o['output']} + {output_token_idx}*4) = (uint32_t)sampled_gid;\n"
        code += "}\n"
        return code

    # =================================================================
    # Fallback: argmax 回退（round 循环结束后未接受时调用）
    # =================================================================

    def riscv_fallback_argmax(self, output_token_idx=None):
        """生成未接受时的argmax回退代码

        Args:
            output_token_idx: 输出区偏移索引（默认None=不写输出，由调用者处理）

        Returns:
            C代码字符串
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"int32_t accepted = (int32_t)reg32({B + o['accepted']});\n"
        code += "if(!accepted) {\n"
        # VE已计算max(probs)→high_offset(fp32)，提取高16位得到bf16表示
        code += f"    uint32_t _max_fp32 = reg32({B + o['high']});\n"
        code += "    uint32_t _max_bf16 = _max_fp32 >> 16;\n"
        code += "    int32_t _max_idx = 0;\n"
        # 扫描vocab找第一个bf16值等于max的元素（纯uint16比较，无浮点运算）
        code += f"    for(int32_t _vi = 0; _vi < {self.vocab_total}; _vi++) {{\n"
        code += "    " + self._bf16_read_expr(self.probs_addr)
        code += "        if(_bfv == _max_bf16) {\n"
        code += "            _max_idx = _vi;\n"
        code += "            break;\n"
        code += "        }\n"
        code += "    }\n"
        if output_token_idx is not None:
            code += f"    reg32({B + o['output']} + {output_token_idx}*4) = (uint32_t)_max_idx;\n"
        code += f"    reg32({B + o['sampled_id']}) = (uint32_t)_max_idx;\n"
        code += "}\n"
        code += "}\n"
        return code

    def riscv_check_fallback_needed(self):
        """生成accepted检查：已接受则跳过后续整个fallback代码块（含VE kernel）。

        配合 riscv_fallback_label() 使用，类似 check_accepted() 的 goto 模式。
        """
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"int32_t _acc = (int32_t)reg32({B + o['accepted']});\n"
        code += "if(_acc) { goto _skip_fallback; }\n"
        code += "}\n"
        return code

    def riscv_get_accepted_flag(self, flag):
        return f"{flag} = (int32_t)reg32({self.abs_base + self.o['accepted']});\n"

    # =================================================================
    # 辅助方法
    # =================================================================

    def init_token_state(self):
        """生成per-token状态初始化代码（low=0, accepted=0）。"""
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"reg32({B + o['low']}) = 0;\n"
        code += f"reg32({B + o['accepted']}) = 0;\n"
        code += "}\n"
        return code

    def check_accepted(self):
        """生成已接受检查代码（在round循环开头，已接受则continue）。"""
        B = self.abs_base
        o = self.o
        code = "{\n"
        code += f"int32_t accepted = (int32_t)reg32({B + o['accepted']});\n"
        code += "if(accepted) continue;\n"
        code += "}\n"
        return code

    def copy_reg(self, src_offset, dst_offset):
        """生成简单的L2寄存器拷贝代码。"""
        B = self.abs_base
        code = "{\n"
        code += f"reg32({B + dst_offset}) = reg32({B + src_offset});\n"
        code += "}\n"
        return code

    def copy_two_regs(self, src1, dst1, src2, dst2):
        """生成两对L2寄存器拷贝代码。"""
        B = self.abs_base
        code = "{\n"
        code += f"reg32({B + dst1}) = reg32({B + src1});\n"
        code += f"reg32({B + dst2}) = reg32({B + src2});\n"
        code += "}\n"
        return code

    def copy_two_regs_packed(self, src1, dst1, src2, dst2):
        """生成两对L2寄存器拷贝代码（打包模式：每对拷贝offset+0和offset+4）。

        用于Top-K+Top-P Step 7: count和sum打包在同一L2位置，
        需要同时拷贝offset+0(count)和offset+4(sum)。
        """
        B = self.abs_base
        code = "{\n"
        code += f"reg32({B + dst1}) = reg32({B + src1});\n"
        code += f"reg32({B + dst1} + 4) = reg32({B + src1} + 4);\n"
        code += f"reg32({B + dst2}) = reg32({B + src2});\n"
        code += f"reg32({B + dst2} + 4) = reg32({B + src2} + 4);\n"
        code += "}\n"
        return code
