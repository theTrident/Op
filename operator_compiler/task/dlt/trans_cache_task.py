from typing import Union
from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, L2, NodeType, SHType, Var, SHTensor, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, KlDLT, KlWDMA


class TransCacheTask(DLTTask):
    """ Trans and Cache (Transpose and Cache)

    Support:
        trans  : (tile_num, K', M, K16)  → (tile_num, M', K', M16, K16)
        cache  : (tile_num, M', K', M16, K16)  → (tile_num, M', K', M16, K16)
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)


    def lower(self):
        tile_num, k_, m, k16 = self.tensor_in_list[0].shape
        _, block_num, block_size_, _, b16, _ = self.tensor_out_list[0].shape

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.scalar_set([0])

        if len(self.tensor_in_list) > 3:
            # 优化路径: 增加输入强化搬运信息 num_groups/group_len_table
            self._lower_optimize(job, k_, k16, m, b16, block_size_)
        else:
            # 逐token扫描slot_mapping
            self._lower_per_token(job, k_, k16, m, b16, block_size_)

        job.scalar_wait(False, [0])
        job.scalar_set(self.sbarrier)
        return job

    def _lower_per_token(self, job, k_, k16, m, b16, block_size_):
        """逐token扫描slot_mapping, 按page分组处理"""
        i = Var("i", dtype=SHType.int32)
        length = Var("length", dtype=SHType.int32)
        job._var_init(length, SHType.int32, 0)
        with job._for(i, 0, i < m, 1):
            slot_id = Var("slot_id", dtype=SHType.int32)
            job._load_from_tensor(slot_id, self.tensor_in_list[2], i, self.tensor_in_list[2].tcm_region)
            with job._if(slot_id < 0):
                job._fn(f"break;")
            job._var_assgin(length, 1)
            next_slot_id = Var("next_slot_id", dtype=SHType.int32)
            next_i = Var("(i + 1)", dtype=SHType.int32)
            job._load_from_tensor(next_slot_id, self.tensor_in_list[2], next_i)
            with job._if((next_slot_id == slot_id + 1) & ((slot_id - length + 1) % (block_size_ * b16) + length < block_size_ * b16)):
                job._fn("continue;")
            with job._else():
                first_slot_in_seg = slot_id - length + 1
                page_idx = first_slot_in_seg // (block_size_ * b16)
                page_offset = first_slot_in_seg % (block_size_ * b16)
                self._pipeline_segment_dma(job, i - length + 1, length, page_idx, page_offset,
                                           k_, k16, b16, block_size_)
                job._var("length", SHType.int32, 0)

    def _lower_optimize(self, job, k_, k16, m, b16, block_size_):
        """
        优化路径
        tensor[3] = num_groups (tile_num, 1), tensor[4] = group_len_table (tile_num, max_num_groups)
        """
        page_slots = block_size_ * b16
        num_groups_tensor = self.tensor_in_list[3]
        group_len_table_tensor = self.tensor_in_list[4]
        slot_mapping_tensor = self.tensor_in_list[2]

        num_groups = Var("num_groups", dtype=SHType.int32)
        job._load_from_tensor(num_groups, num_groups_tensor, 0, num_groups_tensor.tcm_region)

        with job._if(num_groups == 1):
            # 单组：
            self._pipeline_consecutive_body(job, k_, k16, b16, block_size_,
                                            page_slots, group_len_table_tensor, slot_mapping_tensor)
        with job._else():
            # 多组: 连续存储划分一组 逐组迭代
            self._pipeline_multi_group_body(job, k_, k16, b16, block_size_,
                                            page_slots, num_groups,
                                            group_len_table_tensor, slot_mapping_tensor)

    def _pipeline_consecutive_body(self, job, k_, k16, b16, block_size_,
                                   page_slots, group_len_table_tensor, slot_mapping_tensor):
        """单组 consecutive优化体: 整页跳过page load
        
        valid_m = group_len_table[0], 仅1次除法+取模, 首页/整页循环/尾页三段
        """
        # valid_m = group_len_table[0] (单组, 直接读)    
        valid_m = Var("valid_m", dtype=SHType.int32)
        job._load_from_tensor(valid_m, group_len_table_tensor, 0, group_len_table_tensor.tcm_region)

        # 读first_slot, 仅1次除法+取模
        first_slot = Var("first_slot", dtype=SHType.int32)
        job._load_from_tensor(first_slot, slot_mapping_tensor, 0, slot_mapping_tensor.tcm_region)
        first_page = job._var_init("first_page", SHType.int32, first_slot / page_slots)
        first_offset = job._var_init("first_offset", SHType.int32, first_slot % page_slots)

        cursor = Var("cursor", dtype=SHType.int32)
        page_idx = Var("page_idx", dtype=SHType.int32)
        job._var_init(cursor, SHType.int32, 0)
        job._var_init(page_idx, SHType.int32, first_page)

        # 首页: 可能部分页, 不跳过page load
        with job._if(first_offset != 0):
            first_seg = job._var_init("first_seg", SHType.int32, page_slots - first_offset)
            job._fn(f"if (first_seg > valid_m) first_seg = valid_m;")
            self._pipeline_segment_dma(job, cursor, first_seg, page_idx, first_offset,
                                       k_, k16, b16, block_size_, skip_page_load=False)
            job._var_assgin(cursor, first_seg)
            job._var_assgin(page_idx, 1)

        # 计算整页数和尾长
        remaining = job._var_init("remaining", SHType.int32, valid_m - cursor)
        full_page_count = job._var_init("full_page_count", SHType.int32, remaining / page_slots)
        tail_len = job._var_init("tail_len", SHType.int32, remaining % page_slots)

        # 整页循环: scatter WDMA batch优化
        effective_cores = min(k_, L2.CORE_NUM)
        per_core_k_ = (k_ + effective_cores - 1) // effective_cores
        ele_bytes_in = self.tensor_in_list[0].ele_bytes
        max_scatter_batch = min(128, L2.L2_SIZE // 2 // (per_core_k_ * b16 * k16 * ele_bytes_in))

        full_batches = job._var_init("full_batches", SHType.int32, full_page_count / max_scatter_batch)
        tail_pages = job._var_init("tail_pages", SHType.int32, full_page_count % max_scatter_batch)

        # 满批scatter循环 (固定batch大小, 编译期常量strides)
        b = Var("b", dtype=SHType.int32)
        with job._for(b, 0, b < full_batches, 1):
            self._pipeline_scatter_batch_dma(job, cursor, max_scatter_batch, page_idx,
                                             k_, k16, b16, block_size_)
            job._var_assgin(cursor, max_scatter_batch * page_slots)
            job._var_assgin(page_idx, max_scatter_batch)

        # 尾部scatter (动态batch大小)
        with job._if(tail_pages > 0):
            self._pipeline_scatter_batch_dma(job, cursor, tail_pages, page_idx,
                                             k_, k16, b16, block_size_)
            job._var_assgin(cursor, tail_pages * page_slots)
            job._var_assgin(page_idx, tail_pages)

        # 尾页: 部分页, 不跳过page load
        with job._if(tail_len > 0):
            self._pipeline_segment_dma(job, cursor, tail_len, page_idx, 0,
                                       k_, k16, b16, block_size_, skip_page_load=False)

    def _pipeline_multi_group_body(self, job, k_, k16, b16, block_size_,
                                   page_slots, num_groups,
                                   group_len_table_tensor, slot_mapping_tensor):
        """多组迭代体: 检测all-full-pages走跨组scatter, 否则逐组处理"""
        all_full = Var("all_full", dtype=SHType.int32)
        total_m = Var("total_m", dtype=SHType.int32)
        scan_cursor = Var("scan_cursor", dtype=SHType.int32)
        job._var_init(all_full, SHType.int32, 1)
        job._var_init(total_m, SHType.int32, 0)
        job._var_init(scan_cursor, SHType.int32, 0)

        ss = Var("ss", dtype=SHType.int32)
        with job._for(ss, 0, ss < num_groups, 1):
            scan_slot = Var("scan_slot", dtype=SHType.int32)
            job._load_from_tensor(scan_slot, slot_mapping_tensor, scan_cursor, slot_mapping_tensor.tcm_region)
            scan_group_len = Var("scan_group_len", dtype=SHType.int32)
            job._load_from_tensor(scan_group_len, group_len_table_tensor, ss, group_len_table_tensor.tcm_region)
            # 检测: 所有组是否都是满page (first_offset==0, group_len%page_slots==0)
            job._fn(f"if (scan_slot % {page_slots} != 0 || scan_group_len % {page_slots} != 0) all_full = 0;")
            job._var_assgin(total_m, scan_group_len)
            job._var_assgin(scan_cursor, scan_group_len)

        with job._if(all_full == 1):
            # 跨组scatter: 所有页均满, 用scatter WDMA批量写回
            self._pipeline_all_full_scatter_body(job, k_, k16, b16, block_size_,
                                                 page_slots, total_m, slot_mapping_tensor)
        with job._else():
            # 逐组处理, 每组内满页用scatter
            self._pipeline_per_group_body(job, k_, k16, b16, block_size_,
                                          page_slots, num_groups,
                                          group_len_table_tensor, slot_mapping_tensor)

    def _pipeline_all_full_scatter_body(self, job, k_, k16, b16, block_size_,
                                        page_slots, total_m, slot_mapping_tensor):
        """跨组scatter: 所有组均满page, 从slot_mapping读非连续page索引"""
        effective_cores = min(k_, L2.CORE_NUM)
        per_core_k_ = (k_ + effective_cores - 1) // effective_cores
        ele_bytes_in = self.tensor_in_list[0].ele_bytes
        max_scatter_batch = min(128, L2.L2_SIZE // 2 // (per_core_k_ * b16 * k16 * ele_bytes_in))

        total_pages = job._var_init("total_pages", SHType.int32, total_m / page_slots)

        cursor = Var("cursor", dtype=SHType.int32)
        job._var_init(cursor, SHType.int32, 0)

        full_batches = job._var_init("full_batches", SHType.int32, total_pages / max_scatter_batch)
        tail_pages = job._var_init("tail_pages", SHType.int32, total_pages % max_scatter_batch)

        # 满批scatter循环 (从slot_mapping读page索引, 非连续)
        b = Var("b", dtype=SHType.int32)
        with job._for(b, 0, b < full_batches, 1):
            self._pipeline_scatter_batch_dma(job, cursor, max_scatter_batch, None,
                                             k_, k16, b16, block_size_,
                                             from_slot_mapping=True)
            job._var_assgin(cursor, max_scatter_batch * page_slots)

        # 尾部scatter
        with job._if(tail_pages > 0):
            self._pipeline_scatter_batch_dma(job, cursor, tail_pages, None,
                                             k_, k16, b16, block_size_,
                                             from_slot_mapping=True)

    def _pipeline_per_group_body(self, job, k_, k16, b16, block_size_,
                                 page_slots, num_groups,
                                 group_len_table_tensor, slot_mapping_tensor):
        """逐组处理: 每组内首尾非满页用segment DMA (load原页+offset写入), 中间满页用scatter批量回写"""
        effective_cores = min(k_, L2.CORE_NUM)
        per_core_k_ = (k_ + effective_cores - 1) // effective_cores
        ele_bytes_in = self.tensor_in_list[0].ele_bytes
        max_scatter_batch = min(128, L2.L2_SIZE // 2 // (per_core_k_ * b16 * k16 * ele_bytes_in))

        g = Var("g", dtype=SHType.int32)
        cursor = Var("cursor", dtype=SHType.int32)
        job._var_init(cursor, SHType.int32, 0)

        with job._for(g, 0, g < num_groups, 1):
            # 从TCM读group_len
            group_len = Var("group_len", dtype=SHType.int32)
            job._load_from_tensor(group_len, group_len_table_tensor, g, group_len_table_tensor.tcm_region)

            # 从slot_mapping TCM读该组的first_slot
            first_slot = Var("first_slot", dtype=SHType.int32)
            job._load_from_tensor(first_slot, slot_mapping_tensor, cursor, slot_mapping_tensor.tcm_region)

            # 每组仅1次除法+取模
            first_page = job._var_init("first_page", SHType.int32, first_slot / page_slots)
            first_offset = job._var_init("first_offset", SHType.int32, first_slot % page_slots)

            remaining = Var("remaining", dtype=SHType.int32)
            page_idx = Var("page_idx", dtype=SHType.int32)
            job._var_init(remaining, SHType.int32, group_len)
            job._var_init(page_idx, SHType.int32, first_page)

            # 首页: 非满页需load原页数据, 根据offset写入
            with job._if(first_offset != 0):
                first_seg = job._var_init("first_seg", SHType.int32, page_slots - first_offset)
                job._fn(f"if (first_seg > remaining) first_seg = remaining;")
                self._pipeline_segment_dma(job, cursor, first_seg, page_idx, first_offset,
                                           k_, k16, b16, block_size_)
                job._var_assgin(cursor, first_seg)
                job._var(remaining.label, SHType.int32, remaining - first_seg)
                job._var_assgin(page_idx, 1)

            # 满页: scatter WDMA批量回写 (无需load原页)
            full_page_count = job._var_init("full_page_count", SHType.int32, remaining / page_slots)
            tail_len = job._var_init("tail_len", SHType.int32, remaining % page_slots)

            full_batches = job._var_init("full_batches", SHType.int32, full_page_count / max_scatter_batch)
            grp_tail_pages = job._var_init("grp_tail_pages", SHType.int32, full_page_count % max_scatter_batch)

            b = Var("b", dtype=SHType.int32)
            with job._for(b, 0, b < full_batches, 1):
                self._pipeline_scatter_batch_dma(job, cursor, max_scatter_batch, page_idx,
                                                 k_, k16, b16, block_size_)
                job._var_assgin(cursor, max_scatter_batch * page_slots)
                job._var_assgin(page_idx, max_scatter_batch)

            with job._if(grp_tail_pages > 0):
                self._pipeline_scatter_batch_dma(job, cursor, grp_tail_pages, page_idx,
                                                 k_, k16, b16, block_size_)
                job._var_assgin(cursor, grp_tail_pages * page_slots)
                job._var_assgin(page_idx, grp_tail_pages)

            # 尾页: 非满页需load原页数据
            with job._if(tail_len > 0):
                self._pipeline_segment_dma(job, cursor, tail_len, page_idx, 0,
                                           k_, k16, b16, block_size_)
                job._var_assgin(cursor, tail_len)

    def _pipeline_scatter_batch_dma(self, job, token_idx, batch_pages, page_idx,
                                    k_, k16, b16, block_size_,
                                    from_slot_mapping=False):
        """ RISC-V写param → RDMA fill_param → RDMA input → DLT → scatter WDMA
        batch_pages可以是int(编译期常量)或Var(运行时动态)
        
        Args:
            token_idx: 起始token游标 (Var)
            batch_pages: 本批page数 (int或Var)
            page_idx: 起始page索引 (Var), from_slot_mapping=True时忽略
            from_slot_mapping: True时从slot_mapping读page索引(非连续页),
                               False时使用page_idx+sp(连续页)
        """
        effective_cores = min(k_, L2.CORE_NUM)
        per_core_k_ = (k_ + effective_cores - 1) // effective_cores
        ele_bytes_in = self.tensor_in_list[0].ele_bytes
        ele_bytes_out = self.tensor_out_list[0].ele_bytes
        page_slots = block_size_ * b16
        page_size_out = k_ * b16 * k16 * ele_bytes_out
        seg_len = batch_pages * page_slots

        assert block_size_ == 1, "TODO : block_size > 1"

        # --- Step 1: MCU写page索引到scratch TCM (复用slot_mapping区域) ---
        slot_mapping_tensor = self.tensor_in_list[2]
        sp = Var("sp", dtype=SHType.int32)
        if from_slot_mapping:
            # 非连续页: 从slot_mapping读每个page边界处的slot, 除以page_slots得page索引
            with job._for(sp, 0, sp < batch_pages, 1):
                slot_idx = job._var_init("slot_idx", SHType.int32, token_idx + sp * page_slots)
                slot_val = Var("slot_val", dtype=SHType.int32)
                job._load_from_tensor(slot_val, slot_mapping_tensor,
                                      slot_idx,
                                      slot_mapping_tensor.tcm_region)
                page_for_sp = job._var_init("page_for_sp", SHType.int32, slot_val / page_slots)
                job._addr_write(page_for_sp, slot_mapping_tensor.addr, sp,
                                ele_bytes=4, reg_region=slot_mapping_tensor.tcm_region)
        else:
            # 连续页: page_idx, page_idx+1, ...
            with job._for(sp, 0, sp < batch_pages, 1):
                job._addr_write(page_idx + sp, slot_mapping_tensor.addr, sp,
                                ele_bytes=4, reg_region=slot_mapping_tensor.tcm_region)

        # --- Step 2: RDMA fill_param — 加载scatter参数到WDMA scatter param buffer ---
        scatter_param_src = slot_mapping_tensor.clone(
            name='scatter_param_src',
            shape=(batch_pages,),
            strides=None)
        scatter_param_dst = slot_mapping_tensor.clone(
            name='scatter_param_dst',
            addr=0,
            loc=BufferType.Param_WDMA_Scatter,
            shape=(batch_pages,),
            strides=None)
        fill_param_kernel = KlRDMA("fill_param_kernel")
        fill_param_kernel.construct(
            [scatter_param_src],
            [scatter_param_dst],
            {'rdma_mode': 'fill_param'})
        fill_param_kernel.set_wbarrier([0])
        job._fn(fill_param_kernel)

        # --- Step 3: RDMA input — 加载batch×page_slots个token到L2前半 ---
        t_input_tensor = self.gen_tiling_in_tensor(token_idx, seg_len)
        t_in_buffer_tensor = t_input_tensor.clone(
            name=t_input_tensor.name + '_buffer',
            addr=0,
            loc=BufferType.L2,
            strides=[[t_input_tensor.size // k_ // L2.DMA_UNITS, per_core_k_, effective_cores, 1],
                     [1, t_input_tensor.size // k_ // L2.DMA_UNITS, L2.CORE_STRIDE // L2.DMA_UNITS, 0]])
        load_input_kernel = KlRDMA("load_input_kernel")
        load_input_kernel.construct([t_input_tensor], [t_in_buffer_tensor])
        load_input_kernel.set_sbarrier([1])
        job._fn(load_input_kernel)

        # --- Step 4: DLT transpose — 输出按page分组的K'-major布局 ---
        trans_in_tensor = self.gen_trans_in_tensor(
            t_in_buffer_tensor.clone(shape=[per_core_k_, t_input_tensor.shape[1], k16]),
            token_idx, seg_len)
        trans_out_l2_addr = L2.L2_SIZE // 2
        trans_out_tensor = trans_in_tensor.clone(
            name=trans_in_tensor.name + '_trans_out',
            addr=trans_out_l2_addr,
            loc=BufferType.L2,
            strides=[[seg_len * k16 * ele_bytes_in // L2.DLT_UNITS, per_core_k_, 1, 1],
                     [1, seg_len * k16 * ele_bytes_in // L2.DLT_UNITS, 0, 0]])
        trans_kernel = KlDLT("trans_cache_kernel")
        trans_kernel.construct([trans_in_tensor], [trans_out_tensor])
        trans_kernel.set_wbarrier([1])
        trans_kernel.set_sbarrier([2])
        job._fn(trans_kernel)

        # --- Step 5: Scatter WDMA — 一次写回N个page ---
        # loop0=data/page/K, loop1=pages(scatter), loop2=K-groups/core, loop3=cores
        b16_k16_dma_in = b16 * k16 * ele_bytes_in // L2.DMA_UNITS
        b16_k16_dma_out = b16 * k16 * ele_bytes_out // L2.DMA_UNITS
        # src (L2后半): DLT输出布局 — 每K组内pages连续
        scatter_src = self.tensor_in_list[0].clone(
            name='scatter_wdma_src',
            dtype=self.tensor_in_list[0].dtype,
            addr=L2.L2_SIZE // 2,
            loc=BufferType.L2,
            shape=(batch_pages, k_, b16, k16),
            strides=[[b16_k16_dma_in, batch_pages, per_core_k_, effective_cores],
                     [1, b16_k16_dma_in, batch_pages * b16_k16_dma_in, L2.CORE_STRIDE // L2.DMA_UNITS]])
        # dst (TCM): scatter在loop1(page维), param[j]提供page索引
        scatter_dst = self.tensor_out_list[0].clone(
            name='scatter_wdma_dst',
            addr=self.tensor_out_list[0].addr,
            shape=(batch_pages, k_, b16, k16),
            strides=[[b16_k16_dma_out, batch_pages, per_core_k_, effective_cores],
                     [1, page_size_out // L2.DMA_UNITS, b16_k16_dma_out, per_core_k_ * b16_k16_dma_out]])
        scatter_wdma = KlWDMA("scatter_page_out")
        scatter_wdma.construct([scatter_src], [scatter_dst], self.attrs)
        scatter_wdma.dma_cfg.set_scatter_en(1)
        scatter_wdma.dma_cfg.set_scatter_index(1)
        scatter_wdma.kn_type += '_scatter'
        scatter_wdma.set_wbarrier([2])
        scatter_wdma.set_sbarrier([0])
        job._fn(scatter_wdma)

    def _pipeline_segment_dma(self, job, token_idx, seg_len, page_idx, page_offset,
                              k_, k16, b16, block_size_, skip_page_load=False):
        """RDMA input → RDMA page → DLT → WDMA
        
        Args:
            skip_page_load: True时跳过RDMA加载cache page (整页写入场景)
        """
        effective_cores = min(k_, L2.CORE_NUM)
        per_core_k_ = (k_ + effective_cores - 1) // effective_cores
        ele_bytes_in = self.tensor_in_list[0].ele_bytes
        ele_bytes_out = self.tensor_out_list[0].ele_bytes

        # --- RDMA load input ---
        t_input_tensor = self.gen_tiling_in_tensor(token_idx, seg_len)
        t_in_buffer_tensor = t_input_tensor.clone(
            name=t_input_tensor.name + '_buffer',
            addr=0,
            loc=BufferType.L2,
            strides=[[t_input_tensor.size // k_ // L2.DMA_UNITS, per_core_k_, effective_cores, 1],
                     [1, t_input_tensor.size // k_ // L2.DMA_UNITS, L2.CORE_STRIDE // L2.DMA_UNITS, 0]])
        load_input_kernel = KlRDMA("load_input_kernel")
        load_input_kernel.construct([t_input_tensor], [t_in_buffer_tensor])
        load_input_kernel.set_wbarrier([0])

        # --- Page tensors (RDMA load + WDMA writeback共用) ---
        block_phy_addr = self.tensor_out_list[0].addr + page_idx * block_size_ * b16 * k_ * k16 * ele_bytes_out
        assert block_size_ == 1, "TODO : block_size > 1"
        page_in_tensor = self.tensor_out_list[0].clone(
            name=self.tensor_out_list[0].name + '_page_in',
            addr=block_phy_addr,
            shape=[block_size_, k_, b16, k16],
            strides=[[per_core_k_ * b16 * k16 * ele_bytes_out // L2.DMA_UNITS, effective_cores, 1, 1],
                     [1, per_core_k_ * b16 * k16 * ele_bytes_out // L2.DMA_UNITS, 0, 0]])
        page_in_buffer_tensor = page_in_tensor.clone(
            name=page_in_tensor.name + '_buffer',
            dtype=self.tensor_in_list[0].dtype,
            addr=L2.L2_SIZE // 2,
            loc=BufferType.L2,
            strides=[[per_core_k_ * b16 * k16 * ele_bytes_in // L2.DMA_UNITS, effective_cores, 1, 1],
                     [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0]])

        if not skip_page_load:
            # Normal: input RDMA(wB0) → page RDMA(sB1), RDMA FIFO保序
            job._fn(load_input_kernel)
            load_page_kernel = KlRDMA("load_page_kernel")
            load_page_kernel.construct([page_in_tensor], [page_in_buffer_tensor], self.attrs)
            load_page_kernel.set_sbarrier([1])
            job._fn(load_page_kernel)
        else:
            # 整页写入: 跳过page load, input RDMA完成时设sB1保证DLT读到有效数据
            load_input_kernel.set_sbarrier([1])
            job._fn(load_input_kernel)

        # --- DLT transpose ---
        trans_in_tensor = self.gen_trans_in_tensor(
            t_in_buffer_tensor.clone(shape=[per_core_k_, t_input_tensor.shape[1], k16]),
            token_idx, seg_len)
        trans_out_l2_addr = L2.L2_SIZE // 2 + page_offset * k16 * ele_bytes_in
        trans_out_tensor = trans_in_tensor.clone(
            name=trans_in_tensor.name + '_trans_out',
            addr=trans_out_l2_addr,
            loc=BufferType.L2,
            strides=[[seg_len * k16 * ele_bytes_in // L2.DLT_UNITS, per_core_k_, 1, 1],
                     [1, b16 * k16 * ele_bytes_in // L2.DLT_UNITS, 0, 0]])
        trans_kernel = KlDLT("trans_cache_kernel")
        trans_kernel.construct([trans_in_tensor], [trans_out_tensor])
        trans_kernel.set_wbarrier([1])
        trans_kernel.set_sbarrier([2])
        job._fn(trans_kernel)

        # --- WDMA write back cache ---
        page_out_kernel = KlWDMA("page_out_kernel")
        page_out_kernel.construct([page_in_buffer_tensor], [page_in_tensor], self.attrs)
        page_out_kernel.set_wbarrier([2])
        page_out_kernel.set_sbarrier([0])
        job._fn(page_out_kernel)

    
    def gen_tiling_in_tensor(self, idx : Var, length: Union[int, Var]) -> SHTensor:
        tile_num, k_, m, k16 = self.tensor_in_list[0].shape
        align_length = L2.DMA_UNITS // self.tensor_in_list[0].ele_bytes // k16
        start_idx = idx // align_length * align_length
        if isinstance(length, int) and length == 1:
            length = align_length
        else:
            length = (length + (idx % align_length) + align_length - 1) // align_length * align_length
        addr = self.tensor_in_list[0].addr + start_idx * k16 * self.tensor_in_list[0].ele_bytes
        strides = [[length * k16 * self.tensor_in_list[0].ele_bytes // L2.DMA_UNITS, k_, 1, 1],
                   [1, m * k16 * self.tensor_in_list[0].ele_bytes // L2.DMA_UNITS, 0, 0]]
        return self.tensor_in_list[0].clone(name=self.tensor_in_list[0].name + '_tiling',
                                            shape=[k_, length, k16],
                                            addr=addr,
                                            strides=strides)
    

    def gen_trans_in_tensor(self, tiling_tensor: SHTensor, idx: Var, length: Union[int, Var]) -> SHTensor:
        k_, in_length, k16 = tiling_tensor.shape
        align_length = L2.DMA_UNITS // tiling_tensor.ele_bytes // k16
        start_idx = idx % align_length
        addr = tiling_tensor.addr + start_idx * k16 * tiling_tensor.ele_bytes
        strides = [[length * k16 * tiling_tensor.ele_bytes // L2.DLT_UNITS, k_, 1, 1],
                   [1, in_length * k16 * tiling_tensor.ele_bytes // L2.DLT_UNITS, 0, 0]]
        return tiling_tensor.clone(name=tiling_tensor.name + '_trans',
                                   shape=[k_, length, k16],
                                   loc=BufferType.L2,
                                   addr=addr,
                                   strides=strides)