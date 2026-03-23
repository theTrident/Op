from AGOPS.operator_compiler.kernel import KlRDMA, KlDLT, VROPEKernel
from AGOPS.operator_compiler.task.dlt.schedule.kernel_manager import KernelBlock, KernelManager
from AGOPS.operator_compiler.task.dlt.schedule.db_tensor_manager import *
from AGOPS.operator_compiler.task.dlt.schedule.tensor_manager import *
from AGOPS.utility import TensorName as TN
from AGOPS.utility import KernelName as KN
from AGOPS.utility import L2, SHType, Var, BracketExpr


class RopeOptimizedKernels(KernelManager):
    """
    较原始RopeKernels的优化点：
    1. 当前主要针对 K_=1/2场景：M切块1025/512。进行多批次(4/2次)gather
    2. 支持双缓冲流水线：分别生成Prologue/LoopBody/Epilogue三个阶段的独立kernels
    """
    
    def __init__(self, ctx):
        super().__init__(ctx)
        self.tn_tensor = RopeOptimizedTensors(self.ctx)
        self._tn_block_cached = None  # 缓存tensor block
        self.gather_batch_size = 256  # 每批gather的position数量
    
    def _get_tn_block(self):
        """获取或创建tensor block（缓存以便多阶段复用）"""
        if self._tn_block_cached is None:
            self._tn_block_cached = self.tn_tensor.make()
        return self._tn_block_cached
    
    def make_loop_double_buffer(self):
        tn_block = self._get_tn_block()
        
        # 生成三个独立的kernel blocks
        prologue_kblock = self._make_prologue_kernels(tn_block)
        loop_body_kblock = self._make_loop_body_kernels(tn_block)
        epilogue_kblock = self._make_epilogue_kernels(tn_block)
        
        return prologue_kblock, loop_body_kblock, epilogue_kblock, tn_block.vars
    
    def _make_prologue_kernels(self, tn_block):
        """
        生成Prologue阶段的kernels
        - rdma_x_0: 加载input data
        - rdma_ids_0: fill_param
        - dlt_x_0: 转置input data
        - rdma_cos_core_0: gather cos
        - rdma_sin_core_0: gather sin
        - dlt_cos_0: cos数据变换
        - dlt_sin_0: sin数据变换
        """
        kblock = KernelBlock()
        
        K_ = self.ctx.in_list[0].shape[1]
        M = self.ctx.in_list[0].shape[2]
        
        if K_ < 8:
            actual_gather_batches = self._calculate_actual_gather_batches(M, K_)
            load_block = self.make_batch_gather_load(tn_block.load_tensors, actual_gather_batches)
            kblock.gather_batches = actual_gather_batches
        else:
            if self.ctx.rope_mode in ['M7']:
                load_block = self.kn_gen.rope_load_10(tn_block.load_tensors)
            elif self.ctx.rope_mode in ['M8']:
                load_block = self.kn_gen.rope_load_11(tn_block.load_tensors)
            else:
                assert False, "not support now!"
            kblock.gather_batches = 1
        
        # Prologue包含所有load kernels，包括dlt_cos和dlt_sin
        # 不需要过滤，直接使用全部
        kblock.loads(load_block)
        return kblock
    
    def _make_loop_body_kernels(self, tn_block):
        """
        生成Loop Body阶段的kernels
        1. rope_compute_i - VECTOR计算（使用Prologue或上一迭代准备的cos/sin）
        2. rdma_x_{i+1}, dlt_x_{i+1}, rdma_ids_{i+1}, rdma_cos_{i+1}, rdma_sin_{i+1} - load
        3. dlt_cos_{i+1}, dlt_sin_{i+1} - 为下一迭代或Epilogue准备cos/sin
        4. dlt_trans_i, wdma_x_i - store
        """
        kblock = KernelBlock()
        
        K_ = self.ctx.in_list[0].shape[1]
        M = self.ctx.in_list[0].shape[2]
        
        # 生成独立的load kernels
        if K_ < 8:
            actual_gather_batches = self._calculate_actual_gather_batches(M, K_)
            load_block = self.make_batch_gather_load(tn_block.load_tensors, actual_gather_batches)
            kblock.gather_batches = actual_gather_batches
        else:
            if self.ctx.rope_mode in ['M7']:
                load_block = self.kn_gen.rope_load_10(tn_block.load_tensors)
            elif self.ctx.rope_mode in ['M8']:
                load_block = self.kn_gen.rope_load_11(tn_block.load_tensors)
            else:
                assert False, "not support now!"
            kblock.gather_batches = 1
        
        # 分离 load_block 中的 kernels
        dlt_cos_sin_block = {}  # dlt_cos, dlt_sin - 在 load 之后执行
        pure_load_block = {}    # rdma_x, dlt_x, rdma_ids, rdma_cos, rdma_sin
        
        for k, v in load_block.items():
            if k in [KN.Rope.dlt_cos, KN.Rope.dlt_sin]:
                dlt_cos_sin_block[k] = v
            else:
                pure_load_block[k] = v
        
        # 生成独立的compute kernels (rope_compute)
        compute_block = self.kn_gen.rope_compute_fused(tn_block.compute_tensors)
        
        # 生成独立的store kernels
        store_block = self.kn_gen.rope_store_1(tn_block.store_tensors)
        
        # 1. Compute阶段: rope_compute（使用Prologue或上一迭代准备的cos/sin）
        kblock.loads(compute_block)  # rope_compute
        
        # 2. Load阶段: rdma_x, dlt_x, rdma_ids, rdma_cos, rdma_sin
        kblock.loads(pure_load_block)
        
        # 3. DLT cos/sin: 为下一迭代或Epilogue准备数据
        kblock.loads(dlt_cos_sin_block)  # dlt_x_cos, dlt_x_sin
        
        # 4. Store阶段: dlt_trans, wdma
        kblock.loads(store_block)
        
        return kblock
    
    def _make_epilogue_kernels(self, tn_block):
        """
        生成Epilogue阶段的kernels：
        - rope_compute_last - VECTOR计算（使用Loop Body最后一次迭代准备的cos/sin）
        - dlt_trans_last - 输出数据变换
        - wdma_x_last - 写回输出
        """
        kblock = KernelBlock()
        
        K_ = self.ctx.in_list[0].shape[1]
        M = self.ctx.in_list[0].shape[2]
        
        if K_ < 8:
            actual_gather_batches = self._calculate_actual_gather_batches(M, K_)
            kblock.gather_batches = actual_gather_batches
        else:
            kblock.gather_batches = 1
        
        # 生成独立的compute kernels (rope_compute)
        compute_block = self.kn_gen.rope_compute_fused(tn_block.compute_tensors)
        
        # 生成独立的store kernels
        store_block = self.kn_gen.rope_store_1(tn_block.store_tensors)
        
        # Epilogue顺序：compute → store
        kblock.loads(compute_block)  # rope_compute
        kblock.loads(store_block)    # dlt_trans, wdma
        
        return kblock
    
    def make_rest(self):
        self.tn_block = self.tn_tensor.make()
        
        K_ = self.ctx.in_list[0].shape[1]
        # 获取实际的M值（主循环是tile，尾块是rest）
        M = self.ctx.in_list[0].shape[2]
        
        # 判断是否为尾块场景（M是动态值BracketExpr）
        is_rest_block = not isinstance(M, (int, float))
        
        if K_ < 8:
            if is_rest_block:
                # 尾块场景：使用单次gather，避免barrier问题
                load_block = self.make_single_gather_load(self.tn_block.load_tensors)
                # 尾块使用单次gather，gather_batches=1
                self.kblock.gather_batches = 1
            else:
                # 主循环场景：使用多批次gather
                actual_gather_batches = self._calculate_actual_gather_batches(M, K_)
                load_block = self.make_batch_gather_load(self.tn_block.load_tensors, actual_gather_batches)
                self.kblock.gather_batches = actual_gather_batches
        else:
            # 其他场景：使用原有加载逻辑
            if self.ctx.rope_mode in ['M7']:
                load_block = self.kn_gen.rope_load_10(self.tn_block.load_tensors)
            elif self.ctx.rope_mode in ['M8']:
                load_block = self.kn_gen.rope_load_11(self.tn_block.load_tensors)
            else:
                assert False, "not support now!"
            self.kblock.gather_batches = 1
        
        # 复用rope_compute_fused
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        
        return self.kblock, self.tn_block.vars
    
    def _calculate_actual_gather_batches(self, M, K_):
        """
        根据实际M值计算需要的gather批次数。
        """
        batch_size = self.gather_batch_size
        
        if isinstance(M, (int, float)):
            actual_batches = (int(M) + batch_size - 1) // batch_size
        else:
            # 动态值不应该走这个分支，尾块应该使用single_gather
            actual_batches = 4 if K_ == 1 else 2
        
        return actual_batches
    
    def make_single_gather_load(self, load_tensors):
        dict = {}
        core_num = L2.CORE_NUM
        
        # 获取tensors
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]
        
        # 获取维度信息
        K_ = self.ctx.in_list[0].shape[1]
        K_pad = self.ctx.in_list[1].shape[2]
        K8 = 8
        M = ids_1tile_tcm.shape[0]  # rest（动态值）
        M_core = M // core_num  # rest/4（动态值）
        ele_bytes = cos_4core.ele_bytes
        
        # =============================================
        # rdma_x: 加载input data
        # =============================================
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {
                'cast_type': self.ctx.cast_type,
                'cast_bias': self.ctx.cast_bias,
            },
        )
        dict[rdma_x.name] = rdma_x
        
        # =============================================
        # dlt_x: 转置input data
        # =============================================
        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x
        
        # =============================================
        # 生成gather kernel模板
        # =============================================
        tile = self.ctx.tile
        loop_offset = self.ctx.loops_i * tile * ids_1tile_tcm.ele_bytes
        
        # 创建循环变量（用于动态地址计算）
        gather_j = Var('gather_j', dtype=SHType.int32)
        # 每批的地址偏移 = M_core * sizeof(position_id) = M_core * 4
        ids_offset_per_batch = M_core * ids_1tile_tcm.ele_bytes
        
        # gather strides配置：每次写入一个core的M_core个position
        # dst_len0 = M_core, dst_len1 = 1（只写一个core）
        gather_strides_cs = [
            [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, 1, 1, 1],
            [1, 0, 0, 0],
        ]
        
        # =============================================
        # _0后缀kernel：用于循环，每次gather M_core个position到一个core
        # fill_param kernel模板: 地址 = base + gather_j * (M_core * 4)
        # =============================================
        rdma_ids = KlRDMA(f"{KN.Embed.rdma_ids}_0")
        # 动态地址：base_addr + gather_j * ids_offset_per_batch
        ids_dynamic_addr = BracketExpr(ids_1tile_tcm.addr + loop_offset) + gather_j * ids_offset_per_batch
        ids_src = ids_1tile_tcm.clone(
            name=f"ids_src_0",
            addr=ids_dynamic_addr,
            shape=(M_core,),
        )
        ids_dst = ids_1core.clone(
            name=f"ids_dst_0",
            shape=(M_core,),
        )
        rdma_ids.construct(
            [ids_src],
            [ids_dst],
            {'rdma_mode': 'fill_param'},
        )
        dict[rdma_ids.name] = rdma_ids
        
        # =============================================
        # gather cos kernel模板
        # 每次gather M_core个position，写入gather_j对应的core
        # dst地址 = base + gather_j * CORE_STRIDE
        # =============================================
        rdma_cos = KlRDMA(f"{KN.Rope.rdma_cos}_0")
        cos_src = cos_1tile_tcm.clone(
            name=f"cos_src_0",
            shape=[1, M_core, K_pad * K8],
            strides=None,
        )
        # 动态dst地址：每批偏移1个core
        cos_offset_per_batch = L2.CORE_STRIDE // L2.DMA_UNITS
        cos_dynamic_dst_addr = BracketExpr(cos_4core.addr // L2.DMA_UNITS) + gather_j * cos_offset_per_batch
        cos_dst = cos_4core.clone(
            name=f"cos_dst_0",
            shape=[1, M_core, K_pad * K8],
            addr=cos_dynamic_dst_addr * L2.DMA_UNITS,  # 转回字节地址
            strides=gather_strides_cs,  # 每次写入一个core
        )
        rdma_cos.construct(
            [cos_src],
            [cos_dst],
            {'rdma_mode': 'gather', 'axis': 1},
        )
        dict[rdma_cos.name] = rdma_cos
        
        # =============================================
        # gather sin kernel模板
        # =============================================
        rdma_sin = KlRDMA(f"{KN.Rope.rdma_sin}_0")
        sin_src = sin_1tile_tcm.clone(
            name=f"sin_src_0",
            shape=[1, M_core, K_pad * K8],
            strides=None,
        )
        sin_dynamic_dst_addr = BracketExpr(sin_4core.addr // L2.DMA_UNITS) + gather_j * cos_offset_per_batch
        sin_dst = sin_4core.clone(
            name=f"sin_dst_0",
            shape=[1, M_core, K_pad * K8],
            addr=sin_dynamic_dst_addr * L2.DMA_UNITS,  # 转回字节地址
            strides=gather_strides_cs,  # 每次写入一个core
        )
        rdma_sin.construct(
            [sin_src],
            [sin_dst],
            {'rdma_mode': 'gather', 'axis': 1},
        )
        dict[rdma_sin.name] = rdma_sin
        
        # =============================================
        # DLT cos: 从K_pad切片到K_
        # =============================================
        dlt_slice_src_strides = [
            [K_ * K8 * ele_bytes // L2.DLT_UNITS, M_core, 1, 1],
            [1, K_pad * K8 * ele_bytes // L2.DLT_UNITS, 0, 0],
        ]
        
        dlt_cos_src = cos_4core.clone(
            name="cos_dlt_src",
            shape=[1, 1, M_core, K_, K8],
            strides=dlt_slice_src_strides,
        )
        dlt_cos_dst = cos_1core.clone(
            name="cos_dlt_dst",
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([dlt_cos_src], [dlt_cos_dst], {})
        dict[dlt_cos.name] = dlt_cos
        
        # =============================================
        # DLT sin: 从K_pad切片到K_
        # =============================================
        dlt_sin_src = sin_4core.clone(
            name="sin_dlt_src",
            shape=[1, 1, M_core, K_, K8],
            strides=dlt_slice_src_strides,
        )
        dlt_sin_dst = sin_1core.clone(
            name="sin_dlt_dst",
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([dlt_sin_src], [dlt_sin_dst], {})
        dict[dlt_sin.name] = dlt_sin
        
        return dict
    
    def make_batch_gather_load(self, load_tensors, gather_batches):
        """
        数据布局（K_=1，limit=1024）：
        - x数据：core 0有position 0-255，core 1有position 256-511，...
        - cos/sin数据需要与x数据对应：
          - batch 0 (pos 0-255) → core 0
          - batch 1 (pos 256-511) → core 1
          - batch 2 (pos 512-767) → core 2
          - batch 3 (pos 768-1023) → core 3
        
        数据布局（K_=2，limit=512）：
        - x数据：core 0有position 0-127，core 1有position 128-255，...
        - cos/sin数据需要与x数据对应：
          - batch 0 (pos 0-255) → core 0 (0-127) + core 1 (128-255)
          - batch 1 (pos 256-511) → core 2 (256-383) + core 3 (384-511)
        """
        dict = {}
        batch_size = self.gather_batch_size  # 每批gather 256个position
        core_num = L2.CORE_NUM
        
        # 获取tensors
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]
        
        # 获取维度信息
        K_ = self.ctx.in_list[0].shape[1]
        K_pad = self.ctx.in_list[1].shape[2]  # cos_cache的K_pad维度
        K8 = 8
        M = ids_1tile_tcm.shape[0]  # 主循环是静态值 即limit
        M_core = M // core_num  # 每个core处理的position数
        ele_bytes = cos_4core.ele_bytes
        
        max_batches = int(gather_batches)
        
        # 生成rdma_x（加载input data）
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {
                'cast_type': self.ctx.cast_type,
                'cast_bias': self.ctx.cast_bias,
            },
        )
        dict[rdma_x.name] = rdma_x
        
        # 生成dlt_x（转置input data）
        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x
        
        # 生成批量gather kernels
        for i in range(max_batches):
            position_offset = i * batch_size
            
            # 计算第i批应该写入哪个core，以及在该core内的偏移
            static_M_core = int(M_core)
            if batch_size == static_M_core:
                # K_=1场景：每批写入一个core
                core_id = i
                intra_core_offset = 0
            else:
                # K_=2场景：batch_size=256, M_core=128
                core_id = (i * batch_size) // static_M_core
                intra_core_offset = ((i * batch_size) % static_M_core) * K_pad * K8 * ele_bytes
            
            core_offset = core_id * L2.CORE_STRIDE + intra_core_offset
            
            # =============================================
            # fill_param kernel: 每批加载position_id
            # =============================================
            rdma_ids = KlRDMA(f"{KN.Embed.rdma_ids}_{i}")
            tile = self.ctx.tile
            loop_offset = self.ctx.loops_i * tile * ids_1tile_tcm.ele_bytes
            ids_src = ids_1tile_tcm.clone(
                name=f"ids_src_{i}",
                addr=ids_1tile_tcm.addr + loop_offset + position_offset * ids_1tile_tcm.ele_bytes,
                shape=(batch_size,),
            )
            ids_dst = ids_1core.clone(
                name=f"ids_dst_{i}",
                shape=(batch_size,),
            )
            rdma_ids.construct(
                [ids_src],
                [ids_dst],
                {'rdma_mode': 'fill_param'},
            )
            dict[rdma_ids.name] = rdma_ids
            
            # =============================================
            # gather cos kernel
            # =============================================
            rdma_cos = KlRDMA(f"{KN.Rope.rdma_cos}_{i}")
            cos_src = cos_1tile_tcm.clone(
                name=f"cos_src_{i}",
                shape=[1, batch_size, K_pad * K8],
                strides=None,
            )
            cos_dst = cos_4core.clone(
                name=f"cos_dst_{i}",
                shape=[1, batch_size, K_pad * K8],
                addr=cos_4core.addr + core_offset,
            )
            rdma_cos.construct(
                [cos_src],
                [cos_dst],
                {'rdma_mode': 'gather', 'axis': 1},
            )
            dict[rdma_cos.name] = rdma_cos
            
            # =============================================
            # gather sin kernel
            # =============================================
            rdma_sin = KlRDMA(f"{KN.Rope.rdma_sin}_{i}")
            sin_src = sin_1tile_tcm.clone(
                name=f"sin_src_{i}",
                shape=[1, batch_size, K_pad * K8],
                strides=None,
            )
            sin_dst = sin_4core.clone(
                name=f"sin_dst_{i}",
                shape=[1, batch_size, K_pad * K8],
                addr=sin_4core.addr + core_offset,
            )
            rdma_sin.construct(
                [sin_src],
                [sin_dst],
                {'rdma_mode': 'gather', 'axis': 1},
            )
            dict[rdma_sin.name] = rdma_sin
        
        # =============================================
        # DLT cos: 从K_pad切片到K_（处理所有M_core个position）
        # =============================================
        dlt_slice_src_strides = [
            [K_ * K8 * ele_bytes // L2.DLT_UNITS, M_core, 1, 1],
            [1, K_pad * K8 * ele_bytes // L2.DLT_UNITS, 0, 0],
        ]
        
        dlt_cos_src = cos_4core.clone(
            name="cos_dlt_src",
            shape=[1, 1, M_core, K_, K8],
            strides=dlt_slice_src_strides,
        )
        dlt_cos_dst = cos_1core.clone(
            name="cos_dlt_dst",
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([dlt_cos_src], [dlt_cos_dst], {})
        dict[dlt_cos.name] = dlt_cos
        
        # =============================================
        # DLT sin: 从K_pad切片到K_（处理所有M_core个position）
        # =============================================
        dlt_sin_src = sin_4core.clone(
            name="sin_dlt_src",
            shape=[1, 1, M_core, K_, K8],
            strides=dlt_slice_src_strides,
        )
        dlt_sin_dst = sin_1core.clone(
            name="sin_dlt_dst",
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([dlt_sin_src], [dlt_sin_dst], {})
        dict[dlt_sin.name] = dlt_sin
        
        return dict


class RopeAlignOptimizedKernels(KernelManager):
    """
    双缓冲流水线结构：
    Prologue (if Loop > 0):
        rdma_ids_0, rdma_x_0, dlt_x_0, rdma_cos_0, rdma_sin_0  (加载第0批)
        rope_compute_0 (输出到buf[0])  (计算第0批)
    
    Loop Body (for i = 1 to Loop-1):
        rdma_ids_{i}, rdma_x_{i}, dlt_x_{i}, rdma_cos_{i}, rdma_sin_{i}  (加载第i批)
        dlt_trans_{i-1}, wdma_x_{i-1} (从buf[(i-1)%2]读取)  (存储第i-1批)
        rope_compute_{i} (输出到buf[i%2])  (计算第i批)
    
    Epilogue (if Loop > 0):
        dlt_trans_final, wdma_x_final (从buf[(Loop-1)%2]读取)  (存储最后一批)
    """
    
    def __init__(self, ctx):
        super().__init__(ctx)
        self.tn_tensor = RopeAlignOptimizedTensors(self.ctx)
        self.rest_tn_tensor = RopeTensors(self.ctx)  # rest只获取一次
        self._tn_block_cached = None
    
    def _get_tn_block(self):
        if self._tn_block_cached is None:
            self._tn_block_cached = self.tn_tensor.make()
        return self._tn_block_cached
    
    def make_loop_double_buffer(self):
        """生成双缓冲流水线的三个阶段kernels"""
        tn_block = self._get_tn_block()
        
        # 生成三个独立的kernel blocks
        prologue_kblock = self._make_prologue_kernels(tn_block)
        loop_body_kblock = self._make_loop_body_kernels(tn_block)
        epilogue_kblock = self._make_epilogue_kernels(tn_block)
        
        return prologue_kblock, loop_body_kblock, epilogue_kblock, tn_block.vars
    
    def _make_prologue_kernels(self, tn_block):
        """
        生成Prologue阶段的kernels - 加载并计算第0批
        - rdma_ids: fill_param
        - rdma_x: 加载input data
        - dlt_x: 转置input data
        - rdma_cos: gather cos
        - rdma_sin: gather sin
        - rope_compute: 计算第0批，输出到buf[0]
        """
        kblock = KernelBlock()
        
        # 使用rope_load_10（K_为8对齐，无需DLT slice）
        load_block = self.kn_gen.rope_load_10(tn_block.load_tensors)
        kblock.loads(load_block)
        
        # 生成compute kernel（输出到buf0）
        compute_block_buf0 = self._make_compute_kernels(tn_block)
        kblock.loads(compute_block_buf0)
        
        return kblock
    
    def _make_loop_body_kernels(self, tn_block):
        """
        生成Loop Body阶段的kernels (for i = 1 to Loop-1)
        执行顺序：
        1. rdma_ids_{i}, rdma_x_{i}, dlt_x_{i}, rdma_cos_{i}, rdma_sin_{i} - 加载第i批
        2. dlt_trans_{i-1}, wdma_x_{i-1} - 存储第i-1批（从buf[(i-1)%2]读取）
        3. rope_compute_{i} - 计算第i批（输出到buf[i%2]）
        
        并行关系：
        - rope_compute_{i} 和 dlt_trans_{i-1}/wdma_x_{i-1} 并行执行
        """
        kblock = KernelBlock()
        
        # 1. 生成load kernels
        load_block = self.kn_gen.rope_load_10(tn_block.load_tensors)
        kblock.loads(load_block)
        
        # 2. 生成store kernels（src 双缓冲，用于存储上一批）
        store_block = self.kn_gen.rope_store_1(tn_block.store_tensors)
        kblock.loads(store_block)
        
        # 3. 生成compute kernels（dst 双缓冲，用于计算当前批）
        compute_block = self._make_compute_kernels(tn_block)
        kblock.loads(compute_block)
        
        return kblock
    
    def _make_epilogue_kernels(self, tn_block):
        """
        生成Epilogue阶段的kernels - 只存储最后一批
        - dlt_trans_final, wdma_x_final (从buf[(Loop-1)%2]读取)
        """
        kblock = KernelBlock()
        
        # 生成store kernels（双缓冲，用于存储最后一批）
        store_block = self.kn_gen.rope_store_1(tn_block.store_tensors)
        kblock.loads(store_block)
        
        return kblock
    
    def _make_compute_kernels(self, tn_block):
        """生成指定缓冲区的compute kernels"""  
        rope_compute = tn_block.compute_tensors[TN.Rope.rope_compute]
        x_1core = tn_block.load_tensors[TN.Rope.x_1core]
        cos_1core = tn_block.load_tensors[TN.Rope.cos_1core]
        sin_1core = tn_block.load_tensors[TN.Rope.sin_1core]
        print(f"x_1core: {x_1core.addr}, cos_1core: {cos_1core.addr}, sin_1core: {sin_1core.addr}", flush=True)
        
        rope = VROPEKernel(f'{KN.Rope.rope_compute}')
        rope.construct([x_1core, cos_1core, sin_1core], [rope_compute], {})
        
        return {rope.name: rope}
    
    def make_rest(self):
        """生成尾块处理的kernels"""
        self.tn_block = self.rest_tn_tensor.make()
        
        # 使用rope_load_10（K_为8对齐，无需DLT slice）
        load_block = self.kn_gen.rope_load_10(self.tn_block.load_tensors)
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        
        return self.kblock, self.tn_block.vars
