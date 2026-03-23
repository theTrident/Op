from AGOPS.operator_compiler.task.dlt.schedule.tensor_manager import TensorManager
from AGOPS.utility import TensorName as TN
from AGOPS.utility import L2, SHTensor, SHType, BufferType


class RopeOptimizedTensors(TensorManager):
    """
    L2地址分配：
    - tmp_space_l[0]: x_4core
    - tmp_space_l[1]: x_1core
    - tmp_space_l[2]: cos_4core (gather目标)
    - tmp_space_l[3]: sin_4core (gather目标)
    - tmp_space_l[4]: cos_1core (DLT输出，VECTOR输入)
    - tmp_space_l[5]: sin_1core (DLT输出，VECTOR输入)
    """
    
    def __init__(self, ctx):
        super().__init__(ctx)
        self.in_data_tnsr = self.ctx.in_list[0]
        self.cos_tnsr = self.ctx.in_list[1]
        self.sin_tnsr = self.ctx.in_list[2]
        self.position_id_tnsr = self.ctx.in_list[3]
        self.out_data_tnsr = self.ctx.out_list[0]
        self.ele_bytes = self.in_data_tnsr.ele_bytes
        self.store_mode = 'q'
    
    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num
        
        load_tensors, vars_ = self._make_batch_gather_tensors(tmp_space_l, core_num)
        
        self.block.set_load(load_tensors, vars_)
        
        # 计算tensors - 复用rope_compute_fused
        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]
        
        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            [tmp_space_l[6]],
        )
        self.block.set_compute(compute_tensors, vars_)
        
        # 存储tensors
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        K_ = rope_compute.shape[-2]
        M_core = rope_compute.shape[-3]
        K2 = 2
        K8 = 8
        ele_bytes = rope_compute.ele_bytes
        
        trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[1, M_core, K_, 8],
            strides=trans_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_4(
            [dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr], 
            [tmp_space_l[7]],
            self.store_mode, 
            core_num
        )
        self.block.set_store(store_tensors, vars_)
        
        return self.block

    
    def _make_batch_gather_tensors(self, tmp_space_l, core_num):     
        in_data_tnsr = self.in_data_tnsr
        cos_tnsr = self.cos_tnsr
        sin_tnsr = self.sin_tnsr
        valid_tnsr = self.position_id_tnsr
        
        K_pad = cos_tnsr.shape[2]  # 8 (K对齐到8)
        K_ = in_data_tnsr.shape[1]  # 1 or 2
        M = in_data_tnsr.shape[2]  # 1024
        K8 = cos_tnsr.shape[-1]  # 8
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes
        M_core = M // core_num  # 256 per core
        
        # ==================== X tensor配置 ====================
        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        
        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.ts_gen.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],
            strides=None,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )
        
        # ==================== Position ID tensor配置 ====================
        ids_1tile_tcm = SHTensor(
            SHType.uint32,
            valid_tnsr.addr,
            BufferType.TCM,
            (M,),
            None,
            'ids_1tile_tcm',
            tcm_region=valid_tnsr.tcm_region,
            addr_generator=None,
        )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )
        
        # ==================== COS/SIN tensor配置 ====================
        # - 每批gather 256个position（batch_size固定为256）	
        # - K_=1时：M_core=256, batch_size=256，每批写入一个core	
        # - K_=2时：M_core=128, batch_size=256，每批分布到2个core	
        # 	
        # K_=1数据布局（limit=1024）：	
        # - batch 0 (pos 0-255) → core 0	
        # - batch 1 (pos 256-511) → core 1	
        # - batch 2 (pos 512-767) → core 2	
        # - batch 3 (pos 768-1023) → core 3	
        #	
        # K_=2数据布局（limit=512）：	
        # - batch 0 (pos 0-255) → core 0 (pos 0-127) + core 1 (pos 128-255)	
        # - batch 1 (pos 256-511) → core 2 (pos 256-383) + core 3 (pos 384-511)
        batch_size = 256  # 每批gather 256个position（固定）
        
        if K_ == 1:
            # K_=1: M_core=256, batch_size=256，每批写入一个core	
            # dst_len0 = 256, dst_len1 = 1
            gather_strides_cs = [
                [batch_size * K_pad * K8 * ele_bytes // L2.DMA_UNITS, 1, 1, 1],
                [1, 0, 0, 0],
            ]
        else:
            # K_=2: M_core=128, batch_size=256，每批分布到2个core	
            # dst_len0 = 128 (M_core), dst_len1 = 2 (batch_size/M_core)	
            # dst_str1 = CORE_STRIDE
            cores_per_batch = batch_size // M_core  # 2
            gather_strides_cs = [
                [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, cores_per_batch, 1, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
            ]
        
        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=cos_tnsr.addr,
        )
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[4].addr,
            loc=tmp_space_l[4].loc,
            shape=[1, batch_size, K_pad * K8],
            strides=gather_strides_cs,
        )
        cos_1core = cos_tnsr.clone(
            name=TN.Rope.cos_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
        )
        
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[5].addr,
            loc=tmp_space_l[5].loc,
            shape=[1, batch_size, K_pad * K8],
            strides=gather_strides_cs,
        )
        sin_1core = sin_tnsr.clone(
            name=TN.Rope.sin_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
        )
        
        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            'x_1core_trans': x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'ids_1tile_tcm': ids_1tile_tcm,
            ids_1core.name: ids_1core,
            'cos_tnsr': cos_tnsr,
        }
        vars_ = []
        
        return load_tensors, vars_


class RopeAlignOptimizedTensors(TensorManager):
    """
    L2地址分配（双缓冲）：
    - tmp_space_l[0]: x_4core (输入数据)
    - tmp_space_l[1]: x_1core (DLT转置后的输入)
    - tmp_space_l[2]: cos_4core (gather后的cos)
    - tmp_space_l[3]: sin_4core (gather后的sin)
    - tmp_space_l[4]: rope_output_buf0 (rope计算输出缓冲区0 i%2 = 0)
    - tmp_space_l[5]: rope_output_buf1 (rope计算输出缓冲区1 i%2 = 1)
    - tmp_space_l[6]: dlt_trans_out (DLT转置输出)
    """
    
    def __init__(self, ctx):
        super().__init__(ctx)
        self.in_data_tnsr = self.ctx.in_list[0]
        self.cos_tnsr = self.ctx.in_list[1]
        self.sin_tnsr = self.ctx.in_list[2]
        self.position_id_tnsr = self.ctx.in_list[3]
        self.out_data_tnsr = self.ctx.out_list[0]
        self.ele_bytes = self.in_data_tnsr.ele_bytes
    
    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num
        
        # 生成load tensors
        load_tensors, vars_ = self._make_load_tensors(tmp_space_l, core_num)
        self.block.set_load(load_tensors, vars_)
        
        # 生成compute tensors
        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]
        
        compute_tensors, vars_ = self._make_rope_compute_fused_tensors(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l[4],  # buf0:tmp_space_l[4], buf1:tmp_space_l[5] 相邻group，根据循环loop动态获取dst基地址
        )
        self.block.set_compute(compute_tensors, vars_)
        
        # 生成store tensors（双缓冲）
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        K_ = rope_compute.shape[-2]
        M_core = rope_compute.shape[-3]
        K2 = 2
        K8 = 8
        ele_bytes = rope_compute.ele_bytes
        
        trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        # 与rope_compute dst地址相反
        pre_addr = (self.ctx.loops_i - 1) % 2 * L2.L2_GROUP_SIZE + tmp_space_l[4].addr
        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            addr=pre_addr,
            shape=[1, M_core, K_, 8],
            strides=trans_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_4(
            [dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr], 
            [tmp_space_l[7]],
            'q', 
            core_num
        )
        self.block.set_store(store_tensors, vars_)
        
        return self.block

    
    def _make_load_tensors(self, tmp_space_l, core_num):
        in_data_tnsr = self.in_data_tnsr
        cos_tnsr = self.cos_tnsr
        sin_tnsr = self.sin_tnsr
        valid_tnsr = self.position_id_tnsr
        
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        K8 = cos_tnsr.shape[-1]  # 8
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes
        M_core = M // core_num
        
        # ==================== X tensor配置 ====================
        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        
        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.ts_gen.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],
            strides=None,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )
        
        # ==================== Position ID tensor配置 ====================
        offset = self.ctx.loops_i * self.ctx.tile * 4
        ids_1tile_tcm = SHTensor(
            SHType.uint32,
            valid_tnsr.addr + offset,
            BufferType.TCM,
            (M,),
            None,
            'ids_1tile_tcm',
            tcm_region=valid_tnsr.tcm_region,
            addr_generator=None,
        )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )
        
        # ==================== COS/SIN tensor配置 ====================
        gather_strides_cs = [
            [M_core * K_ * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]
        
        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=cos_tnsr.addr,
        )
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            shape=[1, M, K_ * K8],
            strides=gather_strides_cs,
        )
        cos_1core = cos_4core.clone(
            name=TN.Rope.cos_1core,
            strides=None,
        )
        
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            shape=[1, M, K_ * K8],
            strides=gather_strides_cs,
        )
        sin_1core = sin_4core.clone(
            name=TN.Rope.sin_1core,
            strides=None,
        )
        
        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            'x_1core_trans': x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'ids_1tile_tcm': ids_1tile_tcm,
            ids_1core.name: ids_1core,
            'cos_tnsr': cos_tnsr,
        }
        vars_ = []
        
        return load_tensors, vars_
    
    def _make_rope_compute_fused_tensors(self, tensor_list, base_l2_group):
        x_1core, cos_1core, sin_1core = tensor_list
        addr = self.ctx.loops_i % 2 * L2.L2_GROUP_SIZE + base_l2_group.addr
        rope_compute = x_1core.clone(
            name=TN.Rope.rope_compute,
            addr=addr,
            loc=base_l2_group.loc,
            strides=None,
        )

        compute_tensors = {
            x_1core.name: x_1core,
            cos_1core.name: cos_1core,
            sin_1core.name: sin_1core,
            rope_compute.name: rope_compute,
        }
        vars = []
        return compute_tensors, vars
