from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, Var, SHType, L2
from AGOPS.utility import KernelName as KN
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, RopeTiler, RopeKernels, RopeBarriers
from AGOPS.operator_compiler.task.dlt.schedule import RopeOptimizedTiler, RopeOptimizedBarriers, RopeOptimizedKernels
from AGOPS.operator_compiler.task.dlt.schedule import RopeAlignOptimizedKernels, RopeAlignOptimizedBarriers


class RopeTask(DLTTask):
    """ROPE算子

    支持Query和Key的ROPE位置编码计算，使用position_id进行cos/sin索引。

    输入：
        [0] input_tensor: (tile_num, K_pie, M, 16) - Query或Key张量
        [1] cos_cache: (tile_num, MAX, K_pie_pad, 8) - 预计算的余弦值表
        [2] sin_cache: (tile_num, MAX, K_pie_pad, 8) - 预计算的正弦值表
        [3] position_id: (tile_num, M) - 每个token的位置索引

    输出：
        [0] output_tensor: (tile_num, K_pie, M, 16) - ROPE后的数据
        
    模式说明：
        M7: K_为8对齐，无需DLT slice
        M8: K_=1或2，需要DLT slice从K_pad中提取K_
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.Rope
        self.init_context()
        # 模式配置映射表
        self.mode_config = {
            'M7': {
                'tiler': RopeTiler,
                'kernels': RopeAlignOptimizedKernels,
                'barriers': RopeAlignOptimizedBarriers,
            },
            'M8': {
                'tiler': RopeOptimizedTiler,
                'kernels': RopeOptimizedKernels,
                'barriers': RopeOptimizedBarriers,
            },
        }

    def compute(self):
        self.ctx.loops_i = Var("i", dtype=SHType.int32)
        K_ = self.tensor_in_list[0].shape[1]
        self.ctx.K_pad = self.tensor_in_list[1].shape[2]

        if K_ % 8 == 0:
            self.ctx.rope_mode = 'M7'
        elif K_ in (1, 2, 4):
            self.ctx.rope_mode = 'M8'
        else:
            assert False, "only support K_ = 1, 2, 4 or align(8)"

        # 计算tile大小
        if K_ <= 64:
            limit = (64 * 16) // K_
            limit = limit // 16 * 16
        else:
            limit = 16

        return self.rope_pipeline_double_buffer(limit)

    def rope_pipeline_double_buffer(self, limit):
        """双缓冲流水线主入口"""
        job = SHJob()
        
        ctx_loops, ctx_rest, addr_gens = self._gen_tiler(limit)
        prologue, loop_body, epilogue, sync_kernel, loops_vars = self._gen_double_buffer_blocks(ctx_loops)
        rest_kblock, rest_vars = self._gen_rest_block(ctx_rest)

        job._job(self._gen_loops_job(
            [prologue, loop_body, epilogue], sync_kernel, loops_vars, addr_gens, limit
        ))
        job._job(self._gen_rest_job(rest_kblock, rest_vars, limit))

        return job

    def _get_mode_config(self):
        """获取当前模式的配置"""
        return self.mode_config[self.ctx.rope_mode]

    def _gen_tiler(self, limit):
        """生成tiler配置"""
        config = self._get_mode_config()
        ctx_loops, ctx_rest, addr_gens = config['tiler'](self.ctx).make_tensors(limit)
        ctx_rest.loops_i = ctx_loops.loops - 1
        return ctx_loops, ctx_rest, addr_gens

    def _gen_double_buffer_blocks(self, ctx_loops):
        """生成双缓冲流水线的三个阶段kernels"""
        config = self._get_mode_config()
        kernels_cls = config['kernels']
        barriers_cls = config['barriers']

        # 生成kernels
        prologue, loop_body, epilogue, vars_loops = kernels_cls(ctx_loops).make_loop_double_buffer()

        # 配置barriers（barriers类内部自动检测gather_batches）
        prologue = barriers_cls(prologue).make_prologue_barriers(self.sbarrier, self.wbarrier)
        loop_body = barriers_cls(loop_body).make_loop_body_barriers(self.sbarrier, self.wbarrier)
        epilogue = barriers_cls(epilogue).make_epilogue_barriers(self.sbarrier, self.wbarrier)
        sync_kernel = barriers_cls(epilogue).set_sync(self.sbarrier, self.wbarrier)

        return prologue, loop_body, epilogue, sync_kernel, vars_loops

    def _gen_rest_block(self, ctx_rest):
        """生成尾块kernels"""
        config = self._get_mode_config()
        kernels_cls = config['kernels']
        barriers_cls = config['barriers']

        kblock_rest, vars_rest = kernels_cls(ctx_rest).make_rest()

        if self.ctx.rope_mode == 'M7':
            kblock_rest = RopeBarriers(kblock_rest, None).make()
            if kblock_rest.kernels:
                kernel_keys = list(kblock_rest.kernels.keys())
                kblock_rest.kernels[kernel_keys[-1]].sbarrier.extend(self.sbarrier)
                kblock_rest.kernels[kernel_keys[0]].wbarrier.extend(self.sbarrier)
        else:
            kblock_rest = barriers_cls(kblock_rest).make_rest_batch_gather_barriers(self.sbarrier, self.wbarrier)

        return kblock_rest, vars_rest

    def _gen_loops_job(self, db_blocks, sync_kernel, loops_vars, addr_gens, tile):
        """生成主循环job"""
        job = SHJob()
        prologue, loop_body, epilogue = db_blocks
        M = self.tensor_in_list[0].shape[2]

        # 设置同步
        if sync_kernel is not None:
            if self.sbarrier:
                job.scalar_set(self.sbarrier)
            if self.wbarrier:
                job.scalar_wait(False, self.wbarrier)

        # 设置地址生成器
        for gen in filter(None, addr_gens):
            job.set_addr_generator(gen)

        loops = job._var_init('loops', SHType.int32, M // tile)
        loops_i = Var(self.ctx.i_label, dtype=SHType.int32)

        # Prologue
        with job._if(loops > 0):
            job._var_init(loops_i.label, SHType.int32, 0)
            job._job(self._exec_kblock(prologue))

        # Loop Body
        with job._for(loops_i, 1, loops_i < loops, 1):
            job._job(self._exec_kblock(loop_body))

        # Epilogue
        with job._if(loops > 0):
            job._var_init(loops_i.label, SHType.int32, loops)
            job._job(self._exec_kblock(epilogue))

        return job

    def _gen_rest_job(self, rest_kblock, rest_vars, tile):
        """生成尾块job"""
        job = SHJob()
        M = self.tensor_in_list[0].shape[2]
        rest = job._var_init('rest', SHType.int32, M % tile)

        with job._if(rest != 0):
            if self.ctx.rope_mode == 'M8':
                job._job(self._gen_gather_loop_job(rest_kblock))
            else:
                job._job(self._exec_kblock(rest_kblock))

        return job

    def _exec_kblock(self, kblock):
        """执行kernel block中的所有kernels"""
        job = SHJob()
        for kernel in kblock.kernels.values():
            job._fn(kernel)
        return job

    def _gen_gather_loop_job(self, rest_block):
        """生成M8模式尾块的gather循环job"""
        job = SHJob()
        core_num = self.ctx.core_num

        # 分类kernels
        load_x = {k: v for k, v in rest_block.kernels.items() if k in (KN.Rope.rdma_x, KN.Rope.dlt_x)}
        gather_0 = {}
        dlt_cs = {}
        compute_store = {}

        for key, kernel in rest_block.kernels.items():
            if key == f"{KN.Embed.rdma_ids}_0":
                gather_0['rdma_ids'] = kernel
            elif key == f"{KN.Rope.rdma_cos}_0":
                gather_0['rdma_cos'] = kernel
            elif key == f"{KN.Rope.rdma_sin}_0":
                gather_0['rdma_sin'] = kernel
            elif key in (KN.Rope.dlt_cos, KN.Rope.dlt_sin):
                dlt_cs[key] = kernel
            elif not any(key.startswith(f"{p}_") for p in (KN.Embed.rdma_ids, KN.Rope.rdma_cos, KN.Rope.rdma_sin)):
                if key not in load_x:
                    compute_store[key] = kernel

        # 1. 加载x数据
        for key in (KN.Rope.rdma_x, KN.Rope.dlt_x):
            if key in load_x:
                job._fn(load_x[key])

        # 2. 初始化barrier并执行gather循环
        job.scalar_set([15])
        gather_j = Var('gather_j', dtype=SHType.int32)
        with job._for(gather_j, 0, gather_j < core_num, 1):
            for key in ('rdma_ids', 'rdma_cos', 'rdma_sin'):
                if key in gather_0:
                    job._fn(gather_0[key])

        # 3. DLT cos/sin
        for key in (KN.Rope.dlt_cos, KN.Rope.dlt_sin):
            if key in dlt_cs:
                job._fn(dlt_cs[key])

        # 4. 计算和存储
        for kernel in compute_store.values():
            job._fn(kernel)

        return job

    # 保留优化前流程代码
    def rope_pipeline(self, limit, tiler, kernel_generator, barrier_allocation):
        M = self.tensor_in_list[0].shape[2]
        ctx_loops, ctx_rest, addr_gens = tiler(self.ctx).make_tensors(limit)
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, kernel_generator, barrier_allocation)
        ctx_rest.loops_i = ctx_loops.loops - 1
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, kernel_generator, barrier_allocation)
        loops_kblock, rest_block, sync_kernel = barrier_allocation(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        pipeline_job = self.gen_jobs(
            self.gen_job, [loops_kblock, rest_block], [vars_loops, vars_rest],
            addr_gens, M, limit, sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def lower(self):
        self.ctx.tmp_space_l = BufManager().alloc_space_seq(8)
        job = SHJob()

        if self.vars_address:
            vars_list = self.search_vars()
            self.ctx.var_dict = job.loading_variable(vars_list, self.vars_address)

        lid = Var("lid", SHType.int32)

        if 'single_tile' in self.attrs:
            tile_id = self.attrs.get('execute_tile_id', 0)
            with job._if(lid == tile_id):
                job._job(self.compute())
            if self.sbarrier is not None:
                with job._else():
                    job.scalar_set(self.sbarrier)
        else:
            job._job(self.compute())

        return job
