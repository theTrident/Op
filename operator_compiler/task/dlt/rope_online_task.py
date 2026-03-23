from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, Var, SHType
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, RopeOnlineTiler, RopeOnlineKernels, RopeOnlineBarriers


class RopeOnlineTask(DLTTask):
    """ROPE Online算子

    与标准ROPE算子的区别：
        1. cos/sin 在线生成 M维度与input_tensor匹配，数据已按序排列
        2. 不需要position_id，直接加载cos/sin数据，使用直接RDMA Load加载cos/sin，不使用RDMA Gather

    输入：
        [0] input_tensor: (tile_num, K_pie, M, 16) - Query或Key张量
        [1] cos: (tile_num, M, K_pie_pad, 8) - 预计算的余弦值，M维度与input匹配
            K_pie_pad维度是K_pie的8倍向上对齐，保证cos/sin数据 >= 128B
            例如：K_pie=1时K_pie_pad=8，K_pie=2时K_pie_pad=8，K_pie=8时K_pie_pad=8
        [2] sin: (tile_num, M, K_pie_pad, 8) - 预计算的正弦值（同上）
        M是动态维度，标识seq_len

    输出：
        [0] output_tensor: (tile_num, K_pie, M, 16) - ROPE后的数据
        
    使用场景：
        适用于cos/sin已经按照输入序列顺序预先排列好的情况，无需通过position_id索引。
        1. 动态生成cos/sin的场景
        2. Prefill/Decode/Chunk Prefill/PD融合
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.Rope
        self.init_context()

    def compute(self):
        self.ctx.loops_i = Var("i", dtype=SHType.int32)
        K_ = self.tensor_in_list[0].shape[1]
        K_pad = self.tensor_in_list[1].shape[2]  # cos/sin的K_pie_pad维度
        self.ctx.K_pad = K_pad

        # M7: K_ % 8 == 0（K_已对齐到8），无需DLT slice
        # M8: K_ % 8 != 0（K_未对齐到8），需要DLT slice从K_pad中提取K_
        if K_ % 8 == 0:
            self.ctx.rope_mode = 'M7'
        else:
            self.ctx.past_valid_len = 0  # 复用rope_load_17的past_valid_len
            self.ctx.rope_mode = 'M8'

        # 计算tiling limit
        if K_ <= 64:
            limit = (64 * 16) // K_
            limit = limit // 16 * 16
        else:
            limit = 16

        # 使用基类的prefill_pipeline
        job = self.prefill_pipeline(limit, RopeOnlineTiler, RopeOnlineKernels, RopeOnlineBarriers)
        return job

    def lower(self):
        self.ctx.tmp_space_l = BufManager().alloc_space_seq(8)
        job = SHJob()

        if self.vars_address:
            vars_list = self.search_vars()
            self.ctx.var_dict = job.loading_variable(vars_list, self.vars_address)

        lid = Var("lid", SHType.int32)

        if 'single_tile' in self.attrs:
            if 'execute_tile_id' in self.attrs:
                tile_id = self.attrs['execute_tile_id']
            else:
                tile_id = 0

            with job._if(lid == tile_id):
                job._job(self.compute())

            if self.sbarrier is not None:
                with job._else():
                    job.scalar_set(self.sbarrier)
        else:
            job._job(self.compute())

        return job
