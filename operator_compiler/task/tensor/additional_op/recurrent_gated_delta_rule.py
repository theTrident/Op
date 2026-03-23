import copy
from typing import List
from AGOPS.operator_compiler.base import SHTask, SHKernel
from AGOPS.operator_compiler.task.vector import L2NormTask
from AGOPS.utility import (
    SHTensor,
    SHTileTensor,
    SHBufferTensor,
    L2,
    AddrGenerator,
    SHJob,
    SHType,
    Var,
    EngineName,
    Expr,
    ParallelDataMap,
    BufferType,
)
from AGOPS.operator_compiler.kernel import (
    KlRDMA,
    MulsKernel,
    ReduceSumKernel,
    SubKernel,
    MulKernel,
    KlWDMA,
    AddKernel,
    ExpKernel,
    VSVKernel,
    VVVKernel,
    KlDLT,
)


class RecurrentGateDeltaRuleTask(SHTask):
    def __init__(
        self,
        name,
        tensor_in_list,
        tensor_out_list,
        attrs,
        sbarrier,
        wbarrier,
        vars_address=None,
    ):
        """
        RecurrentGateDeltaRule 算子初始化函数

        实现 Gated Delta Rule 的递归计算，核心公式：
            S_t = g_t * S_{t-1} + k_t ⊗ (v_t - k_t^T @ S_{t-1}) * β_t
            o_t = q_t^T @ S_t

        其中：
            - S_t: 递归状态矩阵 [k_dim, v_dim]
            - g_t: 门控衰减因子，控制历史信息保留程度
            - β_t: 更新强度，控制新信息写入程度
            - k_t^T @ S_{t-1}: 用 key 从状态中检索的预测值
            - v_t - k_t^T @ S_{t-1}: Delta（预测误差），只更新"新"信息

        Args:
            name: 算子名称

            tensor_in_list: 输入张量列表，包含以下张量：
                - query:  查询向量 [batch, heads, seq_len, k_dim] -> [tile(heads), k_dim_, batch * seq_len, 16]
                - key:    键向量   [batch, heads, seq_len, k_dim] -> [tile(heads), k_dim_, batch * seq_len, 16]
                - value:  值向量   [batch, heads, seq_len, v_dim] -> [tile(heads), v_dim_, batch * seq_len, 16]
                - g:      门控衰减因子 [batch, heads, seq_len] -> [tile(heads), batch * seq_len]，exp(g) 为实际衰减值
                - beta:   更新强度 [batch, heads, seq_len] -> [tile(heads), batch * seq_len
                - initial_state: 初始递归状态 [batch, heads, k_dim, v_dim] -> [tile(heads), batch * seq_len(global_state_num), k_dim_, v_dim, k16]（可选）

            tensor_out_list: 输出张量列表，包含以下张量：
                - output: 注意力输出 [batch, heads, seq_len, v_dim] -> [tile(heads), v_dim_, batch * seq_len, 16]
                - final_state: 最终递归状态 [batch, heads, k_dim, v_dim] -> [tile(heads), batch * seq_len(global_state_num), k_dim_, v_dim, 16]（可选）

            attrs: 算子属性字典，可包含：
                - output_final_state: bool, 是否输出最终状态
                - use_qk_l2norm: bool, 是否对 Q/K 做 L2 归一化
                - scale: float, 缩放因子，默认 1/sqrt(k_dim)

            sbarrier: 同步屏障 (start barrier)
            wbarrier: 等待屏障 (wait barrier)
            vars_address: 变量地址映射，默认为 None
        """
        super().__init__(
            name,
            tensor_in_list,
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address,
        )
        self.params_check()
        self.preprocess()

    def preprocess(self):
        ## reduce_tile_map
        self.single_tile_in_list: List[SHTileTensor] = []
        for ten in self.tensor_in_list:
            self.single_tile_in_list.append(ten.reduce_tile(inplace=False))
        self.single_tile_out_list: List[SHTileTensor] = []
        for ten in self.tensor_out_list:
            self.single_tile_out_list.append(ten.reduce_tile(inplace=False))

    def params_check(self):
        assert (
            self.tensor_in_list[0].dtype
            == self.tensor_in_list[1].dtype
            == self.tensor_in_list[2].dtype
        ), "q, k, v dtype need to same"
        assert self.tensor_in_list[3].dtype == self.tensor_in_list[4].dtype, (
            "g, beta dtype need to same"
        )

    def _build_load_kernel(
        self,
        clipped_tensor: SHTileTensor,
        addr_generator: AddrGenerator,
        buffer_addr: int,
        is_first: bool = True,
        name: str = "load",
    ):
        """
        构建 load tensor kernel (RDMA)

        Args:
            clipped_tensor: 已 clip 的 SHTileTensor
            addr_generator: 地址生成器
            buffer_addr: buffer 地址
            is_first: 是否是第一个使用该 addr_generator 的 kernel
            name: kernel 名称

        Returns:
            tuple: (buffer_tensor, load_kernel)
        """
        if is_first:
            clipped_tensor.addr_generator = addr_generator
        else:
            clipped_addr_gen = copy.deepcopy(addr_generator)
            clipped_addr_gen.is_first = 0
            clipped_tensor.addr_generator = clipped_addr_gen

        clipped_tensor.to_engine_strides(L2.DMA_UNITS)

        buffer_tensor = SHBufferTensor.from_shtensor(clipped_tensor, BufferType.L2)
        buffer_tensor.addr = buffer_addr
        buffer_tensor.strides = None
        # buffer_tensor.to_core_strides(1, L2.CORE_NUM, L2.DMA_UNITS)

        load_kernel = KlRDMA(name=name)
        load_kernel.construct([clipped_tensor], [buffer_tensor])

        return buffer_tensor, load_kernel

    def _build_store_kernel(
        self,
        clipped_tensor: SHTileTensor,
        addr_generator: AddrGenerator,
        buffer_addr: int,
        is_first: bool = True,
        name: str = "store",
    ):
        """
        构建 store tensor kernel (WDMA)

        Args:
            clipped_tensor: 已 clip 的 SHTileTensor (目标 DDR 地址)
            addr_generator: 地址生成器
            buffer_addr: buffer 地址
            is_first: 是否是第一个使用该 addr_generator 的 kernel
            name: kernel 名称

        Returns:
            tuple: (buffer_tensor, store_kernel)
        """
        if is_first:
            clipped_tensor.addr_generator = addr_generator
        else:
            clipped_addr_gen = copy.deepcopy(addr_generator)
            clipped_addr_gen.is_first = 0
            clipped_tensor.addr_generator = clipped_addr_gen

        clipped_tensor.to_engine_strides(L2.DMA_UNITS)

        buffer_tensor = SHBufferTensor.from_shtensor(clipped_tensor, BufferType.L2)
        buffer_tensor.addr = buffer_addr
        buffer_tensor.strides = None

        store_kernel = KlWDMA(name=name)
        store_kernel.construct([buffer_tensor], [clipped_tensor])

        return buffer_tensor, store_kernel

    def _process_chunk(
        self,
        job: SHJob,
        i: Var,
        chunk_size: int,
        buffer_m_len: int,
        q_k_v_addr_generator: AddrGenerator,
        g_b_addr_generator: AddrGenerator,
        out_addr_generator: AddrGenerator,
    ) -> None:
        """
        处理一个数据块（chunk）的完整流程：
        1. 从 DDR 加载 Q, K, V, g, beta 到 L2
        2. 对 Q 进行缩放
        3. 计算 exp(g)
        4. 转换 beta 类型
        5. 调用 per_token_compute 进行逐 token 计算
        6. 存储输出

        Args:
            job: SHJob 实例
            i: 循环变量（当前块索引）
            chunk_size: 当前块的实际大小（完整块为 buffer_m_len，余数块可能更小）
            buffer_m_len: 固定的 buffer 长度（16），用于地址计算
            q_k_v_addr_generator: Q/K/V 的地址生成器
            g_b_addr_generator: g/beta 的地址生成器
            out_addr_generator: 输出的地址生成器
        """
        k16 = self.single_tile_in_list[0].shape[2]

        # 1. 从 DDR 加载 Q, K, V, g, beta 到 L2
        q_ten = self.single_tile_in_list[0].clip(
            axis=1, start=0, end=chunk_size, inplace=False
        )
        q_buffer_ten, load_q_kernel = self._build_load_kernel(
            q_ten,
            q_k_v_addr_generator,
            buffer_addr=6 * L2.L2_GROUP_SIZE,
            is_first=True,
            name="load_q",
        )
        load_q_kernel.set_wbarrier([3])
        job._fn(load_q_kernel)

        k_ten = self.single_tile_in_list[1].clip(
            axis=1, start=0, end=chunk_size, inplace=False
        )
        k_buffer_ten, load_k_kernel = self._build_load_kernel(
            k_ten,
            q_k_v_addr_generator,
            buffer_addr=L2.L2_GROUP_SIZE,
            is_first=False,
            name="load_k",
        )
        job._fn(load_k_kernel)

        v_ten = self.single_tile_in_list[2].clip(
            axis=1, start=0, end=chunk_size, inplace=False
        )
        v_buffer_ten, load_v_kernel = self._build_load_kernel(
            v_ten,
            q_k_v_addr_generator,
            buffer_addr=2 * L2.L2_GROUP_SIZE,
            is_first=False,
            name="load_v",
        )
        # load_v_kernel.set_sbarrier([1])
        job._fn(load_v_kernel)

        g_ten = self.single_tile_in_list[3].clip(
            axis=0, start=0, end=chunk_size, inplace=False
        )
        g_buffer_ten, load_g_kernel = self._build_load_kernel(
            g_ten,
            g_b_addr_generator,
            buffer_addr=4 * L2.L2_GROUP_SIZE,
            is_first=True,
            name="load_g",
        )
        job._fn(load_g_kernel)

        beta_ten = self.single_tile_in_list[4].clip(
            axis=0, start=0, end=chunk_size, inplace=False
        )
        beta_buffer_ten, load_beta_kernel = self._build_load_kernel(
            beta_ten,
            g_b_addr_generator,
            buffer_addr=5 * L2.L2_GROUP_SIZE,
            is_first=False,
            name="load_beta",
        )
        load_beta_kernel.set_sbarrier([0])
        job._fn(load_beta_kernel)

        q_scale_buffer_ten = q_buffer_ten.clone(
            name=q_buffer_ten.name + "_scale",
            addr=0,
        )
        scale_tensor = SHTensor(
            name="scale",
            dtype=SHType.fp32,
            shape=[1],
            strides=[1],
            location=BufferType.TCM,
            addr=None,
            scalar=self.attrs["scale"],
        )
        scale_q_kernel = VSVKernel(name="scale_q")
        scale_q_kernel.construct(
            [q_buffer_ten, scale_tensor],
            [q_scale_buffer_ten],
            {"vsv_op": "Muls"},
        )
        scale_q_kernel.set_wbarrier([0])
        job._fn(scale_q_kernel)

        g_exp_buffer_ten = g_buffer_ten.clone(
            addr=3 * L2.L2_GROUP_SIZE,
            dtype=SHType.fp32,
            addr_generator=None,
        )
        tmp_ten = SHTensor(
            name="tmp",
            dtype=self.tensor_in_list[3].dtype,
            shape=[1],
            strides=[1],
            location=BufferType.TCM,
            addr=None,
            scalar=0.0,
        )
        exp_g_kernel = ExpKernel(name="exp_g")
        exp_g_kernel.construct(
            [g_buffer_ten, tmp_ten],
            [g_exp_buffer_ten],
            {"vsv_op": "Bypass", "scalar": 0.0},
        )
        # exp_g_kernel.set_wbarrier([0])
        # exp_g_kernel.set_sbarrier([1])
        job._fn(exp_g_kernel)

        beta_cast_buffer_ten = beta_buffer_ten.clone(
            addr=3 * L2.L2_GROUP_SIZE + L2.L2_GROUP_SIZE // 2,
            dtype=SHType.fp32,
            addr_generator=None,
        )
        cast_beta_kernel = VSVKernel(name="cast_beta")
        cast_beta_kernel.construct(
            [beta_buffer_ten, tmp_ten],
            [beta_cast_buffer_ten],
            {"vsv_op": "Bypass", "scalar": 0.0},
        )
        cast_beta_kernel.set_sbarrier([1])
        job._fn(cast_beta_kernel)

        out_ten = self.single_tile_out_list[0].clip(
            axis=1, start=0, end=chunk_size, inplace=False
        )
        out_buffer_ten, store_out_kernel = self._build_store_kernel(
            out_ten,
            out_addr_generator,
            buffer_addr=4 * L2.L2_GROUP_SIZE,
            is_first=True,
            name="store_out",
        )
        job._job(
            self.per_token_compute(
                [
                    q_scale_buffer_ten,
                    k_buffer_ten,
                    v_buffer_ten,
                    g_exp_buffer_ten,
                    beta_cast_buffer_ten,
                ],
                [out_buffer_ten],
                i,
                buffer_m_len,
            )
        )
        store_out_kernel.set_wbarrier([1])
        store_out_kernel.set_sbarrier([3])
        job._fn(store_out_kernel)

    def lower(self):
        k_dim_, m, k16 = self.single_tile_in_list[0].shape
        ele_bytes = 0
        for ten in [*self.single_tile_in_list, *self.single_tile_out_list]:
            ele_bytes = max(ele_bytes, ten.ele_bytes)
        buffer_m_len = L2.L2_GROUP_SIZE // (k_dim_ * k16 * ele_bytes)
        buffer_m_len = buffer_m_len // k16 * k16
        q_k_v_addr_generator = AddrGenerator(
            EngineName.rdma,
            0,
            0,
            1,
            length=[3, 65535],
            stride=[0, buffer_m_len * k16 * self.single_tile_in_list[0].ele_bytes],
        )
        g_b_addr_generator = AddrGenerator(
            EngineName.rdma,
            1,
            0,
            1,
            length=[2, 65535],
            stride=[0, buffer_m_len * self.single_tile_in_list[3].ele_bytes],
        )
        out_addr_generator = AddrGenerator(
            EngineName.wdma,
            0,
            0,
            1,
            length=[65535],
            stride=[buffer_m_len * k16 * self.single_tile_out_list[0].ele_bytes],
        )
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        use_qk_l2norm = self.attrs.get("use_qk_l2norm", False)
        if use_qk_l2norm:
            job.scalar_set([15])
            q_l2_task = L2NormTask(
                name="l2norm_q",
                tensor_in_list=[self.tensor_in_list[0],],
                tensor_out_list=[self.tensor_in_list[0].clone()],
                attrs={"eps": 1e-6},
                sbarrier=[15],
                wbarrier=[15],
                vars_address=self.vars_address,
            )
            job._job(q_l2_task.lower())
            # 清除 vars_info，避免与 k_l2_task 的深拷贝 Var 对象冲突
            # 最终会通过下方的 search_vars() + loading_variable() 用原始 tensor 中的正确 Var 对象填充
            job.vars_info = None
            k_l2_task = L2NormTask(
                name="l2norm_k",
                tensor_in_list=[self.tensor_in_list[1],],
                tensor_out_list=[self.tensor_in_list[1].clone()],
                attrs={"eps": 1e-6},
                sbarrier=[15],
                wbarrier=[15],
                vars_address=self.vars_address,
            )
            job._job(k_l2_task.lower())
            job.scalar_wait(False, [15])
        job.scalar_set([3])
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(q_k_v_addr_generator)
        job.set_addr_generator(g_b_addr_generator)
        job.set_addr_generator(out_addr_generator)
        i = Var("i", SHType.int32)

        # 主循环：处理完整的块
        with job._for(i, 0, i < m // buffer_m_len, 1):
            self._process_chunk(
                job,
                i,
                buffer_m_len,
                buffer_m_len,
                q_k_v_addr_generator,
                g_b_addr_generator,
                out_addr_generator,
            )

        # 处理余数块
        remainder = m % buffer_m_len
        with job._if(remainder > 0):
            # 处理最后一个不完整的块
            last_chunk_idx = m // buffer_m_len
            job._var_init(i, SHType.int32, last_chunk_idx)
            self._process_chunk(
                job,
                i,
                remainder,
                buffer_m_len,
                q_k_v_addr_generator,
                g_b_addr_generator,
                out_addr_generator,
            )

        job.scalar_wait(False, [3])
        job.scalar_set(self.sbarrier)
        return job

    def per_token_compute(self, in_list, out_list, i: Var, buffer_m_len: int):
        """
        每 token 计算 S_t 和 o_t 的 kernel 构建函数

        Args:
            in_list: 输入张量列表 [q, k, v, g, beta]
            out_list: 输出张量列表 [output]
            i: 循环变量（当前块索引），从外层传入
            buffer_m_len: 固定的 buffer 长度（16），用于地址计算
        """
        (
            q_buffer_ten,
            k_buffer_ten,
            v_buffer_ten,
            g_buffer_ten,
            beta_buffer_ten,
        ) = in_list
        (output_buffer_ten,) = out_list
        inintial_state = self.single_tile_in_list[5]
        final_state = self.single_tile_out_list[1]
        _, k_dim_, v_dim, k16 = inintial_state.shape
        state_size = v_dim * k_dim_ * k16 * inintial_state.ele_bytes

        # 从输入 tensor shape 读取当前 chunk 的实际大小
        _, chunk_size, _ = q_buffer_ten.shape

        job = SHJob()
        t = Var("t", SHType.int32)

        # 循环使用实际的 chunk_size（当前 chunk 大小）
        with job._for(t, 0, t < chunk_size, 1):
            ## TODO support state cache
            job.scalar_wait(False, [1])
            # 地址计算使用固定的 buffer_m_len
            initial_state_addr = (
                i * buffer_m_len + t
            ) * state_size + inintial_state.addr
            state_ten = inintial_state.clip(axis=0, start=0, end=1, inplace=False)
            state_ten.reshape([k_dim_, v_dim, k16])
            state_ten.addr = initial_state_addr
            state_ten.strides = None
            state_buffer_ten = SHBufferTensor.from_shtensor(state_ten, BufferType.L2)
            state_buffer_ten.addr = 6 * L2.L2_GROUP_SIZE
            state_buffer_ten.strides = None
            load_state_kernel = KlRDMA(name="load_state")
            load_state_kernel.construct([state_ten], [state_buffer_ten])
            # load_state_kernel.set_wbarrier([1])
            load_state_kernel.set_sbarrier([2])
            job._fn(load_state_kernel)

            # last_recurrent_state = last_recurrent_state * g_t
            g_t = Var("g_t", self.tensor_in_list[3].dtype)
            # 从 L2 buffer 加载，只需用 t 索引（chunk 内偏移）
            job._load_scalar_from_l2(g_t, g_buffer_ten.addr + t * 4, 0)
            g_t_ten = SHTensor(
                name="g_t",
                dtype=self.tensor_in_list[3].dtype,
                shape=[1],
                strides=[1],
                location=BufferType.TCM,
                addr=None,
                scalar=g_t,
                # scalar=1.0,
            )
            state_g_buffer_ten = state_buffer_ten.clone(
                name=state_buffer_ten.name + "_g",
                addr=5 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            muls_g_kernel = VSVKernel(name="mul_g")
            muls_g_kernel.construct(
                [state_buffer_ten, g_t_ten], [state_g_buffer_ten], {"vsv_op": "Muls"}
            )
            muls_g_kernel.set_wbarrier([2])
            job._fn(muls_g_kernel)

            #  kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
            k_t_unsqueeze_ten = k_buffer_ten.clip(axis=1, start=0, end=1, inplace=False)
            k_t_expend_ten = k_t_unsqueeze_ten.expend(
                axis=1, times=v_dim, inplace=False
            )
            k_t_expend_ten.to_engine_strides(L2.VECTOR_UNITS)
            k_t_expend_ten.addr = t * k16 * k_buffer_ten.ele_bytes + k_buffer_ten.addr
            state_k_t_buffer_ten = state_buffer_ten.clone(
                name=state_buffer_ten.name + "_k",
                addr=6 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            muls_k_kernel = MulKernel(name="mul_k")
            muls_k_kernel.construct(
                [state_g_buffer_ten, k_t_expend_ten],
                [state_k_t_buffer_ten],
            )
            job._fn(muls_k_kernel)

            state_k_t_trans_buffer_ten = state_k_t_buffer_ten.transpose(
                0, 1, inplace=False
            )
            state_k_t_trans_buffer_ten.to_engine_strides(L2.VECTOR_UNITS)
            state_k_t_trans_buffer_ten.reshape((v_dim, k_dim_ * k16))
            reduce_state_k_t_buffer_ten = state_k_t_buffer_ten.reduce(
                axis=[0, 2],
                inplace=False,
            )
            reduce_state_k_t_buffer_ten.reshape((reduce_state_k_t_buffer_ten.num, 1))
            reduce_state_k_t_buffer_ten.addr = 7 * L2.L2_GROUP_SIZE
            reduce_sum_k_kernel = ReduceSumKernel(name="reduce_sum_k")
            reduce_sum_k_kernel.construct(
                [state_k_t_trans_buffer_ten], [reduce_state_k_t_buffer_ten]
            )
            job._fn(reduce_sum_k_kernel)

            # delta = (v_t - kv_mem) * beta_t
            v_t_unsqueeze_ten = v_buffer_ten.clip(axis=1, start=0, end=1, inplace=False)
            v_t_unsqueeze_ten.to_engine_strides(L2.VECTOR_UNITS)
            v_t_unsqueeze_ten.addr = (
                t * k16 * v_buffer_ten.ele_bytes + v_buffer_ten.addr
            )
            reduce_state_reshape_ten = reduce_state_k_t_buffer_ten.clone(
                name=reduce_state_k_t_buffer_ten.name + "_reshape",
                shape=[v_dim // 16, 1, 16],
            )
            v_t_sub_ten = v_t_unsqueeze_ten.clone(
                name=v_t_unsqueeze_ten.name + "_sub_kv",
                addr=6 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            sub_v_t_kernel = SubKernel(name="sub_v_t")
            sub_v_t_kernel.construct(
                [v_t_unsqueeze_ten, reduce_state_reshape_ten], [v_t_sub_ten]
            )
            job._fn(sub_v_t_kernel)

            beta_t = Var("beta_t", self.tensor_in_list[4].dtype)
            # 从 L2 buffer 加载，只需用 t 索引（chunk 内偏移）
            job._load_scalar_from_l2(beta_t, beta_buffer_ten.addr + t * 4, 0)
            beta_t_ten = SHTensor(
                name="beta_t",
                dtype=self.tensor_in_list[4].dtype,
                shape=[1],
                strides=None,
                location=BufferType.TCM,
                addr=None,
                scalar=beta_t,
                # scalar=1.0,
            )
            delta_t_buffer_ten = v_t_sub_ten.clone(
                name=v_t_sub_ten.name + "_delta",
                addr=7 * L2.L2_GROUP_SIZE,
            )
            muls_delta_kernel = VSVKernel(name="mul_delta_t")
            muls_delta_kernel.construct(
                [v_t_sub_ten, beta_t_ten], [delta_t_buffer_ten], {"vsv_op": "Muls"}
            )
            job._fn(muls_delta_kernel)

            # last_recurrent_state = last_recurrent_state + \
            # k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            delta_unsqueeze_ten = delta_t_buffer_ten.clone(
                name=delta_t_buffer_ten.name + "_unsqueeze",
                shape=[1, v_dim, 1],
            )
            delta_expend_ten = delta_unsqueeze_ten.expend(
                axis=0, times=k_dim_, inplace=False
            )
            delta_expend_ten.to_engine_strides(L2.VECTOR_UNITS)
            k_t_mul_delta_buffer_ten = state_buffer_ten.clone(
                name=state_buffer_ten.name + "_k_delta",
                addr=6 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            k_t_delta_mul_kernel = VVVKernel(name="mul_k_delta")
            # k_t_delta_mul_kernel = MulKernel(name="mul_k_delta")
            k_t_delta_mul_kernel.construct(
                [k_t_expend_ten, delta_expend_ten],
                [k_t_mul_delta_buffer_ten],
                {"vvv_op": "Mul", "broadcast": "m_packed"},
            )
            job._fn(k_t_delta_mul_kernel)

            new_state_buffer_ten = state_buffer_ten.clone(
                name=state_buffer_ten.name + "_new_state",
                addr=7 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            add_state_kernel = AddKernel(name="add_state")
            add_state_kernel.construct(
                [state_g_buffer_ten, k_t_mul_delta_buffer_ten],
                [new_state_buffer_ten],
            )
            job._fn(add_state_kernel)

            ## core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
            q_t_unsqueeze_ten = q_buffer_ten.clip(axis=1, start=0, end=1, inplace=False)
            q_t_expend_ten = q_t_unsqueeze_ten.expend(
                axis=1, times=v_dim, inplace=False
            )
            q_t_expend_ten.to_engine_strides(L2.VECTOR_UNITS)
            q_t_expend_ten.addr = t * k16 * q_buffer_ten.ele_bytes + q_buffer_ten.addr
            state_q_t_buffer_ten = new_state_buffer_ten.clone(
                name=new_state_buffer_ten.name + "_q",
                addr=5 * L2.L2_GROUP_SIZE,
                strides=None,
            )
            mul_kernel = MulKernel(name="mul_q")
            mul_kernel.construct(
                [new_state_buffer_ten, q_t_expend_ten],
                [state_q_t_buffer_ten],
            )
            job._fn(mul_kernel)

            state_q_t_trans_buffer_ten = state_q_t_buffer_ten.transpose(
                0, 1, inplace=False
            )
            state_q_t_trans_buffer_ten.to_engine_strides(L2.VECTOR_UNITS)
            state_q_t_trans_buffer_ten.reshape((v_dim, k_dim_ * k16))
            attn_out_ten = output_buffer_ten.clip(axis=1, start=0, end=1, inplace=False)
            # attn_out_ten.to_engine_strides(L2.VECTOR_UNITS)
            attn_out_ten.addr = t * k16 * attn_out_ten.ele_bytes + attn_out_ten.addr
            attn_out_ten.reshape([v_dim, 1])
            attn_out_buffer_ten = attn_out_ten.clone(
                addr=6 * L2.L2_GROUP_SIZE,
                name=attn_out_ten.name + "_buffer",
                strides=None,
            )
            reduce_sum_kernel = ReduceSumKernel(name="reduce_sum_q")
            reduce_sum_kernel.construct(
                [state_q_t_trans_buffer_ten], [attn_out_buffer_ten]
            )
            # reduce_sum_kernel.construct([state_q_t_buffer_ten], [attn_out_ten])
            reduce_sum_kernel.set_sbarrier([3])
            job._fn(reduce_sum_kernel)

            attn_out_ten.to_engine_strides(L2.DLT_UNITS)
            trans_out_kernel = KlDLT(name="copy and scatter output")
            trans_out_kernel.construct([attn_out_buffer_ten], [attn_out_ten])
            trans_out_kernel.set_wbarrier([3])
            trans_out_kernel.set_sbarrier([4])
            job._fn(trans_out_kernel)

            # store state
            # 地址计算使用固定的 buffer_m_len
            final_state_addr = (i * buffer_m_len + t) * state_size + final_state.addr
            final_state_ten = final_state.clip(axis=0, start=0, end=1, inplace=False)
            final_state_ten.addr = final_state_addr
            final_state_ten.strides = None
            store_state_kernel = KlWDMA(name="store_state")
            store_state_kernel.construct([new_state_buffer_ten], [final_state_ten])
            store_state_kernel.set_wbarrier([4])
            store_state_kernel.set_sbarrier([1])
            job._fn(store_state_kernel)
            return job
