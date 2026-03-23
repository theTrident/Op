from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, KlDLT, AddKernel, SubKernel, MulKernel, VROPEKernel, SubsKernel, VROPEBackKernel
from AGOPS.operator_compiler.task.dlt.schedule.tensor_manager import *
from AGOPS.utility import TensorName as TN
from AGOPS.utility import KernelName as KN
from AGOPS.utility import ParallelDataMap, EngineName, AddrGenerator


class KernelBlock(object):
    """ kernels block """

    def __init__(self) -> None:
        # yapf: disable
        self.kernels: dict          = {}
        self.load_kernels: dict     = {}
        self.compute_kernels: dict  = {}
        self.store_kernels: dict    = {}

    def loads(self, kernel_list):
        """ add many new kernels once """
        self.kernels.update(kernel_list)
        return self.kernels

    def set_block(self, kernel_list, block):
        block.update(kernel_list)
        self.loads(kernel_list)

    def set_load(self, kernel_list):
        self.set_block(kernel_list, self.load_kernels)

    def set_compute(self, kernel_list):
        self.set_block(kernel_list, self.compute_kernels)

    def set_store(self, kernel_list):
        self.set_block(kernel_list, self.store_kernels)

    def set_barrier(self, kn_name1, kn_name2, barrier: list):
        """ set barriers for each kernels """
        kernels = self.kernels
        if kn_name1 in kernels.keys() and kn_name2 in kernels.keys():
            kernels[kn_name1].sbarrier.extend(barrier)
            kernels[kn_name2].wbarrier.extend(barrier)
            return True
            # logger.debug(f"{kn_name1} & {kn_name2} set barrier {barrier}")
        else:
            # logger.debug(f"{kn_name1} & {kn_name2} not set barrier!")
            return False

    def __str__(self) -> str:
        s = '\n'
        s += f"load_kernels     : {self.load_kernels} \n"
        s += f"compute_kernels  : {self.compute_kernels}\n"
        s += f"store_kernels    : {self.store_kernels}\n"
        # for kernel in self.kernels:
        #     s += f"kernel   : {kernel} \n"
        #     s += f"sbarrier : {kernel.sbarrier} \n"
        #     s += f"wbarrier : {kernel.wbarrier} \n\n"
        return s
    # yapf: enable


class KernelGenerator(object):

    def __init__(self, ctx=None) -> None:
        self.ctx = ctx

    def rope_compute(self, compute_tensors):
        x1_1core = compute_tensors[TN.Rope.x1_1core]
        x2_1core = compute_tensors[TN.Rope.x2_1core]
        cos_1core = compute_tensors[TN.Rope.cos_1core]
        sin_1core = compute_tensors[TN.Rope.sin_1core]
        res_l_1 = compute_tensors[TN.Rope.mul_l_1]
        res_l_2 = compute_tensors[TN.Rope.mul_l_2]
        res_r_1 = compute_tensors[TN.Rope.mul_r_1]
        res_r_2 = compute_tensors[TN.Rope.mul_r_2]
        sub_tnsr = compute_tensors[TN.Rope.sub]
        add_tnsr = compute_tensors[TN.Rope.add]

        mul_l_1 = MulKernel('mul_l_1')
        mul_l_1.construct([x1_1core, cos_1core], [res_l_1], {})

        mul_l_2 = MulKernel('mul_l_2')
        mul_l_2.construct([x2_1core, cos_1core], [res_l_2], {})

        mul_r_1 = MulKernel('mul_r_1')
        mul_r_1.construct([x1_1core, sin_1core], [res_r_1], {})

        mul_r_2 = MulKernel('mul_r_2')
        mul_r_2.construct([x2_1core, sin_1core], [res_r_2], {})

        sub = SubKernel('sub')
        sub.construct([res_l_1, res_r_2], [sub_tnsr], {})

        add = AddKernel('add')
        add.construct([res_l_2, res_r_1], [add_tnsr], {})

        dict = {
            mul_l_1.name: mul_l_1,
            mul_l_2.name: mul_l_2,
            mul_r_1.name: mul_r_1,
            mul_r_2.name: mul_r_2,
            sub.name: sub,
            add.name: add,
        }
        return dict

    def rope_compute_fused(self, compute_tensors):
        dict = {}
        x_1core = compute_tensors[TN.Rope.x_1core]
        cos_1core = compute_tensors[TN.Rope.cos_1core]
        sin_1core = compute_tensors[TN.Rope.sin_1core]
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        if self.ctx.deriv:
            rope = VROPEBackKernel(KN.Rope.rope_compute)
        else:
            rope = VROPEKernel(KN.Rope.rope_compute)
        rope.construct([x_1core, cos_1core, sin_1core], [rope_compute], {})
        dict[rope.name] = rope
        return dict

    def rope_load_1(self, load_tensors):
        # rope q prefill
        # 1,4,M,16 -> 1,1,M,16 -> x1&x2 1,1,M,8
        # 1,4,max,8 -> 1,1,M,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]

        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct([x_1tile_tcm], [x_4core], {})

        rdma_cos = KlRDMA(KN.Rope.rdma_cos)
        rdma_cos.construct([cos_1tile_tcm], [cos_4core], {})

        rdma_sin = KlRDMA(KN.Rope.rdma_sin)
        rdma_sin.construct([sin_1tile_tcm], [sin_4core], {})

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})

        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})

        dict = {
            rdma_x.name: rdma_x,
            dlt_x1.name: dlt_x1,
            dlt_x2.name: dlt_x2,
            rdma_cos.name: rdma_cos,
            rdma_sin.name: rdma_sin,
        }
        return dict

    def rope_load_2(self, load_tensors):
        # rope q decode M16
        # 1,4,M,16 -> 1,1,M,16 -> x1&x2 1,1,M,8
        # 1,4,max,8 -> 128 X4 rdma -> 1,1,M,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        cos_tnsr = load_tensors['cos_tnsr']

        K_ = cos_tnsr.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        ele_bytes = cos_tnsr.ele_bytes

        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct([x_1tile_tcm], [x_4core], {})

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})

        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})

        dict = {
            rdma_x.name: rdma_x,
            dlt_x1.name: dlt_x1,
            dlt_x2.name: dlt_x2,
        }

        rlen_3 = [
            2,
            K_core,
            core_num,
        ]
        rstr_3 = [
            0,
            max_ * K8 * ele_bytes,
            K_core * max_ * K8 * ele_bytes,
        ]

        rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)
        self.ctx.addr_gens.append(rgen3)

        for i in range(K_):
            cos_addr = cos_4core.addr + M * K8 * ele_bytes * (i % K_core)
            rdma_cos = KlRDMA(KN.Rope.rdma_cos_core + str(i))
            rdma_cos.construct(
                [cos_1tile_tcm.clone(
                    name=cos_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [cos_4core.clone(
                    cos_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i // K_core]),
                    addr=cos_addr,
                )],
                {},
            )
            dict[rdma_cos.name] = rdma_cos

            sin_addr = sin_4core.addr + M * K8 * ele_bytes * (i % K_core)
            rdma_sin = KlRDMA(KN.Rope.rdma_sin_core + str(i))
            rdma_sin.construct(
                [sin_1tile_tcm.clone(
                    name=sin_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [
                    sin_4core.clone(
                        name=sin_4core.name + '_clone',
                        core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i // K_core]),
                        addr=sin_addr,
                    )
                ],
                {},
            )
            dict[rdma_sin.name] = rdma_sin

        return dict

    def rope_load_3(self, load_tensors):
        # rope q & k decode M1
        # 1,4,M,16 -> 128 X8 rdma -> x1&x2 1,1,1,8
        # 1,4,max,8 -> 128 X4 rdma -> 1,1,M,8
        x1_1tile_tcm = load_tensors[TN.Rope.x1_1tile_tcm]
        x1_4core = load_tensors[TN.Rope.x1_4core]
        x2_1tile_tcm = load_tensors[TN.Rope.x2_1tile_tcm]
        x2_4core = load_tensors[TN.Rope.x2_4core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        cos_tnsr = load_tensors['cos_tnsr']

        K_ = cos_tnsr.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        K16 = K8 * 2
        max_ = cos_tnsr.shape[2]
        M = x1_1tile_tcm.shape[2]
        ele_bytes = cos_1tile_tcm.ele_bytes

        rlen_2 = [
            K_core,
            core_num,
            2,
        ]
        rstr_2 = [
            M * K16 * ele_bytes,
            K_core * M * K16 * ele_bytes,
            0,
        ]
        rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
        self.ctx.addr_gens.append(rgen2)
        rlen_3 = [
            K_core,
            core_num,
            2,
        ]
        rstr_3 = [
            max_ * K8 * ele_bytes,
            K_core * max_ * K8 * ele_bytes,
            0,
        ]
        rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)
        self.ctx.addr_gens.append(rgen3)

        dict = {}
        for i in range(L2.CORE_NUM):
            # cos_addr = cos_1tile_tcm.addr + max_ * 8 * ele_bytes * i
            rdma_cos = KlRDMA(KN.Rope.rdma_cos_core + str(i))
            rdma_cos.construct(
                [
                    cos_1tile_tcm.clone(
                        name=cos_1tile_tcm.name + '_clone',
                        # addr=cos_addr,
                        addr_generator=rgen3,
                    )
                ],
                [cos_4core.clone(
                    cos_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_cos.name] = rdma_cos

        for i in range(L2.CORE_NUM):
            # x1_addr = x1_1tile_tcm.addr + M * 16 * ele_bytes * i
            rdma_x1_core = KlRDMA(KN.Rope.rdma_x1_core + str(i))
            rdma_x1_core.construct(
                [
                    x1_1tile_tcm.clone(
                        name=x1_1tile_tcm.name + '_clone',
                        # addr=x1_addr,
                        addr_generator=rgen2,
                    )
                ],
                [x1_4core.clone(
                    name=x1_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_x1_core.name] = rdma_x1_core
        for i in range(L2.CORE_NUM):
            # x2_addr = x2_1tile_tcm.addr + M * 16 * ele_bytes * i
            rdma_x2_core = KlRDMA(KN.Rope.rdma_x2_core + str(i))
            rdma_x2_core.construct(
                [
                    x2_1tile_tcm.clone(
                        name=x2_1tile_tcm.name + '_clone',
                        # addr=x2_addr,
                        addr_generator=rgen2,
                    )
                ],
                [x2_4core.clone(
                    name=x2_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_x2_core.name] = rdma_x2_core

        for i in range(L2.CORE_NUM):
            # sin_addr = sin_1tile_tcm.addr + max_ * 8 * ele_bytes * i
            rdma_sin = KlRDMA(KN.Rope.rdma_sin_core + str(i))
            rdma_sin.construct(
                [
                    sin_1tile_tcm.clone(
                        name=sin_1tile_tcm.name + '_clone',
                        # addr=sin_addr,
                        addr_generator=rgen3,
                    )
                ],
                [sin_4core.clone(
                    name=sin_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_sin.name] = rdma_sin
        return dict

    def rope_load_4(self, load_tensors):
        # decode
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 1,K'/CORE,M,8
        #   1,K',max,8 -> 128 X4 rdma -> 1,K'/CORE,M,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        cos_tnsr = load_tensors['cos_tnsr']

        K_ = cos_tnsr.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        ele_bytes = cos_tnsr.ele_bytes

        dict = {}
        for i in range(core_num):
            rdma_x = KlRDMA(KN.Rope.rdma_x + str(i))
            x_addr = x_1tile_tcm.addr + K_core * M * 16 * ele_bytes * i
            rdma_x.construct(
                [x_1tile_tcm.clone(
                    name=x_1tile_tcm.name + '_clone',
                    addr=x_addr,
                )],
                [x_4core.clone(
                    x_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        rlen_3 = [
            2,
            K_core,
            core_num,
        ]
        rstr_3 = [
            0,
            max_ * K8 * ele_bytes,
            K_core * max_ * K8 * ele_bytes,
        ]

        rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)
        self.ctx.addr_gens.append(rgen3)

        for i in range(K_):
            cos_addr = cos_4core.addr + M * K8 * ele_bytes * (i % K_core)
            rdma_cos = KlRDMA(KN.Rope.rdma_cos_core + str(i))
            rdma_cos.construct(
                [cos_1tile_tcm.clone(
                    name=cos_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [cos_4core.clone(
                    cos_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i // K_core]),
                    addr=cos_addr,
                )],
                {},
            )
            dict[rdma_cos.name] = rdma_cos

            sin_addr = sin_4core.addr + M * K8 * ele_bytes * (i % K_core)
            rdma_sin = KlRDMA(KN.Rope.rdma_sin_core + str(i))
            rdma_sin.construct(
                [sin_1tile_tcm.clone(
                    name=sin_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [
                    sin_4core.clone(
                        name=sin_4core.name + '_clone',
                        core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i // K_core]),
                        addr=sin_addr,
                    )
                ],
                {},
            )
            dict[rdma_sin.name] = rdma_sin

        return dict

    def rope_load_5(self, load_tensors):
        # decode
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 1,K',1,8
        #   1,K',max,8 -> 128 X4 rdma -> 1,K',1,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        cos_tnsr = load_tensors['cos_tnsr']

        K_ = cos_tnsr.shape[1]
        core_num = 1
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        M_out = 1
        M_mid = 8
        ele_bytes = cos_tnsr.ele_bytes

        dict = {}
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        rlen_3 = [
            2,
            K_core,
            core_num,
        ]
        rstr_3 = [
            0,
            max_ * K8 * ele_bytes,
            K_core * max_ * K8 * ele_bytes,
        ]

        rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)
        self.ctx.addr_gens.append(rgen3)

        for i in range(K_):
            cos_addr = cos_4core.addr + M_mid * K8 * ele_bytes * i
            rdma_cos = KlRDMA(KN.Rope.rdma_cos_core + str(i))
            rdma_cos.construct(
                [cos_1tile_tcm.clone(
                    name=cos_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [
                    cos_4core.clone(
                        cos_4core.name + '_clone',
                        # core_map=ParallelDataMap(
                        #     1, tile_num=1, tile_id_list=[i // K_core]),
                        addr=cos_addr,
                    )
                ],
                {},
            )
            dict[rdma_cos.name] = rdma_cos

            sin_addr = sin_4core.addr + M_mid * K8 * ele_bytes * i
            rdma_sin = KlRDMA(KN.Rope.rdma_sin_core + str(i))
            rdma_sin.construct(
                [sin_1tile_tcm.clone(
                    name=sin_1tile_tcm.name + '_clone',
                    addr_generator=rgen3,
                )],
                [
                    sin_4core.clone(
                        name=sin_4core.name + '_clone',
                        # core_map=ParallelDataMap(
                        #     1, tile_num=1, tile_id_list=[i // K_core]),
                        addr=sin_addr,
                    )
                ],
                {},
            )
            dict[rdma_sin.name] = rdma_sin

        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([cos_dlt], [cos_1core], {})
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([sin_dlt], [sin_1core], {})
        dict[dlt_cos.name] = dlt_cos
        dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_6(self, load_tensors):
        # decode
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 1,K',1,8
        #   1,K',max,8 -> 128 X4 rdma -> 1,K',1,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        cos_tnsr = load_tensors['cos_tnsr']
        # ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        # ids_1core = load_tensors['ids_1core']

        K_ = cos_tnsr.shape[1]
        core_num = 1
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        M_out = 1
        M_mid = 8
        ele_bytes = cos_tnsr.ele_bytes

        dict = {}
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        # rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        # rdma_ids.construct(
        #     [ids_1tile_tcm],
        #     [ids_1core],
        #     {
        #         'rdma_mode': 'fill_param',
        #     },
        # )
        # dict[rdma_ids.name] = rdma_ids

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_1core],
            {
                # 'rdma_mode': 'gather',
                # 'axis': 1,
            },
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_1core],
            {
                # 'rdma_mode': 'gather',
                # 'axis': 1,
            },
        )
        dict[rdma_sin.name] = rdma_sin

        # dlt_cos = KlDLT(KN.Rope.dlt_cos)
        # dlt_cos.construct([cos_dlt], [cos_1core], {})
        # dlt_sin = KlDLT(KN.Rope.dlt_sin)
        # dlt_sin.construct([sin_dlt], [sin_1core], {})
        # dict[dlt_cos.name] = dlt_cos
        # dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_7(self, load_tensors):
        # prefill
        #   x 1,K_,M,16 -> 1CORE 1,K_,M,16 -> x1&x2 1,K_,M,8
        #   cos&sin 1,max,K_,8 -> rdma -> 1,M,K_,8 -> 1,K_,M,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        cos_tnsr = load_tensors['cos_tnsr']

        K_ = x_1tile_tcm.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        M_out = M
        M_mid = 8
        ele_bytes = cos_tnsr.ele_bytes

        dict = {}
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm.clone(
                name=cos_1tile_tcm.name + '_clone',
                addr=cos_1tile_tcm.addr,
            )],
            [cos_4core],
            {'rdma_mode': 'broadcast'},
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm.clone(
                name=sin_1tile_tcm.name + '_clone',
                addr=sin_1tile_tcm.addr,
            )],
            [sin_4core],
            {'rdma_mode': 'broadcast'},
        )
        dict[rdma_sin.name] = rdma_sin

        for i in range(L2.CORE_NUM):
            dlt_cos = KlDLT(KN.Rope.dlt_cos + str(i))
            dlt_cos.construct(
                [cos_dlt.clone(
                    name=cos_dlt.name + '_clone',
                    addr=cos_dlt.addr + K_core * K8 * i * ele_bytes,
                )],
                [cos_1core],
                {},
            )
            dlt_cos.set_core_id([i])
            dlt_sin = KlDLT(KN.Rope.dlt_sin + str(i))
            dlt_sin.construct(
                [sin_dlt.clone(
                    name=sin_dlt.name + '_clone',
                    addr=sin_dlt.addr + K_core * K8 * i * ele_bytes,
                )],
                [sin_1core],
                {},
            )
            dlt_sin.set_core_id([i])
            dict[dlt_cos.name] = dlt_cos
            dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_8(self, load_tensors):
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 1,K',1,8
        #   1,K',max,8 -> 128 X4 rdma gather -> 1,K',1,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        cos_tnsr = load_tensors['cos_tnsr']
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']

        K_ = cos_tnsr.shape[1]
        core_num = 1
        K_core = K_ // core_num
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        M = x_1tile_tcm.shape[2]
        M_out = 1
        M_mid = 8
        ele_bytes = cos_tnsr.ele_bytes

        dict = {}
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids.name] = rdma_ids

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_1core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_1core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_sin.name] = rdma_sin

        return dict

    def rope_load_9(self, load_tensors):
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 1,K',M/4,8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,K',M/4,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core_1 = load_tensors[TN.Rope.x_1core_1]
        x1_1core = load_tensors[TN.Rope.x1_1core]
        x_1core_2 = load_tensors[TN.Rope.x_1core_2]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        cos_tnsr = load_tensors['cos_tnsr']
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']

        dict = {}
        rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids.name] = rdma_ids

        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x1 = KlDLT(KN.Rope.dlt_x1)
        dlt_x1.construct([x_1core_1], [x1_1core], {})
        dlt_x2 = KlDLT(KN.Rope.dlt_x2)
        dlt_x2.construct([x_1core_2], [x2_1core], {})
        dict[dlt_x1.name] = dlt_x1
        dict[dlt_x2.name] = dlt_x2

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_sin.name] = rdma_sin

        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([cos_dlt], [cos_1core], {})
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([sin_dlt], [sin_1core], {})
        dict[dlt_cos.name] = dlt_cos
        dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_10(self, load_tensors):
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,M/4,K',8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']

        dict = {}
        rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids.name] = rdma_ids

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

        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_sin.name] = rdma_sin

        return dict

    def rope_load_11(self, load_tensors):
        #   1,K',M,16 -> 1,K'/CORE,M,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,M/4,K',8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]
        ids_1tile_tcm = load_tensors['ids_1tile_tcm']
        ids_1core = load_tensors['ids_1core']

        dict = {}
        rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids.name] = rdma_ids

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

        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict[rdma_sin.name] = rdma_sin

        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([cos_dlt], [cos_1core], {})
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([sin_dlt], [sin_1core], {})
        dict[dlt_cos.name] = dlt_cos
        dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_12(self, load_tensors):
        # K'=1  K'=2
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K'pad,8 -> rdma -> 1,M/4,K'pad,8 -> dlt -> 1,M/4,K',8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        cos_dlt = load_tensors['cos_dlt']
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]
        sin_dlt = load_tensors['sin_dlt']
        sin_1core = load_tensors[TN.Rope.sin_1core]

        dict = {}

        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x

        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_4core],
            {},
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_4core],
            {},
        )
        dict[rdma_sin.name] = rdma_sin

        dlt_cos = KlDLT(KN.Rope.dlt_cos)
        dlt_cos.construct([cos_dlt], [cos_1core], {})
        dlt_sin = KlDLT(KN.Rope.dlt_sin)
        dlt_sin.construct([sin_dlt], [sin_1core], {})
        dict[dlt_cos.name] = dlt_cos
        dict[dlt_sin.name] = dlt_sin

        return dict

    def rope_load_13(self, load_tensors):
        # prefill
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> rdma -> 1,M/4,K',8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        x_1core = load_tensors[TN.Rope.x_1core]
        x_1core_trans = load_tensors['x_1core_trans']
        cos_1tile_tcm = load_tensors[TN.Rope.cos_1tile_tcm]
        cos_4core = load_tensors[TN.Rope.cos_4core]
        sin_1tile_tcm = load_tensors[TN.Rope.sin_1tile_tcm]
        sin_4core = load_tensors[TN.Rope.sin_4core]

        dict = {}

        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct(
            [x_1tile_tcm],
            [x_4core],
            {},
        )
        dict[rdma_x.name] = rdma_x
        dlt_x = KlDLT(KN.Rope.dlt_x)
        dlt_x.construct([x_1core_trans], [x_1core], {})
        dict[dlt_x.name] = dlt_x

        rdma_cos = KlRDMA(KN.Rope.rdma_cos_core)
        rdma_cos.construct(
            [cos_1tile_tcm],
            [cos_4core],
            {},
        )
        dict[rdma_cos.name] = rdma_cos
        rdma_sin = KlRDMA(KN.Rope.rdma_sin_core)
        rdma_sin.construct(
            [sin_1tile_tcm],
            [sin_4core],
            {},
        )
        dict[rdma_sin.name] = rdma_sin

        return dict

    def rope_store_1(self, store_tensors):
        # 2,1,1,M,8 -> 1,1,M,2,8 = 1,1,M,16 -> 1,4,M,16
        dlt_trans_in = store_tensors[TN.Rope.dlt_trans_in]
        dlt_trans_out = store_tensors[TN.Rope.dlt_trans_out]
        x_4core_pref = store_tensors[TN.Rope.x_4core_pref]
        x_1tile_pref = store_tensors[TN.Rope.x_1tile_pref]

        dlt_trans = KlDLT('dlt_trans')
        dlt_trans.construct([dlt_trans_in], [dlt_trans_out], {})

        wdma_x_pref = KlWDMA('wdma_x_pref')
        wdma_x_pref.construct([x_4core_pref], [x_1tile_pref], {
            'cast_type': self.ctx.cast_type,
            'cast_bias': self.ctx.cast_bias,
        })

        dict = {
            dlt_trans.name: dlt_trans,
            wdma_x_pref.name: wdma_x_pref,
        }
        return dict

    def rope_store_2(self, store_tensors, store_mode='not16multi'):
        # 2,1,1,M,8 -> 1.M'.1,M16,2,8 = 1.M'.1,M16,16 -> 4.M',1,M16,16
        dlt_concat_in = store_tensors[TN.Rope.dlt_concat_in]
        dlt_concat_out = store_tensors[TN.Rope.dlt_concat_out]
        x_4core = store_tensors[TN.Rope.x_4core]
        x_tcm_concat = store_tensors[TN.Rope.x_tcm_concat]

        dict = {}
        if store_mode == '16multi':
            imm_gen_in = store_tensors[TN.Rope.imm_gen_in]
            imm_gen_out = store_tensors[TN.Rope.imm_gen_out]
            pad_imm_0 = KlDLT(KN.Rope.pad_imm_0)  # L%16==0
            pad_imm_0.construct([imm_gen_in], [imm_gen_out], {
                'dlt_mode': 'imm_gen',
                'imm_value': 0,
            })
            dict[pad_imm_0.name] = pad_imm_0
        elif store_mode == 'not16multi':
            old_x_1tile_tcm = store_tensors[TN.Rope.old_x_1tile_tcm]
            old_x_4core = store_tensors[TN.Rope.old_x_4core]
            rdma_old_data = KlRDMA(KN.Rope.rdma_old_data)  # L%16!=0
            rdma_old_data.construct([old_x_1tile_tcm], [old_x_4core], {})
            dict[rdma_old_data.name] = rdma_old_data
        else:
            assert False, f'{store_mode} wrong mode!'

        dlt_concat = KlDLT(KN.Rope.dlt_concat)
        dlt_concat.construct([dlt_concat_in], [dlt_concat_out], {})
        dict[dlt_concat.name] = dlt_concat
        wdma_x = KlWDMA(KN.Rope.wdma_x)
        wdma_x.construct([x_4core], [x_tcm_concat], {})
        dict[wdma_x.name] = wdma_x
        return dict

    def rope_store_3(self, store_tensors, core_num=4):
        # 2,1,k_core,1,8 -> 1,k_core,1,2,8 = 1,k_core,1,16 -> 4 wdma -> 1,K',1,16
        dlt_trans_in = store_tensors[TN.Rope.dlt_trans_in]
        dlt_trans_out = store_tensors[TN.Rope.dlt_trans_out]
        x_1core_dcod = store_tensors[TN.Rope.x_1core_dcod]
        x_1tile_dcod = store_tensors[TN.Rope.x_1tile_dcod]

        dlt_trans = KlDLT('dlt_trans')
        dlt_trans.construct([dlt_trans_in], [dlt_trans_out], {})

        dict = {
            dlt_trans.name: dlt_trans,
        }

        M = dlt_trans_in.shape[3]
        K_core = dlt_trans_in.shape[2]

        ele_bytes = x_1core_dcod.ele_bytes
        kname_l = [
            KN.Rope.wdma_x_core0,
            KN.Rope.wdma_x_core1,
            KN.Rope.wdma_x_core2,
            KN.Rope.wdma_x_core3,
        ]
        for i in range(core_num):
            x_addr = x_1tile_dcod.addr + K_core * M * 16 * ele_bytes * i
            wdma_x_core = KlWDMA(kname_l[i])
            wdma_x_core.construct(
                [x_1core_dcod.clone(
                    name=x_1core_dcod.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                [x_1tile_dcod.clone(
                    name=x_1tile_dcod.name + '_clone',
                    addr=x_addr,
                )],
                {},
            )
            dict[wdma_x_core.name] = wdma_x_core

        return dict

    def rope_store_4(self, store_tensors, core_num=4):
        dlt_concat_in = store_tensors[TN.Rope.dlt_concat_in]
        dlt_concat_out = store_tensors[TN.Rope.dlt_concat_out]
        x_4core = store_tensors[TN.Rope.x_4core]
        x_tcm_concat = store_tensors[TN.Rope.x_tcm_concat]

        dict = {}

        old_ids_1tile_tcm = store_tensors['old_ids_1tile_tcm']
        old_ids_1core = store_tensors['old_ids_1core']
        rdma_ids_old = KlRDMA('rdma_ids_old')
        rdma_ids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids_old.name] = rdma_ids_old
        old_x_1tile_tcm = store_tensors[TN.Rope.old_x_1tile_tcm]
        old_x_4core = store_tensors[TN.Rope.old_x_4core]
        rdma_old_data = KlRDMA(KN.Rope.rdma_old_data)
        rdma_old_data.construct([old_x_1tile_tcm], [old_x_4core], {
            'rdma_mode': 'gather',
            'axis': 0,
        })
        dict[rdma_old_data.name] = rdma_old_data

        dlt_ids_1tile_tcm = store_tensors['dlt_ids_1tile_tcm']
        dlt_ids_1core = store_tensors['dlt_ids_1core']
        rdma_ids_dlt = KlRDMA('rdma_ids_dlt')
        rdma_ids_dlt.construct(
            [dlt_ids_1tile_tcm],
            [dlt_ids_1core],
            {
                'rdma_mode': 'broadcast',
            },
        )
        dict[rdma_ids_dlt.name] = rdma_ids_dlt
        # dlt_lut = KlDLT('dlt_lut')
        # dlt_ids_lut = store_tensors['dlt_ids_lut']
        # dlt_lut.construct([dlt_ids_1core], [dlt_ids_lut],
        #                      {
        #                         'dlt_mode': 'lut',
        #                     })
        # dict[dlt_lut.name] = dlt_lut
        for i in range(core_num):
            dlt_lut = KlDLT('dlt_lut' + str(i))
            dlt_ids_lut = store_tensors['dlt_ids_lut']
            dlt_lut.construct([dlt_ids_1core.clone(name=dlt_ids_1core.name + str(i), addr=dlt_ids_1core.addr + dlt_ids_1core.size * i)],
                              [dlt_ids_lut], {
                                  'dlt_mode': 'lut',
                              })
            dlt_lut.set_core_id([i])
            dict[dlt_lut.name] = dlt_lut

        dlt_concat = KlDLT(KN.Rope.dlt_concat)
        dlt_concat.construct([dlt_concat_in], [dlt_concat_out], {
            'dlt_mode': 'scatter',
            'axis': 0,
        })
        dict[dlt_concat.name] = dlt_concat
        return dict

    def rope_store_5(self, store_tensors):
        x_4core = store_tensors[TN.Rope.x_4core]
        x_tcm_concat = store_tensors[TN.Rope.x_tcm_concat]

        dict = {}
        wdma_x = KlWDMA(KN.Rope.wdma_x)
        wdma_x.construct([x_4core], [x_tcm_concat], {})
        dict[wdma_x.name] = wdma_x
        return dict

    def rope_store_6(self, store_tensors, core_num=4):
        dlt_concat_in = store_tensors[TN.Rope.dlt_concat_in]
        dlt_concat_out = store_tensors[TN.Rope.dlt_concat_out]

        dict = {}

        dlt_ids_1tile_tcm = store_tensors['dlt_ids_1tile_tcm']
        dlt_ids_4core = store_tensors['dlt_ids_4core']
        dlt_ids_1core = store_tensors['dlt_ids_1core']
        rdma_ids_dlt = KlRDMA('rdma_ids_dlt')
        rdma_ids_dlt.construct(
            [dlt_ids_1tile_tcm],
            [dlt_ids_4core],
            {
                'rdma_mode': 'broadcast',
            },
        )
        if dlt_ids_1tile_tcm.shape[-1] == 1:
            dlt_ids = store_tensors['dlt_ids']
            dlt_ids_pad = store_tensors['dlt_ids_pad']
            rdma_ids_dlt_pad = KlRDMA('rdma_ids_dlt_pad')
            rdma_ids_dlt_pad.construct(
                [dlt_ids_1tile_tcm],
                [dlt_ids_4core.clone(name=dlt_ids_4core.name + '_pad', addr=dlt_ids.addr)],
                {
                    'rdma_mode': 'broadcast',
                },
            )
            dict[rdma_ids_dlt_pad.name] = rdma_ids_dlt_pad
        dict[rdma_ids_dlt.name] = rdma_ids_dlt

        old_ids_1tile_tcm = store_tensors['old_ids_1tile_tcm']
        old_ids_1core = store_tensors['old_ids_1core']
        rdma_ids_old = KlRDMA('rdma_ids_old')
        rdma_ids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids_old.name] = rdma_ids_old

        if dlt_ids_1tile_tcm.shape[-1] == 1 and self.ctx.decode_mode != 'M13':
            dlt_pad = KlDLT(KN.Rope.dlt_pad)
            dlt_pad.construct(
                [dlt_ids],
                [dlt_ids_pad],
                {
                    'dlt_mode': 'pad_lax16',
                },
            )
            dict[dlt_pad.name] = dlt_pad
        elif dlt_ids_1tile_tcm.shape[-1] == 1 and self.ctx.decode_mode == 'M13':
            # core_num=1, M 16 align , not need pad
            # TODO not need dlt
            dlt_pad = KlDLT(KN.Rope.dlt_pad)
            dlt_pad.construct(
                [dlt_ids],
                [dlt_ids_pad],
                {},
            )
            dict[dlt_pad.name] = dlt_pad

        for i in range(core_num):
            dlt_lut = KlDLT('dlt_lut' + str(i))
            dlt_ids_lut = store_tensors['dlt_ids_lut']
            dlt_lut.construct([dlt_ids_1core.clone(name=dlt_ids_1core.name + str(i), addr=dlt_ids_1core.addr + dlt_ids_1core.size * i)],
                              [dlt_ids_lut], {
                                  'dlt_mode': 'lut',
                              })
            dlt_lut.set_core_id([i])
            dict[dlt_lut.name] = dlt_lut

        rdma_wids_old = KlRDMA('rdma_wids_old')
        rdma_wids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core.clone(name=old_ids_1core.name + '_clone', loc=BufferType.Param_WDMA_Scatter)],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_wids_old.name] = rdma_wids_old

        old_x_1tile_tcm = store_tensors[TN.Rope.old_x_1tile_tcm]
        old_x_4core = store_tensors[TN.Rope.old_x_4core]
        rdma_old_data = KlRDMA(KN.Rope.rdma_old_data)
        rdma_old_data.construct([old_x_1tile_tcm], [old_x_4core], {
            'rdma_mode': 'gather',
            'axis': 1,
            'cast_type': self.ctx.cast_type,
            'cast_bias': self.ctx.cast_bias,
        })
        dict[rdma_old_data.name] = rdma_old_data

        dlt_concat = KlDLT(KN.Rope.dlt_concat)
        K_ = dlt_ids_1core.shape[1]
        # offset = (self.ctx.tile//core_num)*16*16*K_*dlt_concat_out.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_out.ele_bytes
        offset = 0
        dlt_concat_out.addr -= offset
        dlt_concat.construct([dlt_concat_in], [dlt_concat_out], {
            'dlt_mode': 'scatter',
            'axis': 1,
        })
        dict[dlt_concat.name] = dlt_concat
        return dict

    def rope_store_7(self, store_tensors):
        x_4core = store_tensors[TN.Rope.x_4core]
        x_tcm_concat = store_tensors[TN.Rope.x_tcm_concat]

        dict = {}
        wdma_x = KlWDMA(KN.Rope.wdma_x)
        wdma_x.construct([x_4core], [x_tcm_concat], {
            'wdma_mode': 'scatter',
            'axis': 1,
            'cast_type': self.ctx.cast_type,
            'cast_bias': self.ctx.cast_bias,
        })
        dict[wdma_x.name] = wdma_x
        return dict

    def rope_store_8(self, store_tensors, core_num=4):
        dlt_concat_in = store_tensors[TN.Rope.dlt_concat_in]
        dlt_concat_out = store_tensors[TN.Rope.dlt_concat_out]

        dict = {}

        old_ids_1tile_tcm = store_tensors['old_ids_1tile_tcm']
        old_ids_1core = store_tensors['old_ids_1core']
        rdma_ids_old = KlRDMA('rdma_ids_old')
        rdma_ids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids_old.name] = rdma_ids_old

        rdma_wids_old = KlRDMA('rdma_wids_old')
        rdma_wids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core.clone(name=old_ids_1core.name + '_clone', loc=BufferType.Param_WDMA_Scatter)],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_wids_old.name] = rdma_wids_old

        old_x_1tile_tcm = store_tensors[TN.Rope.old_x_1tile_tcm]
        old_x_4core = store_tensors[TN.Rope.old_x_4core]
        rdma_old_data = KlRDMA(KN.Rope.rdma_old_data)
        rdma_old_data.construct([old_x_1tile_tcm], [old_x_4core], {
            'rdma_mode': 'gather',
            'axis': 1,
        })
        dict[rdma_old_data.name] = rdma_old_data

        dlt_ids_1tile_tcm = store_tensors['dlt_ids_1tile_tcm']
        dlt_ids_4core = store_tensors['dlt_ids_4core']
        dlt_ids_1core = store_tensors['dlt_ids_1core']
        rdma_ids_dlt = KlRDMA('rdma_ids_dlt')
        rdma_ids_dlt.construct(
            [dlt_ids_1tile_tcm],
            [dlt_ids_4core],
            {
                'rdma_mode': 'broadcast',
            },
        )
        dict[rdma_ids_dlt.name] = rdma_ids_dlt

        dlt_ids_scalar = store_tensors['dlt_ids_scalar']
        dlt_ids_sub = store_tensors['dlt_ids_sub']
        sub_offset = SubsKernel('sub_offset')
        sub_offset.construct(
            [dlt_ids_4core, dlt_ids_scalar],
            [dlt_ids_sub],
            {},
        )
        dict[sub_offset.name] = sub_offset

        for i in range(core_num):
            dlt_lut = KlDLT('dlt_lut' + str(i))
            dlt_ids_lut = store_tensors['dlt_ids_lut']

            dlt_lut.construct([dlt_ids_1core.clone(name=dlt_ids_1core.name + str(i), addr=dlt_ids_4core.addr + dlt_ids_1core.size * i)],
                              [dlt_ids_lut], {
                                  'dlt_mode': 'lut',
                              })
            dlt_lut.set_core_id([i])
            dict[dlt_lut.name] = dlt_lut

        dlt_concat = KlDLT(KN.Rope.dlt_concat)
        dlt_concat.construct([dlt_concat_in], [dlt_concat_out], {
            'dlt_mode': 'scatter',
            'axis': 1,
        })
        dict[dlt_concat.name] = dlt_concat
        return dict

    def rope_store_9(self, store_tensors):
        dict = {}

        dlt_trans_in = store_tensors[TN.Rope.dlt_trans_in]
        dlt_trans_out = store_tensors[TN.Rope.dlt_trans_out]

        dlt_trans = KlDLT('dlt_trans')
        dlt_trans.construct([dlt_trans_in], [dlt_trans_out], {})
        dict[dlt_trans.name] = dlt_trans

        old_ids_1tile_tcm = store_tensors['old_ids_1tile_tcm']
        old_ids_1core = store_tensors['old_ids_1core']

        rdma_wids_old = KlRDMA('rdma_wids_old')
        rdma_wids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core.clone(name=old_ids_1core.name + '_clone', loc=BufferType.Param_WDMA_Scatter)],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_wids_old.name] = rdma_wids_old
        return dict

    def rope_store_10(self, store_tensors, core_num=4):
        dlt_concat_in = store_tensors[TN.Rope.dlt_concat_in]
        dlt_concat_out = store_tensors[TN.Rope.dlt_concat_out]

        dict = {}

        dlt_ids_1tile_tcm = store_tensors['dlt_ids_1tile_tcm']
        dlt_ids_4core = store_tensors['dlt_ids_4core']
        dlt_ids_1core = store_tensors['dlt_ids_1core']
        rdma_ids_dlt = KlRDMA('rdma_ids_dlt')
        rdma_ids_dlt.construct(
            [dlt_ids_1tile_tcm],
            [dlt_ids_4core],
            {
                'rdma_mode': 'broadcast',
            },
        )
        if dlt_ids_1tile_tcm.shape[-1] == 1:
            dlt_ids = store_tensors['dlt_ids']
            dlt_ids_pad = store_tensors['dlt_ids_pad']
            rdma_ids_dlt_pad = KlRDMA('rdma_ids_dlt_pad')
            rdma_ids_dlt_pad.construct(
                [dlt_ids_1tile_tcm],
                [dlt_ids_4core.clone(name=dlt_ids_4core.name + '_pad', addr=dlt_ids.addr)],
                {
                    'rdma_mode': 'broadcast',
                },
            )
            dict[rdma_ids_dlt_pad.name] = rdma_ids_dlt_pad
        dict[rdma_ids_dlt.name] = rdma_ids_dlt

        new_ids_1tile_tcm = store_tensors['new_ids_1tile_tcm']
        new_ids_1core = store_tensors['new_ids_1core']
        rdma_ids_old = KlRDMA('rdma_ids_old')
        rdma_ids_old.construct(
            [new_ids_1tile_tcm],
            [new_ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_ids_old.name] = rdma_ids_old

        if dlt_ids_1tile_tcm.shape[-1] == 1:
            dlt_pad = KlDLT(KN.Rope.dlt_pad)
            dlt_pad.construct(
                [dlt_ids],
                [dlt_ids_pad],
                {
                    'dlt_mode': 'pad_lax16',
                },
            )
            dict[dlt_pad.name] = dlt_pad

        for i in range(core_num):
            dlt_lut = KlDLT('dlt_lut' + str(i))
            dlt_ids_lut = store_tensors['dlt_ids_lut']
            dlt_lut.construct([dlt_ids_1core.clone(name=dlt_ids_1core.name + str(i), addr=dlt_ids_1core.addr + dlt_ids_1core.size * i)],
                              [dlt_ids_lut], {
                                  'dlt_mode': 'lut',
                              })
            dlt_lut.set_core_id([i])
            dict[dlt_lut.name] = dlt_lut

        old_ids_1tile_tcm = store_tensors['old_ids_1tile_tcm']
        old_ids_1core = store_tensors['old_ids_1core']
        rdma_wids_old = KlRDMA('rdma_wids_old')
        rdma_wids_old.construct(
            [old_ids_1tile_tcm],
            [old_ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        dict[rdma_wids_old.name] = rdma_wids_old

        old_x_1tile_tcm = store_tensors[TN.Rope.old_x_1tile_tcm]
        old_x_4core = store_tensors[TN.Rope.old_x_4core]
        rdma_old_data = KlRDMA(KN.Rope.rdma_old_data)
        rdma_old_data.construct([old_x_1tile_tcm], [old_x_4core], {
            'rdma_mode': 'gather',
            'axis': 1,
            'cast_type': self.ctx.cast_type,
            'cast_bias': self.ctx.cast_bias,
        })
        dict[rdma_old_data.name] = rdma_old_data

        dlt_concat = KlDLT(KN.Rope.dlt_concat)
        K_ = dlt_ids_1core.shape[1]
        # offset = (self.ctx.tile//core_num)*16*16*K_*dlt_concat_out.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_out.ele_bytes
        offset = 0
        dlt_concat_out.addr -= offset
        dlt_concat.construct([dlt_concat_in], [dlt_concat_out], {
            'dlt_mode': 'scatter',
            'axis': 1,
        })
        dict[dlt_concat.name] = dlt_concat
        return dict

    def vconcat_load_1(self, load_tensors):
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct([x_1tile_tcm], [x_4core], {})
        dict = {
            rdma_x.name: rdma_x,
        }
        return dict

    def vconcat_load_2(self, load_tensors):
        # 1,4,M,16 -> 128 X8 rdma -> x1&x2 1,1,1,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]

        K_ = x_1tile_tcm.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num
        K16 = x_1tile_tcm.shape[-1]
        M = x_1tile_tcm.shape[2]
        ele_bytes = x_1tile_tcm.ele_bytes

        rlen_2 = [
            K_core,
            core_num,
            1,
        ]
        rstr_2 = [
            M * K16 * ele_bytes,
            K_core * M * K16 * ele_bytes,
            0,
        ]
        rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
        self.ctx.addr_gens.append(rgen2)

        dict = {}
        kname_l = [
            KN.Rope.rdma_x_core0,
            KN.Rope.rdma_x_core1,
            KN.Rope.rdma_x_core2,
            KN.Rope.rdma_x_core3,
        ]

        for i in range(L2.CORE_NUM):
            # x1_addr = x1_1tile_tcm.addr + M * 16 * ele_bytes * i
            rdma_x_core = KlRDMA(kname_l[i])
            rdma_x_core.construct(
                [
                    x_1tile_tcm.clone(
                        name=x_1tile_tcm.name + '_clone',
                        # addr=x1_addr,
                        addr_generator=rgen2,
                    )
                ],
                [x_4core.clone(
                    name=x_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_x_core.name] = rdma_x_core
        return dict

    def vconcat_load_3(self, load_tensors):
        # 1,4,M,16 -> 128 X8 rdma -> x1&x2 1,1,1,8
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]

        K_core = x_1tile_tcm.shape[1]
        M = x_1tile_tcm.shape[2]
        ele_bytes = x_1tile_tcm.ele_bytes

        dict = {}
        for i in range(L2.CORE_NUM):
            rdma_x = KlRDMA(KN.Rope.rdma_x + str(i))
            x_addr = x_1tile_tcm.addr + K_core * M * 16 * ele_bytes * i
            rdma_x.construct(
                [x_1tile_tcm.clone(
                    name=x_1tile_tcm.name + '_clone',
                    addr=x_addr,
                )],
                [x_4core.clone(
                    x_4core.name + '_clone',
                    core_map=ParallelDataMap(1, tile_num=1, tile_id_list=[i]),
                )],
                {},
            )
            dict[rdma_x.name] = rdma_x
        return dict

    def vconcat_load_4(self, load_tensors):
        x_1tile_tcm = load_tensors[TN.Rope.x_1tile_tcm]
        x_4core = load_tensors[TN.Rope.x_4core]
        rdma_x = KlRDMA(KN.Rope.rdma_x)
        rdma_x.construct([x_1tile_tcm], [x_4core], {})
        dict = {
            rdma_x.name: rdma_x,
        }
        return dict

    def vconcat_store(self, store_tensors, store_mode='not16multi'):
        return self.rope_store_2(store_tensors, store_mode)

    def vconcat_store_2(self, store_tensors):
        x_4core = store_tensors[TN.Rope.x_4core]
        x_1tile_tcm = store_tensors[TN.Rope.x_1tile_tcm]

        dict = {}
        wdma_x = KlWDMA(KN.Rope.wdma_x)
        wdma_x.construct([x_4core], [x_1tile_tcm], {
            'cast_type': self.ctx.cast_type,
            'cast_bias': self.ctx.cast_bias,
        })
        dict[wdma_x.name] = wdma_x
        return dict

    def embedding_load(self, load_tensors):
        ids_1tile_tcm = load_tensors[TN.Embed.ids_1tile_tcm]
        ids_1core = load_tensors[TN.Embed.ids_1core]
        data_1tile_tcm = load_tensors[TN.Embed.data_1tile_tcm]
        data_4core = load_tensors[TN.Embed.data_4core]

        rdma_ids = KlRDMA(KN.Embed.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        rdma_gather = KlRDMA(KN.Embed.rdma_gather)
        rdma_gather.construct(
            [data_1tile_tcm],
            [data_4core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        dict = {
            rdma_ids.name: rdma_ids,
            rdma_gather.name: rdma_gather,
        }
        return dict

    def embedding_dlt(self, dlt_tensors):
        data_1core = dlt_tensors[TN.Embed.data_1core]
        dlt_1core = dlt_tensors[TN.Embed.dlt_1core]
        dlt_kn = KlDLT(KN.Embed.dlt)
        dlt_kn.construct(
            [data_1core],
            [dlt_1core],
            {},
        )
        dict = {
            dlt_kn.name: dlt_kn,
        }
        return dict

    def embedding_store(self, store_tensors):
        out_1tile_tcm = store_tensors[TN.Embed.out_1tile_tcm]
        trans_1tile_tcm = store_tensors[TN.Embed.trans_1tile_tcm]

        wdma_kn = KlWDMA(KN.Embed.wdma)
        wdma_kn.construct(
            [out_1tile_tcm],
            [trans_1tile_tcm],
            {},
        )
        dict = {
            wdma_kn.name: wdma_kn,
        }
        return dict

    def gather_load(self, load_tensors):
        ids_1tile_tcm = load_tensors[TN.Gather.ids_1tile_tcm]
        ids_1core = load_tensors[TN.Gather.ids_1core]
        data_1tile_tcm = load_tensors[TN.Gather.data_1tile_tcm]
        data_1core = load_tensors[TN.Gather.data_1core]
        # data_1core_ping = load_tensors[TN.Gather.data_1core_ping]
        # data_1core_pang = load_tensors[TN.Gather.data_1core_pang]

        rdma_ids = KlRDMA(KN.Gather.rdma_ids)
        rdma_ids.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {
                'rdma_mode': 'fill_param',
            },
        )
        rdma_gather = KlRDMA(KN.Gather.rdma_gather)
        rdma_gather.construct(
            [data_1tile_tcm],
            [data_1core],
            {
                'rdma_mode': 'gather',
                'axis': 1,
            },
        )
        # rdma_gather_ping = KlRDMA(KN.Gather.rdma_gather_ping)
        # rdma_gather_ping.construct(
        #     [data_1tile_tcm],
        #     [data_1core_ping],
        #     {
        #         'rdma_mode': 'gather',
        #         'axis': 2,
        #     },
        # )
        # rdma_gather_pang = KlRDMA(KN.Gather.rdma_gather_pang)
        # rdma_gather_pang.construct(
        #     [data_1tile_tcm],
        #     [data_1core_pang],
        #     {
        #         'rdma_mode': 'gather',
        #         'axis': 2,
        #     },
        # )
        dict = {
            rdma_ids.name: rdma_ids,
            rdma_gather.name: rdma_gather,
            # rdma_gather_ping.name:rdma_gather_ping,
            # rdma_gather_pang.name:rdma_gather_pang
        }
        return dict

    def gather_dlt(self, dlt_tensors):
        data_1core = dlt_tensors[TN.Gather.data_1core]
        dlt_1core = dlt_tensors[TN.Gather.dlt_1core]
        dlt_kn = KlDLT(KN.Gather.dlt)
        dlt_kn.construct(
            [data_1core],
            [dlt_1core],
            {},
        )
        dict = {
            dlt_kn.name: dlt_kn,
        }
        return dict

    def gather_store(self, store_tensors):
        out_1tile_tcm = store_tensors[TN.Gather.out_1tile_tcm]
        out_1core = store_tensors[TN.Gather.out_1core]
        # out_1core_ping = store_tensors[TN.Gather.out_1core_ping]
        # out_1core_pang = store_tensors[TN.Gather.out_1core_pang]

        wdma_kn = KlWDMA(KN.Gather.wdma)
        wdma_kn.construct(
            [out_1core],
            [out_1tile_tcm],
            {},
        )
        # wdma_kn_ping = KlWDMA(KN.Gather.wdma_ping)
        # wdma_kn_ping.construct(
        #     [out_1core_ping],
        #     [out_1tile_tcm],
        #     {},
        # )
        # wdma_kn_pang = KlWDMA(KN.Gather.wdma_pang)
        # wdma_kn_pang.construct(
        #     [out_1core_pang],
        #     [out_1tile_tcm],
        #     {},
        # )

        dict = {
            wdma_kn.name: wdma_kn,
            # wdma_kn_ping:wdma_kn_ping,
            # wdma_kn_pang:wdma_kn_pang
        }
        return dict

    def concat_load(self, load_tensors):
        dict = {}
        for i in range(self.ctx.inputs_num):
            x_1tile_tcm = load_tensors[TN.Common.data_1tile_tcm + str(i)]
            x_4core = load_tensors[TN.Common.data_4core + str(i)]
            rdma_x = KlRDMA(KN.Common.rdma_x + str(i))
            rdma_x.construct([x_1tile_tcm], [x_4core], {})
            dict[rdma_x.name] = rdma_x
        return dict

    def concat_dlt(self, dlt_tensors, core_num):
        core_id_l = [i for i in range(core_num)]
        dict = {}
        for i in range(len(dlt_tensors) // 2):
            data_1core = dlt_tensors[TN.Common.data_1core + str(i)]
            dlt_1core = dlt_tensors[TN.Common.dlt_1core + str(i)]
            dlt_x = KlDLT(KN.Common.dlt + str(i))
            dlt_x.construct([data_1core], [dlt_1core], {})
            dlt_x.set_core_id(core_id_l)
            dict[dlt_x.name] = dlt_x
        return dict

    def concat_store(self, store_tensors):
        out_4core = store_tensors[TN.Common.out_4core]
        out_1tile_tcm = store_tensors[TN.Common.out_1tile_tcm]

        wdma_kn = KlWDMA(KN.Common.wdma)
        wdma_kn.construct(
            [out_4core],
            [out_1tile_tcm],
            {},
        )
        dict = {
            wdma_kn.name: wdma_kn,
        }
        return dict

    def resize_load(self, load_tensors):
        dict = {}
        x_1tile_tcm = load_tensors[TN.Common.data_1tile_tcm]
        x_4core = load_tensors[TN.Common.data_4core]
        rdma_x = KlRDMA(KN.Common.rdma_x)
        rdma_x.construct([x_1tile_tcm], [x_4core], {})
        dict[rdma_x.name] = rdma_x
        return dict

    def resize_dlt(self, dlt_tensors):
        dict = {}
        data_1core = dlt_tensors[TN.Common.data_1core]
        dlt_1core = dlt_tensors[TN.Common.dlt_1core]
        dlt_x = KlDLT(KN.Common.dlt)
        dlt_x.construct([data_1core], [dlt_1core], {})
        dict[dlt_x.name] = dlt_x
        return dict

    def resize_store(self, store_tensors):
        return self.concat_store(store_tensors)

    def pad_load(self, load_tensors):
        return self.resize_load(load_tensors)

    def pad_dlt(self, dlt_tensors, core_num=L2.CORE_NUM):
        core_id_l = [i for i in range(core_num)]
        dict = {}
        data_1core = dlt_tensors[TN.Common.data_1core]
        dlt_1core = dlt_tensors[TN.Common.dlt_1core]
        dlt_x = KlDLT(KN.Common.dlt)
        dlt_x.construct([data_1core], [dlt_1core], {})
        dlt_x.set_core_id(core_id_l)
        dict[dlt_x.name] = dlt_x

        if 'pad_value' in self.ctx.attrs:
            pad_value = self.ctx.attrs['pad_value']
        else:
            pad_value = 0
        imm_gen_in = dlt_tensors[TN.Rope.imm_gen_in]
        imm_gen_out = dlt_tensors[TN.Rope.imm_gen_out]
        pad_imm = KlDLT(KN.Rope.pad_imm_0)
        pad_imm.construct([imm_gen_in], [imm_gen_out], {
            'dlt_mode': 'imm_gen',
            'imm_value': pad_value,
        })
        pad_imm.set_core_id(core_id_l)
        dict[pad_imm.name] = pad_imm
        return dict

    def imm_gen(self, dlt_tensors, core_num=L2.CORE_NUM):
        core_id_l = [i for i in range(core_num)]
        dict = {}
        if 'pad_value' in self.ctx.attrs:
            pad_value = self.ctx.attrs['pad_value']
        else:
            pad_value = 0
        imm_gen_in = dlt_tensors[TN.Rope.imm_gen_in]
        imm_gen_out = dlt_tensors[TN.Rope.imm_gen_out]
        pad_imm = KlDLT(KN.Rope.pad_imm_0)
        pad_imm.construct([imm_gen_in], [imm_gen_out], {
            'dlt_mode': 'imm_gen',
            'imm_value': pad_value,
        })
        pad_imm.set_core_id(core_id_l)
        dict[pad_imm.name] = pad_imm
        return dict

    def pad_store(self, store_tensors):
        return self.resize_store(store_tensors)

    def depad_load(self, load_tensors):
        return self.resize_load(load_tensors)

    def depad_dlt(self, dlt_tensors):
        return self.resize_dlt(dlt_tensors)

    def depad_store(self, store_tensors):
        return self.resize_store(store_tensors)

    def trans(self, src_strides, dst_strides, attrs, core_load_str, core_store_str, core_num):
        """ gen tensors """
        data_in_1tile = self.ctx.in_list[0].clone(
            name='data_in_1tile',
            shape=[self.ctx.in_list[0].shape[0] // self.ctx.in_list[0].tile_map.tile_num, *self.ctx.in_list[0].shape[1:]],
        )
        data_in_1core_ = data_in_1tile.clone(
            name='data_in_1core_',
            addr=self.ctx.tmp_space_l[0].addr,
            loc=self.ctx.tmp_space_l[0].loc,
            strides=core_load_str,
        )
        data_in_1core = data_in_1core_.clone(
            name='data_in_1core',
            shape=[np.prod(data_in_1tile.shape) // core_num],
            strides=src_strides,
        )
        data_out_1core = data_in_1core.clone(
            name='data_out_1core',
            addr=self.ctx.tmp_space_l[1].addr,
            loc=self.ctx.tmp_space_l[1].loc,
            strides=dst_strides,
        )
        data_out_1core_ = data_out_1core.clone(
            name='data_out_1core_',
            shape=data_in_1tile.shape,
            strides=core_store_str,
        )
        data_out_1tile = self.ctx.out_list[0].clone(
            name='data_out_1tile',
            shape=data_in_1tile.shape,
        )
        """ kernel_gernerator """
        dict = {}
        rdma_data = KlRDMA(KN.Common.rdma_x)
        rdma_data.construct([data_in_1tile], [data_in_1core_], {})
        dict[rdma_data.name] = rdma_data
        dlt_data = KlDLT(KN.Common.dlt)
        dlt_data.construct([data_in_1core], [data_out_1core], attrs)
        dict[dlt_data.name] = dlt_data
        wdma_data = KlWDMA(KN.Common.wdma)
        wdma_data.construct([data_out_1core_], [data_out_1tile], {})
        dict[wdma_data.name] = wdma_data
        return dict

    def gather(self, core_num=1):
        core_id_l = [i for i in range(core_num)]
        ids_in_1tile = self.ctx.in_list[1].clone(
            name='ids_in_1tile',
            shape=[self.ctx.in_list[1].shape[0] // self.ctx.in_list[1].tile_map.tile_num, *self.ctx.in_list[1].shape[1:]],
        )
        ids_in_1core = ids_in_1tile.clone(
            name='ids_in_1core',
            addr=self.ctx.tmp_space_l[0].addr,
            loc=self.ctx.tmp_space_l[0].loc,
            strides=None,
        )
        ids_lut = ids_in_1core.clone(
            name='ids_lut',
            addr=0,
            loc=0,
            strides=None,
        )
        
        data_in_1tile = self.ctx.in_list[0].clone(
            name='data_in_1tile',
            shape=[self.ctx.in_list[0].shape[0] // self.ctx.in_list[0].tile_map.tile_num, *self.ctx.in_list[0].shape[1:]],
        )
        data_in_1core_ = data_in_1tile.clone(
            name='data_in_1core_',
            addr=self.ctx.tmp_space_l[0].addr,
            loc=self.ctx.tmp_space_l[0].loc,
            strides=None,
        )
        
        data_in_1core = data_in_1core_.clone(
            name='data_in_1core',
            shape=[self.ctx.out_list[0].shape[0] // self.ctx.out_list[0].tile_map.tile_num, self.ctx.out_list[0].shape[1] // core_num, *self.ctx.out_list[0].shape[2:]],
            strides=None,
        )
        data_out_1core = data_in_1core.clone(
            name='data_out_1core',
            addr=self.ctx.tmp_space_l[6].addr,
            loc=self.ctx.tmp_space_l[6].loc,
            strides=None,
        )
        data_out_1core_ = data_out_1core.clone(
            name='data_out_1core_',
            shape=[self.ctx.out_list[0].shape[0] // self.ctx.out_list[0].tile_map.tile_num, *self.ctx.out_list[0].shape[1:]],
            strides=None,
        )
        data_out_1tile = self.ctx.out_list[0].clone(
            name='data_out_1tile',
            shape=data_out_1core_.shape,
        )
        """ kernel_gernerator """
        dict = {}
        rdma_data = KlRDMA(KN.Gather.rdma_ids)
        rdma_data.construct([ids_in_1tile], [ids_in_1core], {})
        dict[rdma_data.name] = rdma_data
        lut_ids = KlDLT(KN.Gather.dlt_ids)
        lut_ids.construct([ids_in_1core], [ids_lut], {'dlt_mode': 'lut'})
        lut_ids.set_core_id(core_id_l)
        dict[lut_ids.name] = lut_ids

        rdma_data = KlRDMA(KN.Common.rdma_x)
        rdma_data.construct([data_in_1tile], [data_in_1core_], {})
        dict[rdma_data.name] = rdma_data
        dlt_data = KlDLT(KN.Common.dlt)
        dlt_data.construct([data_in_1core], [data_out_1core], 
                           {'dlt_mode': 'gather',
                            'axis': 1,})
        dlt_data.set_core_id(core_id_l)
        dlt_data.ishape = data_in_1core_.shape
        dict[dlt_data.name] = dlt_data

        wdma_data = KlWDMA(KN.Common.wdma)
        wdma_data.construct([data_out_1core_], [data_out_1tile], {})
        dict[wdma_data.name] = wdma_data
        return dict

class KernelManager(object):

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.kblock = KernelBlock()
        self.kn_gen = KernelGenerator(self.ctx)

    def make(self):
        ...


class RopeQPrefKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_tensor = RopeQPrefTensors(self.ctx)

    def make(self):
        self.tn_block = self.tn_tensor.make()
        if self.ctx.prefill_mode in ['M5', 'M7']:
            load_block = self.kn_gen.rope_load_13(self.tn_block.load_tensors)
        elif self.ctx.prefill_mode in ['M6', 'M8']:
            load_block = self.kn_gen.rope_load_12(self.tn_block.load_tensors)
        else:
            load_block = self.kn_gen.rope_load_1(self.tn_block.load_tensors)
        if self.ctx.prefill_mode in ['M5', 'M6', 'M7', 'M8']:
            compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        else:
            compute_block = self.kn_gen.rope_compute(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class RopeQDcodKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = RopeQDcodTensors(self.ctx).make()

    def make(self):
        if self.ctx.decode_mode == 'M5':
            load_block = self.kn_gen.rope_load_10(self.tn_block.load_tensors)
            store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        elif self.ctx.decode_mode == 'M6':
            load_block = self.kn_gen.rope_load_11(self.tn_block.load_tensors)
            store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        elif self.ctx.decode_mode == 'M13':
            load_block = self.kn_gen.rope_load_13(self.tn_block.load_tensors)
            store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        else:
            assert False, f"{self.ctx.decode_mode} is wrong!"
        if self.ctx.decode_mode in ['M5', 'M6', 'M13']:
            compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        else:
            compute_block = self.kn_gen.rope_compute(self.tn_block.compute_tensors)
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class RopeKTokenPrefKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_tensor = RopeKTokenPrefTensors(self.ctx)

    def make(self):
        self.tn_block = self.tn_tensor.make()
        if self.ctx.prefill_mode in ['M7','M9']:
            load_block = self.kn_gen.rope_load_13(self.tn_block.load_tensors)
        elif self.ctx.prefill_mode in ['M8', 'M10']:
            load_block = self.kn_gen.rope_load_12(self.tn_block.load_tensors)
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        prestore_block = self.kn_gen.rope_store_9(self.tn_block.store_tensors)
        store_block = self.kn_gen.rope_store_7(self.tn_block.store_tensors)
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.prestore_kernels = prestore_block
        self.kblock.kernels.update(prestore_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class RopeKBatchDcodKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.store_mode = 'not16multi'

    def make(self):
        self.tn_block = RopeKDcodTensors(self.ctx).make_batch()
        load_block = self.kn_gen.rope_load_9(self.tn_block.load_tensors)
        compute_block = self.kn_gen.rope_compute(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_2(self.tn_block.store_tensors, self.store_mode)
        self.kblock.set_load(load_block)
        self.kblock.set_compute(compute_block)
        self.kblock.set_store(store_block)
        return self.kblock, self.tn_block.vars

    def make2(self):  # improve vec fused
        # self.tn_block = RopeKBatchDcodTensors(self.ctx).make()
        self.tn_block = RopeKBatchDcodTensors(self.ctx).make2()
        if self.ctx.decode_mode in ['M6', 'M12']:
            load_block = self.kn_gen.rope_load_11(self.tn_block.load_tensors)
        elif self.ctx.decode_mode in ['M13']:
            load_block = self.kn_gen.rope_load_13(self.tn_block.load_tensors)
        else:
            load_block = self.kn_gen.rope_load_10(self.tn_block.load_tensors)
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        if self.ctx.decode_mode in ['M11', 'M12']:
            prestore_block = self.kn_gen.rope_store_10(self.tn_block.store_tensors, self.ctx.core_num)
        else:
            prestore_block = self.kn_gen.rope_store_6(self.tn_block.store_tensors, self.ctx.core_num)
        store_block = self.kn_gen.rope_store_7(self.tn_block.store_tensors)
        self.kblock.set_load(load_block)
        self.kblock.set_compute(compute_block)
        self.kblock.prestore_kernels = prestore_block
        self.kblock.kernels.update(prestore_block)
        self.kblock.set_store(store_block)
        return self.kblock, self.tn_block.vars


class VTransTokenKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_tensor = VTransTokenTensors(self.ctx)

    def make(self):
        self.tn_block = self.tn_tensor.make()
        load_block = self.kn_gen.vconcat_load_4(self.tn_block.load_tensors)
        prestore_block = self.kn_gen.rope_store_9(self.tn_block.store_tensors)
        store_block = self.kn_gen.rope_store_7(self.tn_block.store_tensors)
        self.kblock.loads(load_block)
        self.kblock.prestore_kernels = prestore_block
        self.kblock.kernels.update(prestore_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class VBatchConcatKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def make2(self):
        self.tn_block = VBatchConcatTensors(self.ctx).make2()
        load_block = self.kn_gen.vconcat_load_1(self.tn_block.load_tensors,)
        if self.ctx.decode_mode in ['M11']:
            prestore_block = self.kn_gen.rope_store_10(self.tn_block.store_tensors, L2.CORE_NUM)
        else:
            prestore_block = self.kn_gen.rope_store_6(self.tn_block.store_tensors, L2.CORE_NUM)
        store_block = self.kn_gen.rope_store_7(self.tn_block.store_tensors)
        self.kblock.set_load(load_block)
        self.kblock.prestore_kernels = prestore_block
        self.kblock.kernels.update(prestore_block)
        self.kblock.set_store(store_block)
        return self.kblock, self.tn_block.vars

    def make3(self):
        self.tn_block = VBatchConcatTensors(self.ctx).make3()
        load_block = self.kn_gen.vconcat_load_1(self.tn_block.load_tensors,)
        store_block = self.kn_gen.rope_store_2(self.tn_block.store_tensors)
        self.kblock.set_load(load_block)
        self.kblock.set_store(store_block)
        return self.kblock, self.tn_block.vars


class EmbeddingKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = EmbeddingTensors(self.ctx).make()
        self.store_mode = 'not16multi'

    def make(self):
        load_block = self.kn_gen.embedding_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        dlt_block = self.kn_gen.embedding_dlt(self.tn_block.dlt_tensors,)
        self.kblock.loads(dlt_block)
        store_block = self.kn_gen.embedding_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class GatherKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = GatherTensors(self.ctx).make()
        self.store_mode = 'not16multi'

    def make(self):
        load_block = self.kn_gen.gather_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        # dlt_block = self.kn_gen.gather_dlt(self.tn_block.dlt_tensors, )
        # self.kblock.loads(dlt_block)
        store_block = self.kn_gen.gather_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class GatherDLTKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def make(self):
        if self.ctx.core_mode == '1core':
            core_num = 1
        else:
            assert False, "not support now!"
        kn_block = self.kn_gen.gather(core_num)
        self.kblock.loads(kn_block)
        return self.kblock, []

class ConcatKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = ConcatTensors(self.ctx).make()

    def make(self):
        load_block = self.kn_gen.concat_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        dlt_block = self.kn_gen.concat_dlt(self.tn_block.dlt_tensors, self.ctx.core_num)
        self.kblock.loads(dlt_block)
        store_block = self.kn_gen.concat_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        self.kblock.inputs_num = self.ctx.inputs_num
        return self.kblock, self.tn_block.vars


class ConcatPadKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = ConcatPadTensors(self.ctx).make()

    def make(self):
        pad_block = self.kn_gen.imm_gen(self.tn_block.pad_tensors, self.ctx.core_num)
        self.kblock.loads(pad_block)
        load_block = self.kn_gen.concat_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        dlt_block = self.kn_gen.concat_dlt(self.tn_block.dlt_tensors, self.ctx.core_num)
        self.kblock.loads(dlt_block)
        store_block = self.kn_gen.concat_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        self.kblock.inputs_num = self.ctx.inputs_num
        return self.kblock, self.tn_block.vars


class ResizeKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = ResizeTensors(self.ctx).make()

    def make(self):
        load_block = self.kn_gen.resize_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        dlt_block = self.kn_gen.resize_dlt(self.tn_block.dlt_tensors,)
        self.kblock.loads(dlt_block)
        store_block = self.kn_gen.resize_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class PadKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = PadTensors(self.ctx).make()

    def make(self):
        load_block = self.kn_gen.pad_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        if 'tiling_mode' in self.ctx.attrs and self.ctx.attrs['tiling_mode'] == 'tiling_y_loops':
            pass
        elif 'tiling_mode' in self.ctx.attrs and self.ctx.attrs['tiling_mode'] == 'tiling_y_rest':
            dlt_block = self.kn_gen.imm_gen(self.tn_block.dlt_tensors,)
            self.kblock.loads(dlt_block)
        else:
            dlt_block = self.kn_gen.pad_dlt(self.tn_block.dlt_tensors,)
            self.kblock.loads(dlt_block)
        store_block = self.kn_gen.pad_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class DepadKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_block = DepadTensors(self.ctx).make()

    def make(self):
        load_block = self.kn_gen.depad_load(self.tn_block.load_tensors,)
        self.kblock.loads(load_block)
        dlt_block = self.kn_gen.depad_dlt(self.tn_block.dlt_tensors,)
        self.kblock.loads(dlt_block)
        store_block = self.kn_gen.depad_store(self.tn_block.store_tensors,)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class TransKernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def make(self):
        Ph = self.ctx.in_list[0].shape[0]
        Pw = self.ctx.in_list[0].shape[1]
        C_ = self.ctx.in_list[0].shape[2]
        B = self.ctx.in_list[0].shape[3]
        H = self.ctx.in_list[0].shape[4]
        if H % L2.CORE_NUM != 0:
            if H % 3 == 0:
                core_num = 3
            elif H % 2 == 0:
                core_num = 2
            else:
                core_num = 1
        else:
            core_num = L2.CORE_NUM
        H_core = H // core_num
        W = self.ctx.in_list[0].shape[5]
        C16 = self.ctx.in_list[0].shape[6]
        algn = L2.DMA_UNITS // self.ctx.in_list[0].ele_bytes
        src_len, src_str, dst_len, dst_str = RemapCell(self.ctx.in_list[0].ele_bytes, L2.DLT_UNITS).trans_3402516([Ph, Pw, C_, B, H_core, W, C16],
                                                                                                                  [B, H_core, Ph, C_, W, Pw, C16])
        core_load_str = [
            [H_core * W * C16 // algn, core_num, Ph * Pw * C_ * B, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, H_core * W * C16 // algn, 0],
        ]
        core_store_str = [
            [H_core * Ph * C_ * W * Pw * C16 // algn, core_num, B, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, H_core * Ph * C_ * W * Pw * C16 // algn, 0],
        ]
        kn_block = self.kn_gen.trans([src_len, src_str], [dst_len, dst_str], {}, core_load_str, core_store_str, core_num)
        self.kblock.loads(kn_block)
        return self.kblock, []


class Trans0213Kernels(KernelManager):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def make(self):
        shape0 = self.ctx.in_list[0].shape[0] // self.ctx.in_list[0].tile_map.tile_num
        shape1 = self.ctx.in_list[0].shape[1]
        shape2 = self.ctx.in_list[0].shape[2]
        shape3 = self.ctx.in_list[0].shape[3]
        algn = L2.DMA_UNITS // self.ctx.in_list[0].ele_bytes
        core_num = self.ctx.core_num
        shape3_core = shape3 // core_num
        src_len, src_str = RemapCell(self.ctx.in_list[0].ele_bytes, L2.DLT_UNITS).trans_0213([shape0, shape1, shape2, shape3_core], 'src')
        if core_num != 1:
            core_load_str = [
                [shape3_core // algn, core_num, shape0 * shape1 * shape2, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, shape3_core // algn, 0],
            ]
        else:
            core_load_str = None
        core_store_str = core_load_str
        kn_block = self.kn_gen.trans([src_len, src_str], None, {}, core_load_str, core_store_str, core_num)
        self.kblock.loads(kn_block)
        return self.kblock, []


class RopeKernels(KernelManager):
    """
    支持所有场景（Prefill/Decode/Chunk_Prefill/PD融合）
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.tn_tensor = RopeTensors(self.ctx)

    def make(self):
        self.tn_block = self.tn_tensor.make()
        
        # M7: K_对齐到8（K_%8==0），无需DLT slice
        # M8: K_未对齐到8（K_%8!=0），需要DLT slice从K_pad中提取K_
        if self.ctx.rope_mode in ['M7']:
            # gather后无需slice
            load_block = self.kn_gen.rope_load_10(self.tn_block.load_tensors)
        elif self.ctx.rope_mode in ['M8']:
            # gather后通过DLT slice
            load_block = self.kn_gen.rope_load_11(self.tn_block.load_tensors)
        else:
            assert False, "not support now!"
        
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars


class RopeOnlineKernels(KernelManager):
    """
    与rope kernel的区别：
        不需要rdma_ids (fill_param)，cos/sin使用直接RDMA Load
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        from AGOPS.operator_compiler.task.dlt.schedule.tensor_manager import RopeOnlineTensors
        self.tn_tensor = RopeOnlineTensors(self.ctx)

    def make(self):
        self.tn_block = self.tn_tensor.make()
        
        if self.ctx.rope_mode in ['M7']:
            load_block = self.kn_gen.rope_load_13(self.tn_block.load_tensors)
        elif self.ctx.rope_mode in ['M8']:
            load_block = self.kn_gen.rope_load_12(self.tn_block.load_tensors)
        else:
            assert False, f"Unsupported rope_mode: {self.ctx.rope_mode}"
        
        compute_block = self.kn_gen.rope_compute_fused(self.tn_block.compute_tensors)
        store_block = self.kn_gen.rope_store_1(self.tn_block.store_tensors)
        
        self.kblock.loads(load_block)
        self.kblock.loads(compute_block)
        self.kblock.loads(store_block)
        return self.kblock, self.tn_block.vars