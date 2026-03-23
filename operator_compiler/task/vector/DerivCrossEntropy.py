from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, SHType, L2, SHJob, Var, EngineName, AddrGenerator
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, KlDLT, SyncKernel, MulsKernel
import copy


class DerivCrossEntropyTask(VecTask):

    def lower(self):

        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        all_core_map_2 = ParallelDataMap(2, 4, [i for i in range(4)])
        one_core_map = ParallelDataMap(0, 1, [0])

        t1 = self.tensor_in_list[0]
        t_out = self.tensor_out_list[0]
        tile_num, w1, h, w16 = t1.shape

        w = w1 * w16
        h_tilling = 64
        tilling_time = h // h_tilling
        tilling_sz = h_tilling * w16

        _tilling_0_shape = (h_tilling, w)
        label_tilling_shape = (h_tilling, 1)
        width = self.tensor_in_list[0].ele_bytes
        label_width = self.tensor_in_list[1].ele_bytes

        t1_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [tilling_time, 1], [tilling_sz * width, 0])
        t1_part_1 = self.tensor_in_list[0].clone(shape=_tilling_0_shape, addr=0, addr_generator=t1_addr_gen, core_map=all_core_map)
        _rem_shape = [h_tilling, w]

        label_addr_gen = AddrGenerator(EngineName.rdma, 1, self.tensor_in_list[1].addr, 1, [tilling_time, 1], [h_tilling * label_width, 0])
        label_part_1 = self.tensor_in_list[1].clone(shape=label_tilling_shape, addr=0, addr_generator=label_addr_gen, core_map=one_core_map)
        label_part_2 = self.tensor_in_list[1].clone(shape=label_tilling_shape, addr=0, addr_generator=label_addr_gen)
        to_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, [tilling_time, 1], [tilling_sz * width, 0])

        to_part_1 = self.tensor_out_list[0].clone(shape=_tilling_0_shape, addr=0, addr_generator=to_addr_gen, core_map=all_core_map)

        labels = self.tensor_in_list[1]

        clone_matrix_shape = (h_tilling, w)
        v_m_per_core = h_tilling * w16 // 4
        core_strides_4 = [[v_m_per_core * t1.ele_bytes // 128, 4, w1, 1], [1, L2.L2_SIZE // 128, v_m_per_core * t1.ele_bytes // 128, 0]]

        data_type = "int32_t"
        in_addr_group_7_offset = 0xf0438000
        #core 4 offset
        matrix_in_addr_group_0_offset = [0xf0400000, 0xf0440000, 0xf0480000, 0xf04c0000]

        data_size = h_tilling
        quarter_size = data_size // 4

        job = SHJob()
        #enable float
        job.enable_float()
        job.set_addr_generator(t1_addr_gen)
        job.set_addr_generator(to_addr_gen)
        job.set_addr_generator(label_addr_gen)
        lid = Var('lid', SHType.int32)
        i = Var('i', dtype=SHType.int32)
        tilling_i = Var('tilling_i', dtype=SHType.int32)
        job.scalar_set([10])
        with job._for(tilling_i, 0, tilling_i < tilling_time, 1):

            t1_tile = t1_part_1.clone("t1_tile", shape=clone_matrix_shape)
            to_tile = to_part_1.clone("to_tile", shape=clone_matrix_shape)
            t1_l2 = t1_tile.clone("t1_l2",
                                  shape=clone_matrix_shape,
                                  core_map=all_core_map,
                                  loc=BufferType.L2,
                                  addr=L2.L2_GROUP_SIZE * 3,
                                  strides=core_strides_4)

            dlt_src_shape = [1, w1, h_tilling // 4, w16]
            dlt_dst_shape = [1, h_tilling // 4, w1, w16]
            # DLT_DST_core_strides =[[w16 *2 //16,h_tilling//4,w1,1],[1,w1*2*16//16,w16 *2 //16,0]]
            DLT_DST_core_strides = [[4, h_tilling // 4, w1, 1], [1, w1 * 4, 4, 0]]
            # DLT_SRC_core_strides = [[4,63,16,1],[1,64,4,4032]]

            t1_l2_trans = t1_l2.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides, addr=0)

            # t2_label_tile = label_part_1.clone("t2_label_tile",shape=label_tilling_shape)
            t2_label_tile = self.tensor_in_list[1].clone("t2_label_tile", shape=[h, 1])
            t2_lable_l2 = t2_label_tile.clone("t2_label_l2",
                                              shape=[h, 1],
                                              core_map=one_core_map,
                                              loc=BufferType.L2,
                                              addr=L2.L2_GROUP_SIZE * 7,
                                              strides=None)

            with job._if(lid == 0):
                job.set_inter_barrier_semaphore(9, tile_num - 1)
            in_load_data = KlRDMA('read_data_t1')
            in_load_data.construct([copy.deepcopy(t1_part_1.clone(strides=[[32, w1, 1, 1], [1, 128, 0, 0]]))], [copy.deepcopy(t1_l2.clone())], {})
            in_load_data.set_wbarrier([10])
            in_load_data.set_sbarrier([2])
            job._fn(in_load_data)

            trans_dlt = KlDLT("transpose_in")
            trans_dlt.construct([copy.deepcopy(t1_l2.clone(shape=dlt_src_shape, strides=None, core_map=all_core_map_2))],
                                [copy.deepcopy(t1_l2_trans.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))], {})
            trans_dlt.set_wbarrier([2])
            trans_dlt.set_sbarrier([1])
            job._fn(trans_dlt)

            in_load_data = KlRDMA('read_data_t2')
            in_load_data.construct([copy.deepcopy(t2_label_tile)], [copy.deepcopy(t2_lable_l2.clone())], {})
            in_load_data.set_wbarrier([1])
            in_load_data.set_sbarrier([3, 14])
            job._fn(in_load_data)

            job.scalar_wait(False, [14])

            with job._if(lid != -1):
                min = w * lid
                max = w * (lid + 1)
                code = "{\n"
                code += f"{data_type} res;\n"
                code += f"{data_type} min={min};\n"
                code += f"{data_type} max={max};\n"
                code += f"int32_t input_addr = {in_addr_group_7_offset};\n"
                for i, offset in enumerate(matrix_in_addr_group_0_offset):
                    code += f"int32_t matrix_input_addr_{i} = {offset};\n"
                code += "float tile_x_sum = 1;\n"
                code += "int32_t addr;\n"
                code += f"for (int i = 0; i < {data_size}; i++)\n"
                code += "{\n"
                code += f"res = reg32(input_addr +4 + {tilling_i} * {h_tilling} * 4 + i*4);\n"
                code += "if(res >=min && res <max) \n"
                code += "{\n"
                code += "int quarter = i / " + str(quarter_size) + ";\n"
                code += "uint32_t t;\n"
                code += "if (quarter == 0) {\n"
                code += f"    t = reg32(matrix_input_addr_0 + (i % {quarter_size} ) * {w} *4+ (res -min) * 4);\n"
                code += "} else if (quarter == 1) {\n"
                code += f"    t = reg32(matrix_input_addr_1 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4);\n"
                code += "} else if (quarter == 2) {\n"
                code += f"    t = reg32(matrix_input_addr_2 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4);\n"
                code += "} else {\n"
                code += f"    t = reg32(matrix_input_addr_3 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4);\n"
                code += "}\n"
                code += "float f = *(float*)(uint32_t*)&t ;\n"
                code += f"if ( i!=({data_size -1}) || {tilling_i} !=({tilling_time -1}))\n"
                code += "{\n"
                code += "tile_x_sum = f - 1.0;\n"
                code += "t = *(uint32_t*)(float*)&tile_x_sum;\n"
                code += "if (quarter == 0) {\n"
                code += f"    reg32(matrix_input_addr_0 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4) = t;\n"
                code += "} else if (quarter == 1) {\n"
                code += f"    reg32(matrix_input_addr_1 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4) = t;\n"
                code += "} else if (quarter == 2) {\n"
                code += f"    reg32(matrix_input_addr_2 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4) = t;\n"
                code += "} else {\n"
                code += f"    reg32(matrix_input_addr_3 + (i % {quarter_size} ) * {w} *4 + (res -min) * 4) = t;\n"
                code += "}\n"
                code += "}\n"
                code += "}\n"
                code += "}\n"
                code += "}\n"
                job._fn(code)
            sync_kl = SyncKernel("sync")
            sync_kl.construct([], [], {'addr_id': 1})
            sync_kl.set_wbarrier([3])
            sync_kl.set_sbarrier([2, 14])
            job._fn(sync_kl)

            job.scalar_wait(False, [14])
            trans_dlt = KlDLT("transpose_out")
            trans_dlt.construct([copy.deepcopy(t1_l2_trans.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))],
                                [copy.deepcopy(t1_l2.clone(shape=dlt_src_shape, strides=None))], {})
            trans_dlt.set_wbarrier([2])
            trans_dlt.set_sbarrier([3])
            job._fn(trans_dlt)

            scale = t2_lable_l2.clone("scalar", scalar=1 / (h - 1))
            muls_shape = [w1, h_tilling, w16]
            mul_kernel = MulsKernel('muls kernel')
            mul_kernel.construct([t1_l2.clone(shape=muls_shape, strides=None), scale.clone(strides=None)],
                                 [t1_l2_trans.clone(shape=muls_shape, strides=None)], {})
            mul_kernel.set_wbarrier([3])
            mul_kernel.set_sbarrier([4])
            job._fn(mul_kernel)
            o_dst_strides = [[32, w1, 1, 1], [1, 128, 0, 0]]
            k_store_data = KlWDMA('store_data')
            k_store_data.construct([copy.deepcopy(t1_l2.clone(addr=0))], [copy.deepcopy(to_part_1.clone(strides=o_dst_strides))], {})
            k_store_data.set_wbarrier([4])
            k_store_data.set_sbarrier([10])
            job._fn(k_store_data)
            with job._if(lid == 0):
                job.set_inter_barrier_semaphore(9, 1)
        job.scalar_wait(False, [10])
        job.scalar_set([15])
        return job
