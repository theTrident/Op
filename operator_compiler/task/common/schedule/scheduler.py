from abc import abstractclassmethod
from AGOPS.utility import SHJob, SHType, Var
from AGOPS.operator_compiler.task.common.schedule.kernel_proxy import KernelProxy, TilingStatus


class BaseScheduler:

    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        self.tiling_units = tiling_units
        self.vars = vars
        self.attrs = attrs
        self.addr_gens = addr_gens
        self.kn_for_tensor_list = kn_for_tensor_list
        self.tensor_infos = tensor_infos
        self.kernel_proxy = KernelProxy()

    def alloc_barrier(self):
        pass

    def _rdma_broadcast_attrs_for_in1(self):
        try:
            tile_n = bool(self.kn_for_tensor_list[1]['tile_n'])
        except Exception:
            tile_n = False
        return {'rdma_mode': 'broadcast'} if tile_n else {}

    @abstractclassmethod
    def pipeline(self) -> SHJob:
        pass

    def run(self):
        job = self.pipeline()
        return job


class BMMScheduler(BaseScheduler):

    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        super().__init__(tiling_units, vars, attrs, addr_gens, kn_for_tensor_list, tensor_infos)

    def alloc_barrier(self):
        ...

    def pipeline(self):
        job = SHJob()
        job.set_addr_generator(self.addr_gens[0])
        job.set_addr_generator(self.addr_gens[2])
        i = Var('i', dtype=SHType.int32)
        head_no = Var('head_no', dtype=SHType.int32)
        '''var[0] = batch, var[1] = m'''
        with job._for(head_no, 0, head_no < self.vars[0], 1):
            job.scalar_set([0])
            with job._for(i, 0, i < (self.vars[1] // self.tiling_units[0]), 1):
                job.scalar_wait(False, [0])
                job.set_tensor_generator(self.addr_gens[1])
                job.scalar_set([1])
                load_kernel = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(load_kernel, [2], [1])
                gemm_kernel = self.kernel_proxy.gemm(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(gemm_kernel, [3], [2])
                store_kernel = self.kernel_proxy.store(self.kn_for_tensor_list[-1], self.tensor_infos[-1], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(store_kernel, [0], [3])
                job._fn(load_kernel)
                job._fn(gemm_kernel)
                job._fn(store_kernel)
            with job._if(self.vars[1] % self.tiling_units[0] != 0):
                job.scalar_wait(False, [0])
                job.set_tensor_generator(self.addr_gens[1])
                job.scalar_set([1])
                load_kernel = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(load_kernel, [2], [1])
                gemm_kernel = self.kernel_proxy.gemm(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(gemm_kernel, [3], [2])
                store_kernel = self.kernel_proxy.store(self.kn_for_tensor_list[-1], self.tensor_infos[-1], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(store_kernel, [0], [3])
                job._fn(load_kernel)
                job._fn(gemm_kernel)
                job._fn(store_kernel)
            job.scalar_wait(False, [0])
        return job


class RDMsScheduler(BaseScheduler):

    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        super().__init__(tiling_units, vars, attrs, addr_gens, kn_for_tensor_list, tensor_infos)

    def pipeline(self):
        job = SHJob()
        job.set_addr_generator(self.addr_gens[0])
        job.set_addr_generator(self.addr_gens[-1])
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])
        with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):
            k_load = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
            self.kernel_proxy.asset_barrier(k_load, [1], [0])
            job._fn(k_load)

            k_rds = self.kernel_proxy.reduce(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.NORMAL], attrs={'reduce': 'sum'})
            self.kernel_proxy.asset_barrier(k_rds, [], [1])
            job._fn(k_rds)

            k_div_muls = self.kernel_proxy.div_muls(self.kn_for_tensor_list[2],
                                                    self.tensor_infos[0], [TilingStatus.NORMAL],
                                                    attrs={'broadcast': 'm_packed'})
            self.kernel_proxy.asset_barrier(k_div_muls, [2], [])
            job._fn(k_div_muls)

            k_store = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
            self.kernel_proxy.asset_barrier(k_store, [0], [2])
            job._fn(k_store)

        with job._if(self.vars[0] % self.tiling_units[0] != 0):
            k_load = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
            self.kernel_proxy.asset_barrier(k_load, [1], [0])
            job._fn(k_load)

            k_rds = self.kernel_proxy.reduce(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.REMAIN], attrs={'reduce': 'sum'})
            self.kernel_proxy.asset_barrier(k_rds, [], [1])
            job._fn(k_rds)

            k_div_muls = self.kernel_proxy.div_muls(self.kn_for_tensor_list[2],
                                                    self.tensor_infos[0], [TilingStatus.REMAIN],
                                                    attrs={'broadcast': 'm_packed'})
            self.kernel_proxy.asset_barrier(k_div_muls, [2], [])
            job._fn(k_div_muls)

            k_store = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
            self.kernel_proxy.asset_barrier(k_store, [0], [2])
            job._fn(k_store)
        job.scalar_wait(False, [0])
        return job


    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        super().__init__(tiling_units, vars, attrs, addr_gens, kn_for_tensor_list, tensor_infos)

    def pipeline(self):
        job = SHJob()
        job.set_addr_generator(self.addr_gens[0])
        job.set_addr_generator(self.addr_gens[1])
        job.set_addr_generator(self.addr_gens[-1])
        if self.tensor_infos[0].src_layout in ['KMM16K16']:
            job = self.kmk16_m_broacast(job)
        else:    
            i = Var('i', dtype=SHType.int32)
            job.scalar_set([0])
            if self.tensor_infos[1].src_layout in ["M"]:
                    attrs = {} #{'rdma_mode': 'broadcast'} if 'tile_n' in self.kn_for_tensor_list[1] else {}
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)
                    # self.kernel_proxy.asset_barrier(k_ld1, [1], [0])
                    self.kernel_proxy.asset_barrier(k_ld1, [], [])
                    job._fn(k_ld1)
                    # job.scalar_wait(False, [1])
                    # job.scalar_set([0])

            with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):
            # with job._for(i, 0, i < 2, 1):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)
                # job.scalar_wait(False, [1])
                # job.scalar_set([0])
                if self.tensor_infos[1].src_layout in ["M"]:
                    job.scalar_wait(False, [1])
                    job.scalar_set([2])
                else:
                    attrs = self._rdma_broadcast_attrs_for_in1()
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)
                    self.kernel_proxy.asset_barrier(k_ld1, [2], [1])
                    job._fn(k_ld1)
                

                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

            with job._if(self.vars[0] % self.tiling_units[0] != 0):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_ld0, [], [0])
                job._fn(k_ld0)
                # job.scalar_wait(False, [1])
                # job.scalar_set([0])
                
                if self.tensor_infos[1].src_layout in ["M"]:
                    job.scalar_set([1])
                else:
                    attrs = self._rdma_broadcast_attrs_for_in1()
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.REMAIN], attrs=attrs)
                    self.kernel_proxy.asset_barrier(k_ld1, [1], [])
                    job._fn(k_ld1)

                # job.scalar_wait(False, [1])
                # job.scalar_set([0])

                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [2], [1])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_sv, [0], [2])
                job._fn(k_sv)

        job.scalar_wait(False, [0])
        return job
    

    def kmk16_m_broacast(self, job):
        k = Var('k', dtype=SHType.int32)
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])
        with job._for(k, 0, k < (self.tensor_infos[0].shape[0]), 1):
            
            attrs = self._rdma_broadcast_attrs_for_in1()
            k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)

            self.kernel_proxy.asset_barrier(k_ld1, [1], [0])
            job._fn(k_ld1)
            job.scalar_wait(False, [1])
            job.scalar_set([0])

            with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):

                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)

                job.scalar_wait(False, [1])
                job.scalar_set([2])
                
                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

            with job._if(self.vars[0] % self.tiling_units[0] != 0):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)
                
                job.scalar_wait(False, [1])
                job.scalar_set([2])

                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

        return job


class VVVScheduler(BaseScheduler):

    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        super().__init__(tiling_units, vars, attrs, addr_gens, kn_for_tensor_list, tensor_infos)

    def pipeline(self):
        job = SHJob()
        job.set_addr_generator(self.addr_gens[0])
        job.set_addr_generator(self.addr_gens[1])
        job.set_addr_generator(self.addr_gens[-1])
        if self.tensor_infos[0].src_layout in ['KMM16K16']:
            if self.tensor_infos[0].shape[0] < 0:
                job = self.var_kmk16_m_broacast(job)
            else:
                job = self.kmk16_m_broacast(job)
        else:    
            i = Var('i', dtype=SHType.int32)
            job.scalar_set([0])
            if self.tensor_infos[1].src_layout in ["M"]:
                    attrs = {} #{'rdma_mode': 'broadcast'} if 'tile_n' in self.kn_for_tensor_list[1] else {}
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)

                    self.kernel_proxy.asset_barrier(k_ld1, [], [])
                    job._fn(k_ld1)


            with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)
                
                if self.tensor_infos[1].src_layout in ["M"]:
                    job.scalar_wait(False, [1])
                    job.scalar_set([2])
                else:
                    attrs = self._rdma_broadcast_attrs_for_in1()
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)
                    self.kernel_proxy.asset_barrier(k_ld1, [2], [1])
                    job._fn(k_ld1)
                

                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

            with job._if(self.vars[0] % self.tiling_units[0] != 0):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)

                if self.tensor_infos[1].src_layout in ["M"]:
                    job.scalar_wait(False, [1])
                    job.scalar_set([2])
                else:
                    attrs = self._rdma_broadcast_attrs_for_in1()
                    k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.REMAIN], attrs=attrs)
                    self.kernel_proxy.asset_barrier(k_ld1, [2], [1])
                    job._fn(k_ld1)


                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

        job.scalar_wait(False, [0])
        return job
    
    
    def kmk16_m_broacast(self, job):
        k = Var('k', dtype=SHType.int32)
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])

        attrs = self._rdma_broadcast_attrs_for_in1()
        k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)

        self.kernel_proxy.asset_barrier(k_ld1, [1], [0])
        job._fn(k_ld1)
        job.scalar_wait(False, [1])
        job.scalar_set([0])
        in1_l2_raw_addr = self.kn_for_tensor_list[2][1].addr

        with job._for(k, 0, k < self.tensor_infos[0].shape[0], 1):
        # with job._for(k, 0, k < 1, 1):
            in1_l2_addr = k * self.kn_for_tensor_list[2][1].shape[-1]*self.kn_for_tensor_list[2][1].ele_bytes +\
                          in1_l2_raw_addr

            self.kn_for_tensor_list[2][1].addr = in1_l2_addr
            
       

            with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):

                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)

                job.scalar_wait(False, [1])
                job.scalar_set([2])
                
                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)

                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)

            with job._if(self.vars[0] % self.tiling_units[0] != 0):
                k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                job._fn(k_ld0)

                job.scalar_wait(False, [1])
                job.scalar_set([2])

                k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
                self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                job._fn(k_vvv)

                k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
                self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                job._fn(k_sv)
                

        return job



    def var_kmk16_m_broacast(self, job):
        n = Var('n', dtype=SHType.int32)
        k = Var('k', dtype=SHType.int32)
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])

        in1_l2_raw_addr = self.kn_for_tensor_list[2][1].addr

        with job._for(n, 0, n < self.tensor_infos[0].shape[0]//16, 1):
            attrs = self._rdma_broadcast_attrs_for_in1()
            k_ld1 = self.kernel_proxy.load(self.kn_for_tensor_list[1], self.tensor_infos[1], [TilingStatus.NORMAL], attrs=attrs)

            self.kernel_proxy.asset_barrier(k_ld1, [1], [0])
            job._fn(k_ld1)
            job.scalar_wait(False, [1])
            job.scalar_set([0])
    
            with job._for(k, 0, k < 16, 1):
                in1_l2_addr = k * self.kn_for_tensor_list[2][1].shape[-1]*self.kn_for_tensor_list[2][1].ele_bytes +\
                              in1_l2_raw_addr

                self.kn_for_tensor_list[2][1].addr = in1_l2_addr

                with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):

                    k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
                    self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                    job._fn(k_ld0)

                    job.scalar_wait(False, [1])
                    job.scalar_set([2])
                    
                    k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)
                    self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                    job._fn(k_vvv)

                    k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.NORMAL])
                    self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                    job._fn(k_sv)

                with job._if(self.vars[0] % self.tiling_units[0] != 0):
                    k_ld0 = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
                    self.kernel_proxy.asset_barrier(k_ld0, [1], [0])
                    job._fn(k_ld0)

                    job.scalar_wait(False, [1])
                    job.scalar_set([2])

                    k_vvv = self.kernel_proxy.vvv(self.kn_for_tensor_list[2], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
                    self.kernel_proxy.asset_barrier(k_vvv, [3], [2])
                    job._fn(k_vvv)

                    k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[3], self.tensor_infos[-1], [TilingStatus.REMAIN])
                    self.kernel_proxy.asset_barrier(k_sv, [0], [3])
                    job._fn(k_sv)
            

        return job





class VSVScheduler(BaseScheduler):

    def __init__(self, tiling_units, vars, attrs: dict = {}, addr_gens=None, kn_for_tensor_list=[], tensor_infos=[]) -> None:
        super().__init__(tiling_units, vars, attrs, addr_gens, kn_for_tensor_list, tensor_infos)

    def pipeline(self):
        job = SHJob()
        job.set_addr_generator(self.addr_gens[0])
        job.set_addr_generator(self.addr_gens[-1])
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])
        with job._for(i, 0, i < (self.vars[0] // self.tiling_units[0]), 1):
            k_ld = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.NORMAL])
            self.kernel_proxy.asset_barrier(k_ld, [1], [0])
            job._fn(k_ld)

            k_vsv = self.kernel_proxy.vsv(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.NORMAL], attrs=self.attrs)
            self.kernel_proxy.asset_barrier(k_vsv, [2], [1])
            job._fn(k_vsv)

            k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[2], self.tensor_infos[-1], [TilingStatus.NORMAL])
            self.kernel_proxy.asset_barrier(k_sv, [0], [2])
            job._fn(k_sv)
        with job._if(self.vars[0] % self.tiling_units[0] != 0):
            k_ld = self.kernel_proxy.load(self.kn_for_tensor_list[0], self.tensor_infos[0], [TilingStatus.REMAIN])
            self.kernel_proxy.asset_barrier(k_ld, [1], [0])
            job._fn(k_ld)

            k_vsv = self.kernel_proxy.vsv(self.kn_for_tensor_list[1], self.tensor_infos[0], [TilingStatus.REMAIN], attrs=self.attrs)
            self.kernel_proxy.asset_barrier(k_vsv, [2], [1])
            job._fn(k_vsv)

            k_sv = self.kernel_proxy.store(self.kn_for_tensor_list[2], self.tensor_infos[-1], [TilingStatus.REMAIN])
            self.kernel_proxy.asset_barrier(k_sv, [0], [2])
            job._fn(k_sv)

        job.scalar_wait(False, [0])
        return job
