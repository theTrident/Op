from AGOPS.utility import AddrGenerator, EngineName, partition_integer


class MHAGenerator(object):

    def __init__(self, i_list, o_list, rc) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.rc = rc
        self.k16 = 16

    def get_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_k_addr_gen_remap(self):
        len0 = 65535
        len1 = 1
        m1 = self.rc.normal_vars[1]
        str0 = m1 * self.rc.head_dim * self.i_list[1].ele_bytes
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[1].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_v_addr_gen_remap(self):
        len0 = 65535
        len1 = 1
        m2 = self.rc.normal_vars[2]
        str0 = m2 * self.rc.head_dim * self.i_list[2].ele_bytes
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 3, self.i_list[2].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_o_addr_generator(self, Head=1, is_standard = True):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            if is_standard:
                str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
            else:
                str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self, head, is_big = False):
        m0 = self.rc.normal_vars[0]
        m1 = self.rc.normal_vars[1]
        len0 = (self.rc.var_list[0] + m0 - 1) / m0
        len1 = head
        str0 = m0 * ((self.rc.var_list[0] + 63) / 64) * 64 * self.i_list[3].ele_bytes
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_addr_generators(self, Head, stage_flag = 0, page_prefill = True, casual_mask = True):
        q_addr_generator = self.get_q_addr_generator(int(Head))
        mask_addr_generator = self.get_mask_addr_generator(int(Head), False)
        o_addr_generator = self.get_o_addr_generator(int(Head))
        if page_prefill == True:
            k_addr_generator = None
            v_addr_generator = None
        else:
            k_addr_generator = self.get_k_addr_gen_remap()
            v_addr_generator = self.get_v_addr_gen_remap()
        s0_generators = [q_addr_generator, k_addr_generator, v_addr_generator, mask_addr_generator, o_addr_generator]
        return s0_generators


class SD3Generator(MHAGenerator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self, batch=1, if_broad_cast = True):
        if not if_broad_cast:
            len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]  # loop_q
            str0 = self.rc.normal_vars[1] * self.i_list[0].ele_bytes
            len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
            str1 = self.rc.normal_vars[0] * self.rc.var_list[2] * self.i_list[3].ele_bytes
            len2 = batch
            str2 = 0
            res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1, len2, 1], [str0, str1, str2, 0])
        else:
            len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]  # loop_q
            str0 = self.rc.normal_vars[1] * self.i_list[0].ele_bytes
            len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
            str1 = 0
            len2 = batch
            str2 = 0
            len3 = 1
            str3 = 0
            res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1, len2, len3], [str0, str1, str2, str3])
        return res

    def get_k_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]
        str0 = self.rc.normal_vars[1] * self.k16 * self.i_list[1].ele_bytes
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0
        len2 = Head
        str2 = self.rc.var_list[0] * 16 * self.i_list[1].ele_bytes
        len3 = 1
        str3 = 0
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[1].addr, 1, [len0, len1, len2, len3], [str0, str1, str2, str3])
        return res

    def get_v_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[2] - 1) // self.rc.normal_vars[2]
        str0 = self.rc.normal_vars[2] * self.k16 * self.i_list[2].ele_bytes
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0
        len2 = Head
        str2 = self.rc.var_list[0] * 16 * self.i_list[2].ele_bytes
        len3 = 1
        str3 = 0
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[2].addr, 1, [len0, len1, len2, len3], [str0, str1, str2, str3])
        return res

    def get_o_addr_generator(self, Head=1, is_standard = True):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_addr_generators(self, Head):
        q_addr_generator = self.get_q_addr_generator(int(Head))
        k_addr_generator = self.get_k_addr_generator(int(Head))
        v_addr_generator = self.get_v_addr_generator(int(Head))
        o_addr_generator = self.get_o_addr_generator(int(Head))
        s0_generators = [q_addr_generator, k_addr_generator, v_addr_generator, o_addr_generator]
        return s0_generators


class CrossGenerator(SD3Generator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_k_addr_generator(self, Head=1):
        len1 = Head
        str1 = self.rc.var_list[1] * self.k16 * self.i_list[2].ele_bytes
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = 0
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[1].addr, 1, [len0, len1, 1, 1], [str0, str1, 0, 0])
        return res

    def get_v_addr_generator(self, Head=1):
        len1 = Head
        str1 = self.rc.var_list[1] * self.k16 * self.i_list[2].ele_bytes
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = 0
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[2].addr, 1, [len0, len1, 1, 1], [str0, str1, 0, 0])
        return res


class DecodeGenerator:

    def __init__(self, i_list, o_list, head_dim) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.head_dim = head_dim
        self.mini_batch = 16
        self.batch = self.i_list[0].shape[-2]
        self.k16 = 16

    def get_io_addr_generator(self, input_or_output, head=1):
        len0 = self.batch // 16
        len1 = head
        if input_or_output:
            str0 = self.mini_batch * self.k16 * self.i_list[0].ele_bytes
            if isinstance(head, int):
                str1 = self.head_dim * self.batch * self.i_list[0].ele_bytes
            else:
                str1 = 0
                len1 = 1
            res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        else:
            str0 = self.mini_batch * self.k16 * self.o_list[0].ele_bytes
            if isinstance(head, int):
                str1 = self.head_dim * self.batch * self.o_list[0].ele_bytes
            else:
                str1 = 0
                len1 = 1
            res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res


class FAGenerator(SD3Generator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = Head
        str1 = 0
        if int(self.rc.heads[0]) == 1:
            str1 = self.rc.var_list[0] * self.rc.c16 * self.rc.i_size[0]
            res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        else:
            res = AddrGenerator(EngineName.rdma, 0, self.o_list[1].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_even_q_addr_generator(self, Head=1):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = Head
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 0, self.o_list[1].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_odd_q_addr_generator(self, Head=1):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[1]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = Head
        str1 = 0
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        offset = sz * self.k16 * self.o_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.o_list[1].addr + offset, 1, [len0, len1], [str0, str1])
        return res

    def get_even_o_addr_generator(self, Head=1, is_standard = True):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_odd_o_addr_generator(self, Head=1, is_standard = True):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[1]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        offset = sz * self.k16 * self.o_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr + offset, 1, [len0, len1], [str0, str1])
        return res

    def get_even_noc_addr_generator(self, Head=1, is_standard = True):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 1, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_odd_noc_addr_generator(self, Head=1, is_standard = True):
        sz = partition_integer(self.rc.var_list[0], 16, 2)[1]
        len0 = (sz + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.k16 * self.i_list[0].ele_bytes
        sz = partition_integer(self.rc.var_list[0], 16, 2)[0]
        offset = sz * self.k16 * self.o_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 1, self.o_list[0].addr + offset, 1, [len0, len1], [str0, str1])
        return res

    def get_even_odd_generators(self, Head):
        even_q_addr_generator = self.get_even_q_addr_generator(int(Head))
        odd_q_addr_generator = self.get_odd_q_addr_generator(int(Head))
        even_o_addr_generator = self.get_even_o_addr_generator(int(Head))
        odd_o_addr_generator = self.get_odd_o_addr_generator(int(Head))

        even_noc_addr_generator = self.get_even_noc_addr_generator(int(Head))
        odd_noc_addr_generator = self.get_odd_noc_addr_generator(int(Head))
        even_generators = [even_q_addr_generator, even_noc_addr_generator, even_o_addr_generator]
        odd_generators = [odd_q_addr_generator, odd_noc_addr_generator, odd_o_addr_generator]
        return even_generators, odd_generators


class MLAGenerator(object):

    def __init__(self, i_list, o_list, rc) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.rc = rc
        self.k16 = 16

    def get_rope_q_addr_generator(self, head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = head
            str1 = self.rc.var_list[0] * self.rc.head_dims[2] * self.i_list[2].ele_bytes
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[2].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_nope_q_addr_generator(self, head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = head
            str1 = self.rc.var_list[0] * self.rc.head_dims[0] * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_o_addr_generator(self, head=1, is_standard = True):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = head
            if is_standard:
                str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
            else:
                str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self, head):
        m0 = self.rc.normal_vars[0]
        m1 = self.rc.normal_vars[1]
        len3 = 1
        len2 = head
        len1 = (self.rc.var_list[0] + m0 - 1) / m0
        len0 = (self.rc.var_list[1] + m1 - 1) / m1
        str3 = 0
        str2 = self.rc.var_list[0] * self.rc.var_list[1] * self.i_list[3].ele_bytes
        str1 = m0 * self.rc.var_list[1] * self.i_list[3].ele_bytes
        str0 = m1 * self.i_list[3].ele_bytes
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[4].addr, 1, [len0, len1, len2, len3], [str0, str1, str2, str3])
        return res

    def get_addr_generators(self, head):
        rope_q_addr_generator = self.get_rope_q_addr_generator(int(head))
        nope_q_addr_generator = self.get_nope_q_addr_generator(int(head))
        mask_addr_generator = self.get_mask_addr_generator(int(head))
        return [nope_q_addr_generator, rope_q_addr_generator, mask_addr_generator]


class MHARoundGenerator(MHAGenerator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = 1
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_o_addr_generator(self):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = 1
        str1 = 0
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self):
        m0 = self.rc.normal_vars[0]
        len1 = 1
        len0 = (self.rc.var_list[0] + m0 - 1) / m0
        str1 = 0
        str0 = m0 * self.rc.var_list[2] * self.i_list[3].ele_bytes
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_addr_generators(self, head):
        q_addr_generator = self.get_q_addr_generator()
        mask_addr_generator = self.get_mask_addr_generator()
        o_addr_generator = self.get_o_addr_generator()
        return [q_addr_generator, None, None, mask_addr_generator, o_addr_generator]


class GQARoundGenerator(MHAGenerator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, head):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = head
        str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_o_addr_generator(self, head):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = head
        str1 = self.rc.var_list[0] * self.rc.head_dim * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self, head):
        m0 = self.rc.normal_vars[0]
        m1 = self.rc.normal_vars[1]
        len1 = (self.rc.var_list[0] + m0 - 1) // m0
        len0 = (self.rc.var_list[1] + m1 - 1) // m1
        str1 = m0 * self.rc.var_list[2] * self.i_list[3].ele_bytes
        str0 = m1 * self.i_list[3].ele_bytes
        len2 = head
        str2 = 0
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1, len2, 1], [str0, str1, str2, 0])
        return res

    def get_k_addr_generator(self, head):
        len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]
        str0 = self.rc.normal_vars[1] * self.k16 * self.i_list[1].ele_bytes
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0
        len2 = head
        str2 = self.rc.var_list[1] * self.k16 * self.i_list[1].ele_bytes
        len3 = 1
        str3 = 0
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[1].addr, 1, [len0, len1, len2, len3], [str0, str1, str3, str3])
        return res

    def get_v_addr_generator(self, head):
        len0 = (self.rc.var_list[1] + self.rc.normal_vars[2] - 1) // self.rc.normal_vars[2]
        str0 = self.rc.normal_vars[2] * self.k16 * self.i_list[2].ele_bytes
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0
        len2 = head
        str2 = self.rc.var_list[1] * self.k16 * self.i_list[2].ele_bytes
        len3 = 1
        str3 = 0
        res = AddrGenerator(EngineName.rdma, 3, self.i_list[2].addr, 1, [len0, len1, len2, len3], [str0, str1, str3, str3])
        return res

    def get_addr_generators(self, head):
        q_addr_generator = self.get_q_addr_generator(head)
        mask_addr_generator = self.get_mask_addr_generator(head)
        o_addr_generator = self.get_o_addr_generator(head)
        k_addr_generator = self.get_k_addr_generator(head)
        v_addr_generator = self.get_v_addr_generator(head)
        return [q_addr_generator, k_addr_generator, v_addr_generator, mask_addr_generator, o_addr_generator]


class GQAAllRoundGenerator(GQARoundGenerator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, head):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = 1
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_o_addr_generator(self, head):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = 1
        str1 = 0
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_mask_addr_generator(self, head):
        m0 = self.rc.normal_vars[0]
        m1 = self.rc.normal_vars[1]
        len1 = (self.rc.var_list[0] + m0 - 1) / m0
        len0 = (self.rc.var_list[1] + m1 - 1) / m1
        str1 = m0 * self.rc.var_list[2] * self.i_list[3].ele_bytes
        str0 = m1 * self.i_list[3].ele_bytes
        len2 = 1
        str2 = 0
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[3].addr, 1, [len0, len1, len2, 1], [str0, str1, str2, 0])
        return res

    def get_addr_generators(self, head):
        q_addr_generator = self.get_q_addr_generator(head)
        mask_addr_generator = self.get_mask_addr_generator(head)
        o_addr_generator = self.get_o_addr_generator(head)
        return [q_addr_generator, None, None, mask_addr_generator, o_addr_generator]


class FAMaskGenerator(FAGenerator):

    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        len1 = Head
        str1 = 0
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_k_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]
        str0 = self.rc.normal_vars[1] * self.i_list[1].ele_bytes * 16
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0

        res = AddrGenerator(EngineName.rdma, 1, self.i_list[1].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_v_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]
        str0 = self.rc.normal_vars[1] * self.i_list[1].ele_bytes * 16
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = 0

        res = AddrGenerator(EngineName.rdma, 2, self.i_list[2].addr, 1, [len0, len1], [str0, str1])
        return res


class DecodeMLAGenerator:

    def __init__(self, i_list, o_list, head) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.mini_batch = 16
        self.head = head

    def get_io_addr_generator(self, input_or_output, tensor, idx):
        tile_num, hk, batch, lh = tensor.shape
        len0 = batch // 16
        len1 = self.head
        str1 = hk // self.head * batch * lh * tensor.ele_bytes
        str0 = self.mini_batch * lh * tensor.ele_bytes
        if input_or_output:
            res = AddrGenerator(EngineName.rdma, idx, self.i_list[idx].addr, 1, [len0, len1], [str0, str1])
        else:
            res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res
    

class  MLFAGenerator(FAGenerator):
    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_nope_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.rc.head_dim[0] * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.rdma, 0, self.i_list[0].addr, 1, [len0, len1], [str0, str1])
        return res
    
    def get_rope_q_addr_generator(self, Head=1):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]  # loop_q
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[1].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.rc.head_dim[1] * self.i_list[1].ele_bytes
        res = AddrGenerator(EngineName.rdma, 1, self.i_list[1].addr, 1, [len0, len1], [str0, str1])
        return res
    

    def get_mask_addr_generator(self, head=1, if_broad_cast = True):
        len0 = (self.rc.var_list[1] + self.rc.normal_vars[1] - 1) // self.rc.normal_vars[1]  # loop_q
        str0 = self.rc.normal_vars[1] * self.i_list[0].ele_bytes
        len1 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str1 = self.rc.normal_vars[0] * self.rc.var_list[2] * self.i_list[3].ele_bytes
        len2 = head
        str2 = 0
        res = AddrGenerator(EngineName.rdma, 2, self.i_list[4].addr, 1, [len0, len1, len2, 1], [str0, str1, str2, 0])
        return res

    def get_o_addr_generator(self, Head=1, is_standard = True):
        len0 = (self.rc.var_list[0] + self.rc.normal_vars[0] - 1) // self.rc.normal_vars[0]
        str0 = self.rc.normal_vars[0] * self.k16 * self.i_list[0].ele_bytes
        if Head == 1:
            len1 = 1
            str1 = 0
        else:
            len1 = Head
            str1 = self.rc.var_list[0] * self.rc.head_dim[0] * self.i_list[0].ele_bytes
        res = AddrGenerator(EngineName.wdma, 0, self.o_list[0].addr, 1, [len0, len1], [str0, str1])
        return res

    def get_addr_generators(self, Head):
        nope_q_addr_generator = self.get_nope_q_addr_generator(int(Head))
        rope_q_addr_generator = self.get_rope_q_addr_generator(int(Head))
        mask_addr_generator = self.get_mask_addr_generator(int(Head))
        o_addr_generator = self.get_o_addr_generator(int(Head))
        s0_generators = [nope_q_addr_generator, rope_q_addr_generator, mask_addr_generator, o_addr_generator]
        return s0_generators

class FANoRoundGenerator(GQARoundGenerator):
    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_addr_generators(self, head):
        q_addr_generator = self.get_q_addr_generator(head)
        mask_addr_generator = self.get_mask_addr_generator(head)
        o_addr_generator = self.get_o_addr_generator(head)
        k_addr_generator = self.get_k_addr_generator(head)
        v_addr_generator = self.get_v_addr_generator(head)
        return [q_addr_generator, k_addr_generator, v_addr_generator, mask_addr_generator, o_addr_generator]


class FAStepGenerator(GQARoundGenerator):
    def __init__(self, i_list, o_list, rc) -> None:
        super().__init__(i_list, o_list, rc)

    def get_addr_generators(self, head):
        q_addr_generator = self.get_q_addr_generator(head)
        mask_addr_generator = self.get_mask_addr_generator(head)
        o_addr_generator = self.get_o_addr_generator(head)
        k_addr_generator = self.get_k_addr_generator(head)
        v_addr_generator = self.get_v_addr_generator(head)
        return [q_addr_generator, k_addr_generator, v_addr_generator, mask_addr_generator, o_addr_generator]
