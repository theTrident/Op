from AGOPS.utility import L2, AddrGenerator, EngineName, map_of_bytes_width


class DynamicRemapCells(object):

    def __init__(self, head_dims, i_size, o_size, heads, batch) -> None:
        self.head_dims = head_dims
        self.core_strides = L2.L2_SIZE // L2.DMA_UNITS
        self.k16 = 16
        self.n16 = 16
        self.i_size = i_size
        self.o_size = o_size
        self.heads = heads
        self.batch = batch

    def get_q_l2_dst_strides(self, head, batch_size = 16):
        len0 = L2.CORE_NUM
        len1 = int(self.head_dims[0] * head) // self.k16
        len2 = 1
        len3 = 1
        str0 = self.core_strides
        str1 = self.k16 * self.n16 * self.i_size[0] // L2.CORE_NUM // L2.DMA_UNITS
        str2 = 0
        str3 = 0
        strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def get_q_tcm_src_strides(self, head, batch):
        len0 = 16 * self.k16 * self.i_size[0] // L2.DMA_UNITS
        len1 = int(self.head_dims[0] * head) // self.k16
        len2 = 1
        len3 = 1
        str0 = 1
        str1 = batch * self.k16 * self.i_size[0] // L2.DMA_UNITS
        str2 = 0
        str3 = 0
        strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def get_addr_generator(self, addr, input_or_output = True, head=1):
        len0 = 32
        len1 = 1
        str0 = 16 * self.k16 * self.i_size[0]
        str1 = 0
        engine_type = EngineName.rdma if input_or_output else EngineName.wdma
        if head != 1:
            len1 = 32
            str1 = 16 * self.k16 * self.i_size[0]
            len0 = head
            str0 = self.head_dims[0] * 16 * self.i_size[0]
        addr_generator = AddrGenerator(engine_type, 0, addr, first_flag=1, length=[len0, len1], stride=[str0, str1])

        return addr_generator

    def get_k_l2_src_strides(self, L, head):
        len0 = self.head_dims[0] * self.n16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, L, 1, 1], [1, len0 * head, 0, 0]]
        return strides

    def get_k_l2_dst_strides(self, L):
        len2 = self.head_dims[0] // 16 * L
        strides = [[L2.CORE_NUM, len2, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def get_v_l2_dst_strides(self, L):
        len3 = L
        str3 = 1
        len2 = self.head_dims[0] // 16
        str2 = L
        len1 = L2.CORE_NUM
        str1 = self.core_strides
        strides = [[len1, len2, len3, 1], [str1, str2, str3, 0]]
        return strides

    def get_transpose_strides(self, head):
        len0 = self.k16 * self.i_size[0] // L2.DLT_UNITS
        str0 = 1
        len1 = head * self.head_dims[0] // self.k16
        str1 = 4 * len0
        len2 = 4
        str2 = len0
        len3 = 1
        str3 = 0
        strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def get_wr_strides(self, head):
        len0 = 4 * self.k16 * self.o_size[0] // L2.DMA_UNITS
        str0 = 1
        len2 = head * self.head_dims[0] // self.k16
        str2 = len0
        len1 = L2.CORE_NUM
        str1 = self.core_strides
        len3 = 1
        str3 = 0
        strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def get_mm_dst_strides(self, ele_bytes, is_normal, batch_size, total_len, real_len):
        '''
        wi_unit0 = batch // 4, wi_unit1 = L
        '''
        dtype_stride = map_of_bytes_width[ele_bytes]
        if is_normal[0] == 0 and is_normal[1] == 0:
            wi_unit0 = (batch_size // L2.CORE_NUM)
            wi_unit1 = real_len * 16
            wi_unit2 = 256
        elif is_normal[0] == 0 and is_normal[1] == 1:
            wi_unit0 = (batch_size // L2.CORE_NUM)
            wi_unit1 = (real_len * 16)
            wi_unit2 = ((real_len * 16) % 256)
        elif is_normal[0] == 0 and is_normal[1] == 2:
            wi_unit0 = (batch_size // L2.CORE_NUM)
            wi_unit1 = (total_len * 16)
            wi_unit2 = (total_len * 16)
        strides = [[wi_unit0, 1, wi_unit2 // 16, 1], [wi_unit1 * dtype_stride // L2.TENSOR_UNITS, 0, self.k16 * dtype_stride // L2.TENSOR_UNITS, 0]]
        return strides

    def get_mm_dst_strides_v2(self, ele_bytes, batch_size, real_head_dim = 128):
        '''
        wi_unit0 = batch // 4, wi_unit1 = L, (m, 128) -> (8, m, 16)
        '''
        dtype_stride = map_of_bytes_width[ele_bytes]
        wi_unit0 = (batch_size // L2.CORE_NUM)
        wi_unit1 = self.head_dims[0]
        wi_unit2 = real_head_dim
        strides = [[wi_unit0, 1, wi_unit2 // 16, 1], [wi_unit1 * dtype_stride // L2.TENSOR_UNITS, 0, self.k16 * dtype_stride // L2.TENSOR_UNITS, 0]]
        return strides

    def get_vector_tensor_strides(self, batch_size, var, head=None):

        w0 = batch_size // L2.CORE_NUM
        w1 = var

        len0 = self.n16 * self.i_size[0] // L2.VECTOR_UNITS
        len1 = w1
        len2 = w0

        str1 = w0 * batch_size * self.k16 * self.i_size[0] // L2.VECTOR_UNITS
        str2 = self.n16 * self.i_size[0] // L2.VECTOR_UNITS
        if head:
            len3 = head
            str3 = w0 * w1 * self.i_size[2] * self.n16 // L2.VECTOR_UNITS
        else:
            len3 = 1
            str3 = 0
        strides = [[len0, len1, len2, len3], [1, str1, str2, str3]]

        return strides