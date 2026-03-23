from AGOPS.utility import BufferType, L2


# yapf: disable
class TmpSpace(object):
    """ temporary buf space for task """
    def __init__(self,
                 ids      : int,
                 tmp_addr : int,
                 tmp_loc  : BufferType) -> None:
        self.id   : int        = ids
        self.addr : int        = tmp_addr
        self.loc  : BufferType = tmp_loc

    def __str__(self) -> str:
        s = '\n'
        s += f"space id : {self.id} \n"
        s += f"addr     : {hex(self.addr)}\n"
        s += f"location : {self.loc}"
        return s


class BufManager(object):
    def __init__(self,
                 unit_size   : int        = L2.L2_GROUP_SIZE,
                 base_offset : int        = 0,
                 buf_type    : BufferType = BufferType.L2) -> None:
        assert unit_size >= L2.L2_GROUP_SIZE, 'Buffer allocation unit size should bigger than L2 group size!'
        self.unit_size   : int        = unit_size
        self.base_offset : int        = base_offset
        self.buf_type    : BufferType = buf_type
        self.tmp_space_l : list       = []

    def alloc_space_seq(self, num):
        """ allocate the temporary buf space sequentially """
        each_space_size = 1 * self.unit_size    # TODO: support prefetch
        self.tmp_space_l = []
        for i in range(num):
            self.tmp_space_l.append(TmpSpace(i, self.base_offset + i * each_space_size, self.buf_type))
        return self.tmp_space_l

    def __str__(self) -> str:
        s = '\n'
        s += f"tmp_space_l  : {self.tmp_space_l}\n"
        s += f"buf_type     : {self.buf_type}\n"
        s += f"unit_size    : {hex(self.unit_size)}\n"
        s += f"base_offset  : {hex(self.base_offset)}"
        return s