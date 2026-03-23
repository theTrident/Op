import math
import numpy as np
from AGOPS.utility.task import Expr


class RemapCell(object):
    """ (x, yi, z) -> (x, yo, z) or (x, yi) -> (x, yo)
        Reshape input to (x, yi, z) or (x, yi) before provided.
        Operate on y axis.
        The rightmost axis is usually operate_units align.
    """

    def __init__(self, ele_bytes, operate_units=16, inst_limit=0xffff) -> None:
        if isinstance(ele_bytes, str):
            self.ele_bytes = ele_bytes[ele_bytes]
        elif isinstance(ele_bytes, int):
            self.ele_bytes = ele_bytes
        else:
            assert 0, "ele_bytes use wrong type!"
        self.operate_units = operate_units
        self.mem16_align = int(self.operate_units / self.ele_bytes)
        self.inst_limit = inst_limit
        self.inst_limit_of_len = 0xffff
        self.inst_limit_of_str = 0xffffffff

    def eliminates_useless_param(self, strides):
        # Eliminates str=1 len=1
        # strides = [[len 0 - 3], [str 0 - 3]]
        if strides is None:
            return None
        else:
            len_list = list(strides[0])
            str_list = list(strides[1])
            for i in range(len(len_list)):
                while str_list[i] == 1 and len_list[i] == 1:
                    len_list.pop(i)
                    len_list.append(1)
                    str_list.pop(i)
                    str_list.append(0)
            return strides

    def is_linear_or_not(self, strides):
        # if strides is linear, return True. Else return False.
        # strides = [[len 0 - 3], [str 0 - 3]]
        if strides is None or strides == [[], []]:
            return True
        else:
            is_linear = False
            len0, len1, len2, len3 = strides[0]
            str0, str1, str2, str3 = strides[1]
            if len3 == 1:
                if len2 == 1:
                    if len1 == 1:
                        if len0 == 1:
                            is_linear = True
                        elif str0 == 1 or str0 == 0:
                            is_linear = True
                    elif str1 == str0 * len0:
                        is_linear = True
                elif str2 == str1 * len1:
                    if str1 == str0 * len0:
                        is_linear = True
            elif str3 == str2 * len2:
                if str2 == str1 * len1:
                    if str1 == str0 * len0:
                        return True
            return is_linear

    def limit_check(self, strides):
        # assert len([*filter(lambda x: x > self.inst_limit_of_len, strides[0])
        #             ]) == 0, f'{strides[0]}'
        # assert len([*filter(lambda x: x > self.inst_limit_of_str, strides[1])
        #             ]) == 0, f'{strides[1]}'
        return strides

    def check_strides(self, strides):
        # strides = [len list, str list]
        if strides is None:
            return None
        else:
            strides = self.eliminates_useless_param(strides)
            # if strides is linear, return None. Else return strides.
            return None if self.is_linear_or_not(strides) else self.limit_check(strides)

    def rebuild_strides_list(self, strides_list):
        if strides_list is None:
            return [[], []]
        elif len(strides_list) == 2:
            return [[], []] if self.check_strides(strides_list) is None else strides_list
        elif len(strides_list) == 4:
            remap_list_ = [self.check_strides(strides_list[0]), self.check_strides(strides_list[1])]
            for i in range(len(remap_list_)):
                if remap_list_[i] is None:
                    remap_list_[i] = [[], []]
            return remap_list_

    def tile(self, ishape, oshape):
        # (x, y_in, z) -> (x, y_repeats, z)  processing 1 axis once
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]
        assert ishape[0] == oshape[0] and ishape[2] == oshape[2]
        assert ishape[2] % self.mem16_align == 0

        repeats = int(yo / yi)

        src_str0 = 1
        src_len0 = int(z * yi / self.mem16_align)
        src_str1 = 0
        src_len1 = repeats
        src_str2 = src_len0
        if x > self.inst_limit:
            loop0 = math.ceil(x / self.inst_limit)
            while (x % loop0) != 0:
                loop0 += 1
            loop1 = int(x / loop0)
        else:
            loop0 = x
            loop1 = 1
        src_len2 = loop0
        src_str3 = src_str2 * src_len2
        src_len3 = loop1

        strides = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3]]
        return self.rebuild_strides_list(strides)

    def pad(self, ishape, oshape):
        # (x, y_in, z) -> (x, y_pad, z)
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]
        # assert ishape[0] == oshape[0] and ishape[2] == oshape[2]
        # assert ishape[2] % self.mem16_align == 0

        yi_z = yi * z * self.ele_bytes
        yo_z = yo * z * self.ele_bytes

        dst_str0 = 1
        dst_len0 = yi_z // self.operate_units
        dst_str1 = yo_z // self.operate_units
        dst_len1 = x
        dst_str2 = 0
        dst_len2 = 1
        dst_str3 = 0
        dst_len3 = 1

        strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]
        return strides_list

    def imm_gen(self, ishape, oshape):
        # (x, 1, z) -> (x, y_pad - y_in, z)
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]

        yi_z = yi * z * self.ele_bytes
        yo_z = yo * z * self.ele_bytes

        dst_str0 = 1
        dst_len0 = (yo_z - yi_z) // self.operate_units
        dst_str1 = yo_z // self.operate_units
        dst_len1 = x
        dst_str2 = 1
        dst_len2 = 0
        dst_str3 = 0
        dst_len3 = 1

        strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]
        addr_offset = yi_z
        strides_list.append([addr_offset, 1, 1])

        return strides_list  # [[dst_len], [dst_str], [addr_offset, img_size, img_len]]

    def slicer(self, ishape, oshape, steps):
        # (x, y_in, z) -> (x, y_slice, z)
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]
        # assert ishape[0] == oshape[0] and ishape[2] == oshape[2]

        # x -> x1
        yi_z = yi * z  #y1
        # x_yo = x * yo  #x
        yo_z = yo * z  #y0
        # z -> y
        # assert yi_z % self.mem16_align == 0
        # assert yo_z % self.mem16_align == 0

        if steps == 1 and z * self.ele_bytes * (yo_z // z) // self.operate_units <= self.inst_limit:
            src_str0 = 1
            src_len0 = z * self.ele_bytes * (yo_z // z) // self.operate_units
            src_str1 = yi_z * self.ele_bytes // self.operate_units
            src_len1 = x
            src_str2 = 0
            src_len2 = 1
            src_str3 = 0
            src_len3 = 1
        elif z * self.ele_bytes // self.operate_units > self.inst_limit:
            loop = math.ceil(z * self.ele_bytes / self.operate_units) // self.inst_limit
            i = 0
            while z * self.ele_bytes // self.operate_units % (loop + i):
                i += 1
            loop += i
            src_str0 = 1
            src_len0 = z * self.ele_bytes // (self.operate_units * loop)
            src_str1 = src_str0 * src_len0
            src_len1 = loop
            src_str2 = z * steps * self.ele_bytes // self.operate_units
            src_len2 = yo_z // z
            src_str3 = yi_z * self.ele_bytes // self.operate_units
            src_len3 = x
        else:
            src_str0 = 1
            src_len0 = z * self.ele_bytes // self.operate_units
            src_str1 = z * steps * self.ele_bytes // self.operate_units
            src_len1 = yo_z // z
            src_str2 = yi_z * self.ele_bytes // self.operate_units
            src_len2 = x
            src_str3 = 0
            src_len3 = 1

        strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3]]
        # strides_list = self.rebuild_strides_list(strides_list)
        # strides_list.append(z * self.ele_bytes)

        return strides_list  # [[src_len], [src_str], offset]

    def depad(self, ishape, oshape):
        # (x, y_in, z) -> (x, y_depad, z)
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]
        # assert ishape[0] == oshape[0] and ishape[2] == oshape[2]
        # assert ishape[2] % self.mem16_align == 0

        # yo_z = yo * z
        # depad_width = yi - yo

        # src_str0 = 1
        # src_len0 = int(yo_z / self.mem16_align)
        # src_str1 = int(yo_z / self.mem16_align + depad_width * yo / self.mem16_align)
        # src_len1 = x
        # src_str2 = 0
        # src_len2 = 1
        # src_str3 = 0
        # src_len3 = 1

        # strides_list = [[src_str0, src_str1, src_str2, src_str3], [src_len0, src_len1, src_len2, src_len3]]

        strides_list = self.slicer(ishape, oshape, 1)

        return strides_list  # [[src_len], [src_str], offset]

    def split(self, ishape, oshape):
        # (x, y_in, z) -> (x, y_split_i, z)
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]
        assert ishape[0] == oshape[0] and ishape[2] == oshape[2]
        assert ishape[2] % self.mem16_align == 0

        strides_list = self.slicer(ishape, oshape, 1)

        return strides_list  # [[src_len], [src_str], offset]

    def concat(self, ishape, oshape):
        # (x, y_in_i * z) -> (x, y_concat * z)
        x = ishape[0]
        yi_z = ishape[1] * self.ele_bytes
        yo_z = oshape[1] * self.ele_bytes

        dst_str0 = 1
        dst_len0 = yi_z // self.operate_units
        dst_str1 = yo_z // self.operate_units
        dst_len1 = x
        dst_str2 = 0
        dst_len2 = 1
        dst_str3 = 0
        dst_len3 = 1

        strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]

        return strides_list  # [[dst_len], [dst_str]]

    def trans_021(self, ishape, oshape):
        # (x, y, z_16) -> (x, z, y_16)

        ishape0 = ishape[0]
        ishape1 = ishape[1]
        ishape1_16 = oshape[2]
        ishape2 = oshape[1]
        ishape2_16 = ishape[2]
        ishape1_quo = int(ishape1_16 / self.mem16_align)
        ishape2_quo = int(ishape2_16 / self.mem16_align)

        # Transpose + Pad B: ABC'C16 → AC'C16B'B16
        src_str0 = ishape2_quo
        src_len0 = ishape1_16
        src_str1 = 1
        src_len1 = ishape2_quo
        src_str2 = ishape1 * ishape2_quo
        src_len2 = ishape0
        src_str3 = 0
        src_len3 = 1

        dst_str0 = ishape1_quo
        dst_len0 = self.mem16_align
        dst_str1 = 1
        dst_len1 = ishape1_quo
        dst_str2 = ishape1_16
        dst_len2 = ishape2_quo
        dst_str3 = ishape1_quo * ishape2
        dst_len3 = ishape0
        # TODO: warning: last move will overflow the size of shape

        strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3], [dst_len0, dst_len1, dst_len2, dst_len3],
                        [dst_str0, dst_str1, dst_str2, dst_str3]]
        # return self.rebuild_strides_list(
        #     strides_list)  # [[src_len], [src_str], [dst_len], [dst_str]]
        return strides_list

    def trans_0213(self, ishape, mode='src'):
        # (x, y1, y2, z) -> (x, y2, y1, z)
        x = ishape[0]
        yi1 = ishape[1]
        yi2 = ishape[2]
        z = ishape[3]
        assert ishape[3] % self.mem16_align == 0

        z_quo = z // self.mem16_align

        if mode == 'src':
            src_str0 = 1
            src_len0 = z_quo
            src_str1 = z_quo * yi2
            src_len1 = yi1
            src_str2 = z_quo
            src_len2 = yi2
            if x != 1:
                src_str3 = yi1 * yi2 * z_quo
                src_len3 = x
            else:
                src_str3 = 0
                src_len3 = 1
            strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3]]
        elif mode == 'dst':
            dst_str0 = 1
            dst_len0 = z_quo
            dst_str1 = z_quo * yi1
            dst_len1 = yi2
            dst_str2 = z_quo
            dst_len2 = yi1
            if x != 1:
                dst_str3 = yi1 * yi2 * z_quo
                dst_len3 = x
            else:
                dst_str3 = 0
                dst_len3 = 1
            strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]

        # return self.rebuild_strides_list(strides_list)
        return strides_list

    def trans_0213_pad1(self, ishape):
        # (x, y1, y2, z) -> (x, y2, y1pad, z)
        x = ishape[0]
        yi1 = ishape[1]
        yi1_pad = math.ceil(yi1 / self.operate_units) * self.operate_units
        yi2 = ishape[2]
        z = ishape[3]
        assert ishape[3] % self.mem16_align == 0
        z_quo = int(z / self.mem16_align)

        dst_str0 = 1
        dst_len0 = z_quo
        dst_str1 = yi1_pad * z_quo
        dst_len1 = yi2
        dst_str2 = z_quo
        dst_len2 = yi1
        dst_str3 = yi1_pad * yi2 * z_quo
        dst_len3 = x

        strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]
        return self.rebuild_strides_list(strides_list)

    def trans_20314(self, ishape, mode='src'):
        # (y0, y1, y2, y3, self.operate_units) -> (y2, y0, y3, y1, self.operate_units)
        yi0 = ishape[0]
        yi1 = ishape[1]
        yi2 = ishape[2]
        yi3 = ishape[3]
        z = ishape[4]
        assert ishape[4] == self.mem16_align, f'Only support z = {self.mem16_align}'

        z_quo = int(z / self.mem16_align)

        if mode == 'src':
            src_str0 = yi2 * yi3
            src_len0 = yi1
            src_str1 = 1
            src_len1 = yi3
            src_str2 = yi1 * yi2 * yi3
            src_len2 = yi0
            src_str3 = yi3
            src_len3 = yi2
            strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3]]
        elif mode == 'dst':
            dst_str0 = yi1
            dst_len0 = yi3
            dst_str1 = yi0 * yi3 * yi1
            dst_len1 = yi2
            dst_str2 = 1
            dst_len2 = yi1
            dst_str3 = yi3 * yi1
            dst_len3 = yi0
            strides_list = [[dst_len0, dst_len1, dst_len2, dst_len3], [dst_str0, dst_str1, dst_str2, dst_str3]]
        return self.rebuild_strides_list(strides_list)

    def trans_031425(self, ishape, mode='src'):
        # (y0, y1, y2, y3, y4, self.operate_units) -> (y0, y3, y1, y4, y2, self.operate_units)
        yi0 = ishape[0]
        yi1 = ishape[1]
        yi2 = ishape[2]
        yi3 = ishape[3]
        yi4 = ishape[4]
        yi5 = ishape[5]
        assert ishape[5] == self.mem16_align, f'Only support z = {self.mem16_align}'

        strides_list = self.trans_0213((yi0 * yi1, yi2, yi3 * yi4, yi5), 'src')
        strides_list.extend(self.trans_0213((yi0, yi1, yi3, yi4 * yi2 * yi5), 'dst'))
        return strides_list

    def trans_1032(self, ishape, oshape):
        # (n, x, y_16, z_16) -> (x, n, z_16, y_16)

        ishape0 = ishape[0]
        ishape1 = ishape[1]
        ishape2_16 = ishape[2]
        ishape3_16 = ishape[3]
        ishape2_quo = int(ishape2_16 / self.mem16_align)
        ishape3_quo = int(ishape3_16 / self.mem16_align)

        # ABC'C16D'D16 -> BC'AD'C16D16
        src_str0 = ishape3_quo
        src_len0 = self.mem16_align
        src_str1 = 1
        src_len1 = ishape2_quo
        src_str2 = ishape1 * ishape2_16 * ishape3_quo
        src_len2 = ishape0
        src_str3 = ishape3_quo * self.mem16_align
        src_len3 = ishape1 * ishape2_quo

        # BC'AD'D16C16 -> BAD'D16C'C16
        dst_str0 = ishape2_quo
        dst_len0 = ishape0 * ishape3_16
        dst_str1 = 1
        dst_len1 = ishape2_quo
        dst_str2 = ishape0 * ishape3_16 * ishape2_quo
        dst_len2 = ishape1
        dst_str3 = 0
        dst_len3 = 1

        strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3], [dst_len0, dst_len1, dst_len2, dst_len3],
                        [dst_str0, dst_str1, dst_str2, dst_str3]]
        return strides_list

    def trans_3402516(self, ishape, oshape):
        # (ph, pw, c', batch, h, w, c16) --> (batch, h, ph, pw, c', w, c16) --> (batch, h, ph, c', w, pw, c16)
        Ph = ishape[0]
        Pw = ishape[1]
        C_ = ishape[2]
        B = ishape[3]
        H = ishape[4]
        W = ishape[5]
        C16 = ishape[6]

        # (ph, pw, c', batch, h, w, c16) --> (batch, h, ph, pw, c', w, c16)
        src_str0 = 1
        src_len0 = W * C16 // self.mem16_align
        src_str1 = B * H * W * C16 // self.mem16_align
        src_len1 = Ph * Pw * C_
        src_str2 = W * C16 // self.mem16_align
        src_len2 = B * H
        src_str3 = 0
        src_len3 = 1

        # (batch, h, ph, pw, c', w, c16) --> (batch, h, ph, c', w, pw, c16)
        dst_str0 = 1
        dst_len0 = C16 // self.mem16_align
        dst_str1 = Pw * C16 // self.mem16_align
        dst_len1 = C_ * W
        dst_str2 = C16 // self.mem16_align
        dst_len2 = Pw
        dst_str3 = C_ * W * Pw * C16 // self.mem16_align
        dst_len3 = B * H * Ph

        strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3], [dst_len0, dst_len1, dst_len2, dst_len3],
                        [dst_str0, dst_str1, dst_str2, dst_str3]]
        return strides_list

    def gather(self, ishape, oshape):
        # (x, y, z) -> (x, y_gather, z)
        # z must be self.operate_units align
        x = ishape[0]
        yi = ishape[1]
        yo = oshape[1]
        z = ishape[2]

        # assert z % self.mem16_align == 0
        z_Byte = z // self.mem16_align
        src_str0 = 1
        src_len0 = z_Byte
        src_str1 = z_Byte
        src_len1 = yo
        if not isinstance(x, Expr) and x == 1:
            src_str2 = 0
            src_len2 = 1
        else:
            src_str2 = z_Byte * yi
            src_len2 = x
        src_str3 = 0
        src_len3 = 1

        # if not isinstance(z_Byte, Expr) and z_Byte == 1:
        #     src_str0 = src_str1
        #     src_len0 = src_len1
        #     src_str1 = src_str2
        #     src_len1 = src_len2
        #     src_str2 = src_str3
        #     src_len2 = src_len3

        strides_list = [[src_len0, src_len1, src_len2, src_len3], [src_str0, src_str1, src_str2, src_str3]]
        strides = self.limit_check(strides_list)
        return strides

    def tcm_core_split(self, shape, core_size, core_num):
        # (K', M, K16) -> (K'//CORE_NUM,M,K16) every core
        strides = [
            [
                (np.prod(shape) * self.ele_bytes // core_num) // self.operate_units,
                core_num,
                1,
                1,
            ],
            [
                1,
                core_size // self.operate_units,
                0,
                0,
            ],
        ]
        return strides

    def resize_near_hc0wc16(self, ishape, oshape):
        N = ishape[0]
        C_ = ishape[2] * self.ele_bytes
        Hi = ishape[1]
        Wi = ishape[3]
        Ho = oshape[1]
        Wo = oshape[3]
        scales = int(Ho / Hi)
        remap_list = [[[scales, Wi * C_, scales, N * Hi], [0, 1, 0, Wi * C_]],
                      [[scales, 2, C_ * Wi, N * Hi * scales], [2, 1, 2 * scales, C_ * Wi * 2 * scales]]]
        return remap_list  # [[[src_len], [src_str]], [[dst_len], [dst_str]]]


class JigsawCell(RemapCell):

    def __init__(self, ele_bytes, inst_limit=0xffff) -> None:
        super().__init__(ele_bytes, inst_limit)

    def jigsaw_4d(self, whole_shape, tile_shape):
        # tiling/splice n x y z
        # if tile_shape == whole_shape:
        #     return None
        n, x, y, z = whole_shape
        n_tile, x_tile, y_tile, z_tile = tile_shape
        assert z % self.mem16_align == 0 and z_tile % self.mem16_align == 0

        str0 = 1
        len0 = int(z_tile / self.mem16_align)
        str1 = int(z / self.mem16_align)
        len1 = y_tile
        str2 = int(z * y / self.mem16_align)
        len2 = x_tile
        str3 = int(z * y * x / self.mem16_align)
        len3 = n_tile

        if len3 == 1:
            str3 = 0
            if len2 == 1:
                str2 = 0
                if len1 == 1:
                    str1 = 0

        remap_list = [[str0, str1, str2, str3], [len0, len1, len2, len3]]
        return remap_list  # [[str], [len]]

    def jigsaw_5d(self, whole_shape, tile_shape):
        # tiling/splice n x y z, cannot tiling cm(C4 C16)
        # if tile_shape == whole_shape:
        #     return None
        n, x, y, z, cm = whole_shape
        n_tile, x_tile, y_tile, z_tile, cm = tile_shape
        assert z * cm % self.mem16_align == 0 and z_tile * cm % self.mem16_align == 0

        str0 = 1
        len0 = int(z_tile * cm / self.mem16_align)
        str1 = int(z * cm / self.mem16_align)
        len1 = y_tile
        str2 = int(z * y * cm / self.mem16_align)
        len2 = x_tile
        str3 = int(z * y * x * cm / self.mem16_align)
        len3 = n_tile

        if len3 == 1:
            str3 = 0
            if len2 == 1:
                str2 = 0
                if len1 == 1:
                    str1 = 0

        remap_list = [[str0, str1, str2, str3], [len0, len1, len2, len3]]
        return remap_list  # [[str], [len]]

    def jigsaw_nchw(self, whole_shape, tile_shape):
        remap_list = self.jigsaw_4d(whole_shape, tile_shape)
        return [remap_list[1], remap_list[0]]

    def jigsaw_nhc1wc2(self, whole_shape, tile_shape):
        remap_list = self.jigsaw_5d(whole_shape, tile_shape)
        return [remap_list[1], remap_list[0]]
