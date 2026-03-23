class ReshapeTools(object):
    """ rehsape basic tool, only deal one shape """

    def __init__(self, ele_bytes=1, operate_units=16):
        self.ele_bytes = ele_bytes

    def normalize_0(self, ori_shape, axis):
        """ (x*y, z_axis) """
        x = 1
        for j in range(axis):
            x *= ori_shape[j]
        return [x, ori_shape[axis]]

    def normalize_1(self, ori_shape, axis):
        """ (x, y_axis, z) """
        dim = len(ori_shape) - 1
        x = 1
        for j in range(axis):
            x *= ori_shape[j]
        z = 1
        for k in range(dim - axis):
            z *= ori_shape[dim - k]
        return [x, ori_shape[axis], z]

    def normalize_2(self, ori_shape, axis):
        """ (x, y_axis*z) """
        shape = self.normalize_1(ori_shape, axis)
        return [shape[0], shape[1] * shape[2]]

    def split_0(self, ori_shape, axis, num):
        """ (x, y_axis/num, z) """
        new_shape = list(ori_shape).copy()
        assert ori_shape[axis] % num == 0, 'split param error!'
        new_shape[axis] = ori_shape[axis] // num
        return new_shape

    def slice_0(self, ori_shape, axis, num):
        """ (x, y_axis/num, z) """
        new_shape = list(ori_shape).copy()
        new_shape[axis] = num
        return new_shape


class Reshapes(object):
    """ deal shape list
        param: in_shape_list, out_shape_list, axis
        return [in_shape_list, out_shape_list] """

    def __init__(self, ele_bytes=1, operate_units=16):
        self.ele_bytes = ele_bytes
        self.mem16_align = int(16 / self.ele_bytes)
        self.operate_units = operate_units
        self.rt = ReshapeTools(self.ele_bytes, self.operate_units)

    def batch_process(self, reshape_tool, ishape_l, oshape_l, axis):
        ishape_re_l = []
        oshape_re_l = []
        for i in range(len(ishape_l)):
            ishape_re_l.append(reshape_tool(ishape_l[i], axis))
        for i in range(len(oshape_l)):
            oshape_re_l.append(reshape_tool(oshape_l[i], axis))
        return [ishape_re_l, oshape_re_l]

    def normalize_0(self, ishape_l, oshape_l, axis):
        """ (x*y, z_axis) """
        return self.batch_process(self.rt.normalize_0, ishape_l, oshape_l, axis)

    def normalize_1(self, ishape_l, oshape_l, axis):
        """ (x, y_axis, z) """
        return self.batch_process(self.rt.normalize_1, ishape_l, oshape_l, axis)

    def normalize_2(self, ishape_l, oshape_l, axis):
        """ (x, y_axis*z) """
        return self.batch_process(self.rt.normalize_2, ishape_l, oshape_l, axis)


class ReshapeManager(Reshapes):
    """ deal special shape list
        param: in_shape_list, out_shape_list, axis
        return [in_shape_list, out_shape_list] """

    def __init__(self, ele_bytes=1, operate_units=16):
        super().__init__(ele_bytes, operate_units)

    def gather(self, ishape_l, oshape_l, axis):
        new_ishape = self.rt.normalize_1(ishape_l[0], axis)
        new_oshape = [new_ishape[0], oshape_l[0][axis], new_ishape[2]]
        return [[new_ishape], [new_oshape]]

    def scatter(self, ishape_l, oshape_l, axis):
        new_oshape = self.rt.normalize_1(oshape_l[0], axis)
        new_ishape = [new_oshape[0], ishape_l[0][axis], new_oshape[2]]
        return [[new_ishape], [new_oshape]]

    def slice(self, ishape_l, oshape_l, axis):
        new_ishape = self.rt.normalize_1(ishape_l[0], axis)
        new_oshape = self.rt.normalize_1(oshape_l[0], axis)
        return [[new_ishape], [new_oshape]]

    def concat(self, ishape_l, oshape_l, axis):
        return self.normalize_2(ishape_l, oshape_l, axis)

    def pad_nlax(self, ishape_l, oshape_l, axis):
        return self.slice(ishape_l, oshape_l, axis)
