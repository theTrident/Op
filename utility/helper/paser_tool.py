import numpy as np


class ParamPaser():

    def paramater_paser(self, in_list, out_list):
        ishape_list = []
        iaddr_list = []
        iloc_list = []
        idtype_list = []
        iname_list = []
        oshape_list = []
        oaddr_list = []
        oloc_list = []
        odtype_list = []
        oname_list = []
        for i in range(len(in_list)):
            ishape_list.append(in_list[i].shape)
            iaddr_list.append(in_list[i].addr)
            iloc_list.append(in_list[i].loc)
            idtype_list.append(in_list[i].dtype)
            iname_list.append(in_list[i].name)
        for i in range(len(out_list)):
            oshape_list.append(out_list[i].shape)
            oaddr_list.append(out_list[i].addr)
            oloc_list.append(out_list[i].loc)
            odtype_list.append(out_list[i].dtype)
            oname_list.append(out_list[i].name)
        return [[ishape_list, iaddr_list, iloc_list, idtype_list, iname_list], [oshape_list, oaddr_list, oloc_list, odtype_list, oname_list]]

    def pad(self, ishape_l, oshape_l, attribute=None):
        ishape = ishape_l[0]
        oshape = oshape_l[0]
        dim = len(ishape) - 1
        pads = [([0] * 2) for i in range(dim + 1)]
        if attribute is None:
            attribute = {}
        if attribute == {} or not attribute.__contains__('pads'):
            axis = dim
            pad_location = 1
            pads[dim][1] = pad_width = oshape[dim] - ishape[dim]
            attribute['pads'] = pads
        else:
            location = np.where(attribute['pads'])
            axis = int(location[0])
            pad_location = int(location[1])
            assert pad_location == 1
            # pad front or back, default pad back
            pads[axis][1] = pad_width = attribute['pads'][axis][pad_location]

        if not attribute.__contains__('mode'):
            attribute['mode'] = 'constant'
        if attribute['mode'] == 'constant' and not attribute.__contains__('constant_value'):
            attribute['constant_value'] = 0
        mode = attribute['mode']
        value = attribute['constant_value']

        return [pads, mode, value, axis, pad_width, pad_location]

    def depad(self, ishape_l, oshape_l, attribute=None):
        ishape = ishape_l[0]
        oshape = oshape_l[0]
        dim = len(ishape) - 1
        depads = [([0] * 2) for i in range(dim + 1)]
        if attribute is None:
            attribute = {}
        if attribute == {} or not attribute.__contains__('depads'):
            axis = dim
            depad_location = 1
            depad_width = ishape[dim] - oshape[dim]
            depads[dim][1] = ishape[dim] - oshape[dim]
            attribute['depads'] = depads
        else:
            location = np.where(attribute['depads'])
            axis = int(location[0])
            depad_location = int(location[1])  # depad front or back, default depad back
            depad_width = attribute['depads'][axis][depad_location]
            depads = attribute['depads']
        return [depads, axis, depad_location, depad_width]

    def tile(self, ishape_l, oshape_l, attribute):
        dim = len(attribute['repeats'])
        axis = dim  # default
        for i in range(dim):
            if attribute['repeats'][i] > 1:
                axis = i
        repeats = attribute['repeats'][axis]
        return [axis, repeats]

    def slicer(self, ishape_l, oshape_l, attribute):
        ishape = ishape_l[0]
        oshape = oshape_l[0]
        # starts_list = attribute['starts']
        # ends_list = attribute['ends']
        # axis_list = attribute['axis']
        axis = int(attribute['axis'][0])
        if axis < 0:
            axis += ishape[axis]
        starts = int(attribute['starts'][0])
        if starts < 0:
            starts += ishape[axis]
        ends = int(attribute['ends'][0])
        if ends < 0:
            ends += ishape[axis]
        if not attribute.__contains__('steps'):
            steps = 1
            assert steps > 0
            # steps = [1]
        else:
            steps = int(attribute['steps'][0])

        return [axis, starts, ends, steps]

    def split(self, ishape_l, oshape_l, attribute=None):
        ax = int(attribute['axis'])
        if not attribute.__contains__('split'):
            split = []
            for i in range(len(oshape_l)):
                split.append(oshape_l[i][ax])
        else:
            split = list(attribute['split'])
        for i in range(1, len(split)):
            split[i] += split[i - 1]
        return [ax, split]

    def pos_ax(self, ishape, ax):
        if ax < 0:
            ax += len(ishape)
        return ax


class Paser():

    def __init__(self) -> None:
        ...

    def param(self, in_list, out_list, attrs, node_type):
        if 'axis' in attrs:
            if isinstance(attrs['axis'], int):
                attrs['axis'] = PaserTool['pos_ax'](in_list[0].shape, attrs['axis'])
            else:
                for i in range(len(attrs['axis'])):
                    attrs['axis'][i] = PaserTool['pos_ax'](in_list[0].shape, attrs['axis'][i])
        param_list = PaserTool['param_tool'](in_list, out_list)
        if node_type in PaserTool.keys():
            attr_tool = PaserTool[node_type]
            attr_list = attr_tool(param_list[0][0], param_list[1][0], attrs)
        else:
            attr_list = None

        return attr_list, param_list


PaserTool = {
    'param_tool': ParamPaser().paramater_paser,
    'pos_ax': ParamPaser().pos_ax,
    # NodeType.PadNotLastAx16: ParamPaser().pad,
    # NodeType.PadLastAx: ParamPaser().pad,
    # NodeType.DepadNotLastAx16: ParamPaser().depad,
    # NodeType.DepadLastAx: ParamPaser().depad,
    # NodeType.TileNotLastAx16: ParamPaser().tile,
    # NodeType.PadTileDepadM0: ParamPaser().tile,
    # NodeType.SliceNotLastAx16: ParamPaser().slicer,
    # NodeType.SliceLastAx: ParamPaser().slicer,
    # NodeType.SlicePadM0: ParamPaser().slicer,
    # NodeType.SplitNotLastAx16: ParamPaser().split,
    # NodeType.SplitLastAx: ParamPaser().split,
}
