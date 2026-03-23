def reduce_tile_map(tensors):
    each_tile_tensors = []
    for ten in tensors:
        shape = list(ten.shape)
        tile_num = shape.pop(0)
        each_ten = ten.clone(name=ten.name + '_each_tile', shape=tuple(shape), tile_map=None)
        each_tile_tensors.append(each_ten)
    return each_tile_tensors
