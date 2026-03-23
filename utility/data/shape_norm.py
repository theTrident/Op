from typing import Tuple, List
from AGOPS.utility.data.common import prod
from AGOPS.utility.task import ExprProxy


def gen_shape(input_tuple, axes, new_values):
    """
    Update values at specific dimensions in a tuple
    
    Parameters:
        input_tuple: The input tuple
        axes: A list of dimension indices to modify
        new_values: A list of new values corresponding to the axes
    
    Returns:
        A new tuple with the values at the specified dimensions replaced
    """
    if not isinstance(input_tuple, tuple):
        raise TypeError("Input must be a tuple")

    if not isinstance(axes, list):
        raise TypeError("axes must be a list")

    if not isinstance(new_values, list):
        raise TypeError("new_values must be a list")

    if len(axes) != len(new_values):
        raise ValueError("The lengths of axes list and new_values list must be the same")

    # Convert tuple to list for modification
    tuple_list = list(input_tuple)

    for idx, val in zip(axes, new_values):
        # Convert negative index to positive if needed
        if idx < 0:
            idx = len(input_tuple) + idx

        # Check if the index is valid
        if not 0 <= idx < len(input_tuple):
            raise IndexError(f"Dimension index {idx} out of range, should be between {-len(input_tuple)} and {len(input_tuple)-1}")

        tuple_list[idx] = val

    return tuple(tuple_list)


def is_dynamic_dimension(dim):
    return not isinstance(dim, int) or dim < 0


def is_dynamic_shape(shape):
    return any(is_dynamic_dimension(dim) for dim in shape)


def complement_shape(op_0_shape, op_1_shape) -> Tuple[tuple, tuple]:
    if len(op_0_shape) == len(op_1_shape):
        return op_0_shape, op_1_shape

    completion = [1 for i in range(abs(len(op_0_shape) - len(op_1_shape)))]
    if len(op_0_shape) < len(op_1_shape):
        completion.extend(op_0_shape)
        return completion, op_1_shape
    else:
        completion.extend(op_1_shape)
        return op_0_shape, completion


def broadcast_canonicalization(op_0_shape, op_1_shape) -> Tuple[tuple, tuple]:

    def vertical_merge(l_shape, r_shape) -> Tuple[tuple, tuple]:
        cursor_a = 0
        cursor_b = 0
        merge_l_shape = []
        merge_r_shape = []
        while cursor_a != len(l_shape):
            if ExprProxy(l_shape[cursor_a]) != ExprProxy(r_shape[cursor_a]):
                merge_l_shape.append(l_shape[cursor_a])
                merge_r_shape.append(r_shape[cursor_a])
                cursor_a += 1
                cursor_b = cursor_a
                continue

            while cursor_b != len(l_shape):
                cursor_b += 1
                if cursor_b == len(l_shape):
                    merge_l_shape.append(prod(l_shape[cursor_a:cursor_b]))
                    merge_r_shape.append(prod(r_shape[cursor_a:cursor_b]))
                    cursor_a = cursor_b
                    break

                if ExprProxy(l_shape[cursor_b]) == ExprProxy(r_shape[cursor_b]):
                    continue

                if ExprProxy(l_shape[cursor_b]) != ExprProxy(r_shape[cursor_b]):
                    merge_l_shape.append(prod(l_shape[cursor_a:cursor_b]))
                    merge_r_shape.append(prod(r_shape[cursor_a:cursor_b]))
                    cursor_a = cursor_b
                    break

        return merge_l_shape, merge_r_shape

    def horizontal_merge(l_shape, r_shape) -> Tuple[tuple, tuple]:

        def merger(l_shape, r_shape) -> Tuple[tuple, tuple]:
            cursor_a = 0
            cursor_b = 0
            merge_l_shape = []
            merge_r_shape = []

            while cursor_a != len(l_shape):
                if ExprProxy(l_shape[cursor_a]) != ExprProxy(1):
                    merge_l_shape.append(l_shape[cursor_a])
                    merge_r_shape.append(r_shape[cursor_a])
                    cursor_a += 1
                    cursor_b = cursor_a
                    continue

                while cursor_b != len(l_shape):
                    cursor_b += 1
                    if cursor_b == len(l_shape):
                        merge_l_shape.append(prod(l_shape[cursor_a:cursor_b]))
                        merge_r_shape.append(prod(r_shape[cursor_a:cursor_b]))
                        cursor_a = cursor_b
                        break

                    if ExprProxy(l_shape[cursor_b]) == ExprProxy(1):
                        continue

                    if ExprProxy(l_shape[cursor_b]) != ExprProxy(1):
                        merge_l_shape.append(prod(l_shape[cursor_a:cursor_b]))
                        merge_r_shape.append(prod(r_shape[cursor_a:cursor_b]))
                        cursor_a = cursor_b
                        break

            return merge_l_shape, merge_r_shape

        if len(l_shape) == 1:
            return l_shape, r_shape
        merge_l, merge_r = merger(l_shape, r_shape)
        res_l, res_r = merger(merge_r, merge_l)

        return res_r, res_l

    l_s, r_s = complement_shape(op_0_shape, op_1_shape)
    l_s, r_s = vertical_merge(l_s, r_s)
    l_s, r_s = horizontal_merge(l_s, r_s)
    return tuple(l_s), tuple(r_s)


def check_broadcast_state(op0_s, op1_s) -> List[int]:
    """ Check state in op0 and op1.
        0:: same
        1:: m, 1
        2:: 1, n
        3:: k, 1, k16
        4:: 1, m, k16
    """
    assert len(op0_s) == len(op1_s), "need complement first."
    state = []
    if len(op0_s) == 3:
        return [0,3]
        #TODO 1, m, k16
    else:
        for i in range(len(op0_s)):
            if ExprProxy(op0_s[i]) == ExprProxy(op1_s[i]):
                state.append(0)
                continue

            if ExprProxy(op1_s[i]) == ExprProxy(1):
                state.append(1)

            if ExprProxy(op0_s[i]) == ExprProxy(1):
                state.append(2)
    return state


def is_broadcast(tensor0, tensor1) -> bool:
    if is_dynamic_shape(tensor0.shape):
        condition = ExprProxy(tensor0.num) == ExprProxy(tensor1.num)
    else:
        condition = tensor0.num == tensor1.num
    if condition:
        return False
    else:
        return True


def trans_merge_same_state(state, cur_idx):
    core_state = state[-3:]
    pre_state = state[:-3]
    order = [i for i in range(len(state))]
    for i in range(len(core_state)):
        if pre_state[cur_idx] == core_state[i]:
            exchange_id = i + len(pre_state) - 1
            exchange_with = cur_idx

            temp = order[exchange_id]
            order[exchange_id] = exchange_with
            order[exchange_with] = temp
            break

    return order
