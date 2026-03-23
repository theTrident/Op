from copy import deepcopy
from AGOPS.utility.task.expression import Var, Expr


def clear_shtensor_vars(shtensor, vars_dict, is_copy=True):
    if is_copy:
        shtensor = deepcopy(shtensor)
    tensor_addr, shape = shtensor.addr, list(shtensor.shape)
    if isinstance(tensor_addr, Var):
        shtensor.addr = vars_dict[tensor_addr.label]
    elif isinstance(shtensor, Expr):
        shtensor.addr = tensor_addr.evaluate(vars_dict)
    for idx, dim in enumerate(shape):
        if isinstance(dim, Var):
            shape[idx] = vars_dict[dim.label]
        elif isinstance(dim, Expr):
            shape[idx] = dim.evaluate(vars_dict)
    shtensor.shape = shape
    return shtensor


def clear_op_vars(op_info, vars_dict, is_copy=True):
    """This function is responsible for converting dynamic information into static information.

    Args:
        op_info (list or OpContainer): 'op_info' contains dynamic operator information.
        vars_dict (dict): 'vars_dict' contains the values of dynamic vars
        is_copy (bool, optional): 'is_copy' will deepcopy a new op_info. Defaults to True.

    Returns:
        op_info(list or OpContainer): 'op_info' contains static operator information.
    """
    if is_copy:
        op_info = deepcopy(op_info)
    if isinstance(op_info, list) and len(op_info) == 3:
        input_tensors, output_tensors, attribute = op_info
    else:
        input_tensors, output_tensors = op_info.input_tensors, op_info.output_tensors

    for input_tensor in input_tensors:
        input_tensor = clear_tensor_addr_vars(input_tensor, vars_dict)
        input_tensor = clear_tensor_shape_vars(input_tensor, vars_dict)

    for output_tensor in output_tensors:
        output_tensor = clear_tensor_addr_vars(output_tensor, vars_dict)
        output_tensor = clear_tensor_shape_vars(output_tensor, vars_dict)
    return op_info


def clear_tensor_addr_vars(tensor, vars_dict):
    tensor_addr = tensor.addr
    if isinstance(tensor_addr, Var):
        tensor.addr = vars_dict[tensor_addr.label]
    elif isinstance(tensor_addr, Expr):
        tensor.addr = tensor_addr.evaluate(vars_dict)
    return tensor


def clear_tensor_shape_vars(tensor, var2value, batch_id=None, shape_attr="shape"):
    tensor = clear_single_tensor_shape_vars(tensor, var2value, batch_id, shape_attr)
    if tensor._pointer is not None:
        assert isinstance(tensor._pointer, list)
        res_ptr = []
        for cur_ptr in tensor._pointer:
            res_ptr.append(clear_tensor_shape_vars(cur_ptr, var2value, batch_id, shape_attr))
        tensor._pointer = res_ptr
    return tensor


def clear_single_tensor_shape_vars(tensor, var2value, batch_id=None, shape_attr="shape"):
    # breakpoint()
    assert hasattr(tensor, shape_attr)
    shape = list(getattr(tensor, shape_attr))
    for idx, dim in enumerate(shape):
        if isinstance(dim, Var):
            dim = var2value[dim.label]
        elif isinstance(dim, Expr):
            dim = dim.evaluate(var2value)
        if isinstance(dim, list):
            if batch_id is None:
                dim = sum(dim)
            else:
                dim = dim[batch_id]
        if not isinstance(dim, int):
            assert False
        shape[idx] = dim
    setattr(tensor, shape_attr, shape)
    return tensor


def match_vars_addr(vars_list, vars_address):
    vars_info = {}
    for cur_var in vars_list:
        vars_info[cur_var.label] = vars_address[cur_var.addr_index]
    return vars_info


def search_vars_list(op_info):
    """This function is responsible for searching vars_info from dynamic operator information.

    Args:
        op_info (list or OpContainer): 'op_info' contains dynamic operator information.

    Returns:
        vars_info (dict): 'vars_info' contains the information of dynamic vars.
    """
    vars_list = []
    if isinstance(op_info, list) and len(op_info) == 4:
        input_tensors, output_tensors, attrs, vars_address = op_info
    else:
        input_tensors, output_tensors = op_info.input_tensors, op_info.output_tensors
        attrs = op_info.attrs
        vars_address = op_info.vars_address
    for var_addr in vars_address:
        if isinstance(var_addr, list):
            for cur_var_addr in var_addr:
                vars_list = get_vars_info_base(cur_var_addr, vars_list)
        else:
            vars_list = get_vars_info_base(var_addr, vars_list)
    for input_tensor in input_tensors:
        search_tensor_list(input_tensor, vars_list)
    for output_tensor in output_tensors:
        search_tensor_list(output_tensor, vars_list)
    for var_item in attrs.values():
        if isinstance(var_item, list):
            for cur_var_item in var_item:
                vars_list = get_vars_info_base(cur_var_item, vars_list)
        else:
            vars_list = get_vars_info_base(var_item, vars_list)
    # if not isinstance(op_info, list) and 'batch_vars' in op_info.attrs:
    #     for _ in op_info.attrs['batch_vars']:
    #         for __ in _:
    #             vars_list = get_vars_info_base(__, vars_list)
    return vars_list


def search_tensor_list(tensor, vars_list):
    vars_label_list = [var.label for var in vars_list]
    if tensor.__class__.__name__ == "VarTensor":
        cur_var = tensor.var
        if cur_var.label not in vars_label_list:
            vars_list.append(cur_var)
    elif tensor.__class__.__name__ == "ListTensor":
        tensor_addr, tensor_shape, tensor_dtype = tensor.addr, tensor.shape, tensor.dtype
        vars_list = get_vars_info_base(tensor_addr, vars_list)
        for dim in tensor_shape:
            vars_list = get_vars_info_base(dim, vars_list)
        vars_list = get_vars_info_base(tensor_dtype, vars_list)

        dim_base_addr = tensor.dim_base_addr
        if isinstance(dim_base_addr, Var):
            vars_list = get_vars_info_base(dim_base_addr, vars_list)
        var_base_addr = tensor.var
        if var_base_addr != None and isinstance(var_base_addr, Var):
            vars_list = get_vars_info_base(var_base_addr, vars_list)
        if hasattr(tensor, "_pointer") and tensor._pointer is not None:
            for ptr_tensor in tensor._pointer:
                vars_list = search_tensor_list(ptr_tensor, vars_list)
    else:
        tensor_addr, tensor_shape, tensor_dtype = tensor.addr, tensor.shape, tensor.dtype
        vars_list = get_vars_info_base(tensor_addr, vars_list)
        for dim in tensor_shape:
            vars_list = get_vars_info_base(dim, vars_list)
        vars_list = get_vars_info_base(tensor_dtype, vars_list)
    return vars_list


def search_ptr_list(op_info):
    """This function is responsible for searching vars_info from dynamic operator information.

    Args:
        op_info (list or OpContainer): 'op_info' contains dynamic operator information.

    Returns:
        vars_info (dict): 'vars_info' contains the information of dynamic vars.
    """
    in_ptr_list, out_ptr_list = [], []
    if isinstance(op_info, list) and len(op_info) == 4:
        input_tensors, output_tensors, attribute, vars_address = op_info
    else:
        input_tensors, output_tensors = op_info.input_tensors, op_info.output_tensors

    for input_tensor in input_tensors:
        in_ptr_list = search_ptr_tensor(input_tensor, in_ptr_list)
    for output_tensor in output_tensors:
        out_ptr_list = search_ptr_tensor(output_tensor, out_ptr_list)
    return in_ptr_list, out_ptr_list


def search_ptr_tensor(tensor, ptr_list):
    assert isinstance(ptr_list, list)
    if tensor._pointer is not None:
        assert isinstance(tensor._pointer, list)
        for cur_ptr in tensor._pointer:
            if cur_ptr not in ptr_list:
                ptr_list.append(cur_ptr)
            search_ptr_tensor(cur_ptr, ptr_list)
    return ptr_list


def get_vars_info_base(data, vars_list=[]):
    vars_label_list = [var.label for var in vars_list]
    if data.__class__.__name__ in ['Var', 'Array']:
        if data.label not in vars_label_list:
            vars_list.append(data)
    elif isinstance(data, Expr):
        vars_list = get_vars_from_expr(data, vars_list)
    return vars_list


def get_vars_from_expr(expr_var, vars_list):
    stack = [expr_var]
    vars_label_list = [var.label for var in vars_list]
    while stack:
        node = stack.pop()
        if node.__class__.__name__ not in ["Expr", "BracketExpr", "RegBracketExpr"]:
            if node.__class__.__name__ in ['Var', 'Array'] and node.label not in vars_label_list:
                vars_list.append(node)
                vars_label_list.append(node.label)
        elif node.__class__.__name__ == "Expr":
            if node.lop:
                stack.append(node.lop)
            if node.rop:
                stack.append(node.rop)
        elif node.__class__.__name__ in ["BracketExpr", "RegBracketExpr"]:
            if node.expr_list.__class__.__name__ in ["BracketExpr", "RegBracketExpr"]:
                stack.append(node.expr_list)
            elif isinstance(node.expr_list, int):
                stack.append(node.expr_list)
            else:
                if node.expr_list.lop:
                    stack.append(node.expr_list.lop)
                if node.expr_list.rop:
                    stack.append(node.expr_list.rop)
    return vars_list


def replace_reg_from_expr(expr_var):
    stack = [expr_var]
    while stack:
        node = stack.pop()
        if node.__class__.__name__ == "Expr":
            if node.lop:
                stack.append(node.lop)
            if node.rop:
                stack.append(node.rop)
        elif node.__class__.__name__ == "BracketExpr":
            if node.expr_list.__class__.__name__ == "BracketExpr":
                stack.append(node.expr_list)
            elif isinstance(node.expr_list, int):
                stack.append(node.expr_list)
            else:
                if node.expr_list.lop:
                    stack.append(node.expr_list.lop)
                if node.expr_list.rop:
                    stack.append(node.expr_list.rop)
        elif node.__class__.__name__ == "RegBracketExpr":
            return node
    return None


def list2mask(id_list):
    assert isinstance(id_list, list)
    id_mask = 0
    for cur_id in id_list:
        id_mask += (1 << cur_id)
    return id_mask
