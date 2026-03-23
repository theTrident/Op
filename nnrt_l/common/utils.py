def is_list_like(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    else:
        return [x]
