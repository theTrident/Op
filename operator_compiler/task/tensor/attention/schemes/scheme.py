import copy
from prettytable import PrettyTable


class Scheme(object):

    def __init__(self, tile_num, head_dim, q_head, kv_head, min_tile_num: int = 4, max_tile_num=52) -> None:
        self.tile_num = tile_num
        self.head_dim = head_dim
        self.q_head = q_head
        self.kv_head = kv_head
        self.min_tile_num = min_tile_num
        self.max_tile_num = max_tile_num
        self.layout_schemes = {'normal', 'heads_to_dim', 'dim_to_heads'}

    def get_per_tile_heads(self):
        qkv_pertile_heads = [1] * 3
        all_layout_schemes = get_llama_attn_all_layout_method_v2(self.tile_num, self.q_head, self.kv_head, self.head_dim, self.min_tile_num,
                                                                 self.max_tile_num)
        best_layout_scheme_dict = get_llama_attn_best_layout_method_v2(self.tile_num, all_layout_schemes)
        for key in best_layout_scheme_dict['q'].keys():
            if key in self.layout_schemes:
                if key == 'heads_to_dim':
                    qkv_pertile_heads[0] = best_layout_scheme_dict['q'][key][1][1]
                elif key == 'dim_to_heads':
                    qkv_pertile_heads[0] = best_layout_scheme_dict['q'][key][2][1] / best_layout_scheme_dict['q'][key][0][1]

        for key in best_layout_scheme_dict['kv'].keys():
            if key in self.layout_schemes:
                if key == 'heads_to_dim':
                    qkv_pertile_heads[1] = best_layout_scheme_dict['kv'][key][1][1]
                    qkv_pertile_heads[2] = best_layout_scheme_dict['kv'][key][1][1]
                elif key == 'dim_to_heads':
                    qkv_pertile_heads[1] = best_layout_scheme_dict['kv'][key][2][1] / best_layout_scheme_dict['kv'][key][0][1]
                    qkv_pertile_heads[2] = best_layout_scheme_dict['kv'][key][2][1] / best_layout_scheme_dict['kv'][key][0][1]
        return qkv_pertile_heads


MIN_PCU = 16  # MIN_PARALLEL_COMPUTE_UNIT


def factor_combinations(n):

    def backtrack(start, remain, path, res):
        if remain == 1:
            if len(path) > 1:
                res.append(list(path))
            return
        for i in range(start, remain + 1):
            if remain % i == 0:
                path.append(i)
                backtrack(i, remain // i, path, res)
                path.pop()

    res = []
    backtrack(2, n, [], res)
    res.append([1, n])
    flattened_list = sorted(list(set([item for sublist in res for item in sublist])))
    return flattened_list


def product_of_list(lst):
    product = 1
    for num in lst:
        product *= num
    return product


def split_heads_to_dim_layout(num_heads, head_dim_default_c16, all_layout_schemes, min_tile_num, max_tile_num):
    for head_factor in factor_combinations(num_heads):
        tile_num = head_factor
        head_dim_new_c16 = head_dim_default_c16 * (num_heads // head_factor)
        if tile_num < min_tile_num or tile_num > max_tile_num:
            continue
        ori_layout = [num_heads, head_dim_default_c16, MIN_PCU]
        heads_mid_layout = [tile_num, num_heads // head_factor, head_dim_default_c16, MIN_PCU]
        heads_out_layout = [tile_num, head_dim_new_c16, MIN_PCU]
        if heads_mid_layout[1] == 1:
            last_layout = {'normal': [ori_layout, heads_mid_layout, heads_out_layout]}
        else:
            last_layout = {'heads_to_dim': [ori_layout, heads_mid_layout, heads_out_layout]}
        if last_layout not in all_layout_schemes:
            all_layout_schemes.append(last_layout)
    return all_layout_schemes


def split_dim_to_heads_layout(num_heads, head_dim_default_c16, all_layout_schemes, min_tile_num, max_tile_num):
    for head_dim_factor in factor_combinations(head_dim_default_c16):
        if head_dim_factor == 1:
            continue
        tile_num = num_heads * head_dim_factor
        head_dim_new_c16 = head_dim_default_c16 // head_dim_factor
        if tile_num < min_tile_num or tile_num > max_tile_num:
            continue
        ori_layout = [num_heads, head_dim_default_c16, MIN_PCU]
        dims_mid_layout = [num_heads, head_dim_factor, head_dim_new_c16, MIN_PCU]
        dims_out_layout = [tile_num, head_dim_new_c16, MIN_PCU]
        last_layout = {'dim_to_heads': [ori_layout, dims_mid_layout, dims_out_layout]}
        if last_layout not in all_layout_schemes:
            all_layout_schemes.append(last_layout)
    return all_layout_schemes


def repeat_kv_heads_layout(num_heads, num_key_value_heads, head_dim_default_c16, all_layout_schemes, min_tile_num, max_tile_num):
    if num_heads != num_key_value_heads:
        assert num_heads % num_key_value_heads == 0
        num_key_value_groups = num_heads // num_key_value_heads
        for group_factor in factor_combinations(num_key_value_groups):
            if group_factor == 1:
                continue
            num_key_value_heads_new = num_key_value_heads * group_factor
            repeat_kv_layout = {
                "repeat_kv_heads": [[num_key_value_heads, head_dim_default_c16, MIN_PCU],
                                    [num_key_value_heads, num_key_value_heads_new - num_key_value_heads, head_dim_default_c16, MIN_PCU]]
            }
            new_repeat_kv_layout_schemes = []
            split_dim_to_heads_layout(num_key_value_heads_new, head_dim_default_c16, new_repeat_kv_layout_schemes, min_tile_num, max_tile_num)
            for k in range(len(new_repeat_kv_layout_schemes)):
                repeat_kv_layout_scheme = {**repeat_kv_layout, **new_repeat_kv_layout_schemes[k]}
                if repeat_kv_layout_scheme not in all_layout_schemes:
                    all_layout_schemes.append(repeat_kv_layout_scheme)


def pad_per_group_heads(num_heads, num_key_value_heads, head_dim_default_c16, all_q_layout_schemes, all_kv_layout_schemes, min_tile_num,
                        max_tile_num):
    if num_heads != num_key_value_heads:
        assert num_heads % num_key_value_heads == 0
        num_key_value_groups = num_heads // num_key_value_heads
        group_new = num_key_value_groups
        while True:
            group_new += 1
            new_num_heads = group_new * num_key_value_heads
            if new_num_heads > max_tile_num:
                break
            q_ori_layout = [num_heads, head_dim_default_c16, MIN_PCU]
            q_head_pad_layout = [num_heads, new_num_heads - num_heads, head_dim_default_c16, MIN_PCU]
            pad_per_group_head_layout = {"pad_per_group_heads": [q_ori_layout, q_head_pad_layout]}
            new_q_layout_schemes = []
            # q
            split_heads_to_dim_layout(new_num_heads, head_dim_default_c16, new_q_layout_schemes, min_tile_num, max_tile_num)
            split_dim_to_heads_layout(new_num_heads, head_dim_default_c16, new_q_layout_schemes, min_tile_num, max_tile_num)
            for k in range(len(new_q_layout_schemes)):
                pad_q_layout_scheme = {**pad_per_group_head_layout, **new_q_layout_schemes[k]}
                if pad_q_layout_scheme not in all_q_layout_schemes:
                    all_q_layout_schemes.append(pad_q_layout_scheme)
            # kv
            split_heads_to_dim_layout(num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)
            split_dim_to_heads_layout(num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)
            repeat_kv_heads_layout(new_num_heads, num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)


def get_total_padding(layout_scheme):
    q_layout_scheme = copy.deepcopy(layout_scheme['q'])
    kv_layout_scheme = copy.deepcopy(layout_scheme['kv'])
    q_total_padding = product_of_list(q_layout_scheme[next(reversed(q_layout_scheme))][-1]) - product_of_list(q_layout_scheme[next(
        iter(q_layout_scheme))][0])
    kv_total_padding = product_of_list(kv_layout_scheme[next(reversed(kv_layout_scheme))][-1]) - product_of_list(kv_layout_scheme[next(
        iter(kv_layout_scheme))][0])
    return [q_total_padding, kv_total_padding]


def get_llama_attn_all_layout_method_v2(global_tile_num, num_attention_heads, num_key_value_heads, head_dim=128, min_tile_num=16, max_tile_num=54):
    assert global_tile_num <= max_tile_num
    assert global_tile_num >= min_tile_num
    assert head_dim % MIN_PCU == 0
    head_dim_default_c16 = head_dim // MIN_PCU
    all_layout_schemes = []
    if num_attention_heads == num_key_value_heads:
        all_qkv_layout_schemes = []
        #1. tile_num <= num_attention_heads
        split_heads_to_dim_layout(num_attention_heads, head_dim_default_c16, all_qkv_layout_schemes, min_tile_num, max_tile_num)
        #2. tile_num > num_attention_heads
        split_dim_to_heads_layout(num_attention_heads, head_dim_default_c16, all_qkv_layout_schemes, min_tile_num, max_tile_num)
        for i in range(len(all_qkv_layout_schemes)):
            qkv_layout_scheme = copy.deepcopy(all_qkv_layout_schemes[i])
            all_layout_schemes.append({"q": qkv_layout_scheme, "kv": qkv_layout_scheme})
    else:
        assert num_attention_heads % num_key_value_heads == 0
        all_q_layout_schemes = []
        all_kv_layout_schemes = []
        # normal qkv
        # q
        split_heads_to_dim_layout(num_attention_heads, head_dim_default_c16, all_q_layout_schemes, min_tile_num, max_tile_num)
        split_dim_to_heads_layout(num_attention_heads, head_dim_default_c16, all_q_layout_schemes, min_tile_num, max_tile_num)
        # kv
        split_heads_to_dim_layout(num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)
        split_dim_to_heads_layout(num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)
        repeat_kv_heads_layout(num_attention_heads, num_key_value_heads, head_dim_default_c16, all_kv_layout_schemes, min_tile_num, max_tile_num)
        # pad_per_group_heads
        pad_per_group_heads(num_attention_heads, num_key_value_heads, head_dim_default_c16, all_q_layout_schemes, all_kv_layout_schemes, min_tile_num,
                            max_tile_num)
        # combination
        for i in range(len(all_q_layout_schemes)):
            for j in range(len(all_kv_layout_schemes)):
                q_layout_scheme = copy.deepcopy(all_q_layout_schemes[i])
                kv_layout_scheme = copy.deepcopy(all_kv_layout_schemes[j])
                if q_layout_scheme and kv_layout_scheme:
                    q_last_method = next(reversed(q_layout_scheme))
                    kv_last_method = next(reversed(kv_layout_scheme))
                    q_tile_num = q_layout_scheme[q_last_method][-1][0]
                    k_tile_num = kv_layout_scheme[kv_last_method][-1][0]
                    if q_tile_num == k_tile_num:
                        all_layout_schemes.append({"q": q_layout_scheme, "kv": kv_layout_scheme})

    # Align to the global tile count through padding.
    # head padding
    for i in range(len(all_layout_schemes)):
        q_layout_scheme = all_layout_schemes[i]['q']
        kv_layout_scheme = all_layout_schemes[i]['kv']
        q_last_method = next(reversed(q_layout_scheme))
        kv_last_method = next(reversed(kv_layout_scheme))
        assert q_layout_scheme[q_last_method][-1][0] == kv_layout_scheme[kv_last_method][-1][0]
        valid_tile_num = q_layout_scheme[q_last_method][-1][0]
        if valid_tile_num == global_tile_num:
            all_layout_schemes[i]['valid_tile_num'] = valid_tile_num
            all_layout_schemes[i]['last_tile_num'] = global_tile_num
            all_layout_schemes[i]['total_padding'] = get_total_padding(all_layout_schemes[i])
            all_layout_schemes[i]['num_attention_heads'] = num_attention_heads
            all_layout_schemes[i]['num_key_value_heads'] = num_key_value_heads
        else:
            if valid_tile_num < global_tile_num:
                q_pad_layout = [q_layout_scheme[q_last_method][-1][0], global_tile_num - q_layout_scheme[q_last_method][-1][0]
                               ] + q_layout_scheme[q_last_method][-1][1:]
                q_pad_last_layout = [global_tile_num] + q_layout_scheme[q_last_method][-1][1:]
                q_pad_layout_scheme = {"padding": [q_pad_layout, q_pad_last_layout]}
                all_layout_schemes[i]['q'] = {**q_layout_scheme, **q_pad_layout_scheme}
                # kv
                kv_pad_layout = [kv_layout_scheme[kv_last_method][-1][0], global_tile_num - kv_layout_scheme[kv_last_method][-1][0]
                                ] + kv_layout_scheme[kv_last_method][-1][1:]
                kv_pad_last_layout = [global_tile_num] + kv_layout_scheme[kv_last_method][-1][1:]
                kv_pad_layout_scheme = {"padding": [kv_pad_layout, kv_pad_last_layout]}
                all_layout_schemes[i]['kv'] = {**kv_layout_scheme, **kv_pad_layout_scheme}
                all_layout_schemes[i]['valid_tile_num'] = valid_tile_num
                all_layout_schemes[i]['last_tile_num'] = global_tile_num
                all_layout_schemes[i]['total_padding'] = get_total_padding(all_layout_schemes[i])
                all_layout_schemes[i]['num_attention_heads'] = num_attention_heads
                all_layout_schemes[i]['num_key_value_heads'] = num_key_value_heads
            else:
                all_layout_schemes[i]['valid_tile_num'] = valid_tile_num
                all_layout_schemes[i]['last_tile_num'] = valid_tile_num
                all_layout_schemes[i]['total_padding'] = get_total_padding(all_layout_schemes[i])
                all_layout_schemes[i]['num_attention_heads'] = num_attention_heads
                all_layout_schemes[i]['num_key_value_heads'] = num_key_value_heads
        all_layout_schemes[i]['head_dim'] = head_dim

    all_layout_schemes = sorted(all_layout_schemes, key=lambda item: sum(item['total_padding']))
    return all_layout_schemes


#ori_layout,dims_mid_layout,dims_out_layout,layout_method] => [valid_tile_num] =>  [pad_layout] + [last_layout] + total_padding + last_tile_num
def get_layout_string(key, value, is_last_method=False):
    string_list = []
    if key == 'pad_per_group_heads':
        string_list.append("x".join([str(x) for x in value[0]]) + " -> ")
        string_list.append("x".join(["(" + str(value[1][0]) + "+" + str(value[1][1]) + ")"] + [str(x) for x in value[1][2:]]))
    elif key == 'dim_to_heads':
        string_list.append("x".join([str(x) for x in value[0]]) + " -> ")
        string_list.append("x".join(["(" + str(value[1][0]) + "x" + str(value[1][1]) + ")"] + [str(x) for x in value[1][2:]]) + " -> ")
        string_list.append("x".join([str(x) for x in value[2]]))
    elif key == 'heads_to_dim':
        string_list.append("x".join([str(x) for x in value[0]]) + " -> ")
        string_list.append("x".join(["(" + str(value[1][0]) + "x" + str(value[1][1]) + ")"] + [str(x) for x in value[1][2:]]) + " -> ")
        string_list.append("x".join([str(x) for x in value[2]]))
    elif key == 'repeat_kv_heads':
        string_list.append("x".join([str(x) for x in value[0]]) + " -> ")
        string_list.append("x".join(["(" + str(value[1][0]) + "+" + str(value[1][1]) + ")"] + [str(x) for x in value[1][2:]]))
    elif key == "padding":
        string_list.append("x".join(["(" + str(value[0][0]) + "+" + str(value[0][1]) + ")"] + [str(x) for x in value[0][2:]]) + " -> ")
        string_list.append("x".join([str(x) for x in value[1]]))
    elif key == 'normal':
        string_list.append("x".join([str(x) for x in value[0]]))
    if not is_last_method:
        string_list[-1] += " -> "
    return string_list


def print_llama_layout_pretty_table_v2(all_layout_schemes):
    if not all_layout_schemes:
        return

    def get_table_header(last_layout_scheme):
        header_table = []
        for idx, (key, value) in enumerate(last_layout_scheme.items()):
            if key == 'pad_per_group_heads':
                header_table += ['pad_per_group_heads_ori', 'pad_per_group_heads_after']
            elif key == 'dim_to_heads':
                header_table += ['dim_to_heads_ori', 'dim_to_heads_mid', 'dim_to_heads_after']
            elif key == 'heads_to_dim':
                header_table += ['heads_to_dim_ori', 'heads_to_dim_mid', 'heads_to_dim_after']
            elif key == 'repeat_kv_heads':
                header_table += ['repeat_kv_heads_ori', 'repeat_kv_heads_after']
            elif key == "padding":
                header_table += ['padding_ori', 'padding_after']
            elif key == 'normal':
                header_table += ['normal']
        header_table += ['layout_method', 'valid_tile_num', 'last_tile_num', 'total_padding']
        return PrettyTable(header_table)

    def get_table_string(layout_schemes):
        if layout_schemes['num_attention_heads'] == layout_schemes['num_key_value_heads']:
            last_layout_scheme = layout_schemes['q']
            valid_tile_num = layout_schemes['valid_tile_num']
            last_tile_num = layout_schemes['last_tile_num']
            total_padding = layout_schemes['total_padding']
            qkv_header_table = get_table_header(last_layout_scheme)
            qkv_string = []
            is_last_method = False
            for idx, (key, value) in enumerate(last_layout_scheme.items()):
                if idx == len(last_layout_scheme.keys()) - 1:
                    is_last_method = True
                qkv_string.extend(get_layout_string(key, value, is_last_method))
            qkv_string.append(str(list(last_layout_scheme.keys())))
            qkv_string.append(str(valid_tile_num))
            qkv_string.append(str(last_tile_num))
            qkv_string.append(str(sum(total_padding)) + f"({total_padding[0]})")
            qkv_header_table.add_row(qkv_string)
            return qkv_header_table
        else:
            q_last_layout_scheme = layout_schemes['q']
            kv_last_layout_scheme = layout_schemes['kv']
            valid_tile_num = layout_schemes['valid_tile_num']
            last_tile_num = layout_schemes['last_tile_num']
            total_padding = layout_schemes['total_padding']
            q_header_table = get_table_header(q_last_layout_scheme)
            kv_header_table = get_table_header(kv_last_layout_scheme)
            q_string = []
            is_last_method = False
            for idx, (key, value) in enumerate(q_last_layout_scheme.items()):
                if idx == len(q_last_layout_scheme.keys()) - 1:
                    is_last_method = True
                q_string.extend(get_layout_string(key, value, is_last_method))
            q_string.append(str(list(q_last_layout_scheme.keys())))
            q_string.append(str(valid_tile_num))
            q_string.append(str(last_tile_num))
            q_string.append(str(sum(total_padding)) + f"({total_padding[0]})")
            q_header_table.add_row(q_string)
            kv_string = []
            is_last_method = False
            for idx, (key, value) in enumerate(kv_last_layout_scheme.items()):
                if idx == len(kv_last_layout_scheme.keys()) - 1:
                    is_last_method = True
                kv_string.extend(get_layout_string(key, value, is_last_method))
            kv_string.append(str(list(kv_last_layout_scheme.keys())))
            kv_string.append(str(valid_tile_num))
            kv_string.append(str(last_tile_num))
            kv_string.append(str(sum(total_padding)) + f"({total_padding[1]})")
            kv_header_table.add_row(kv_string)
        return q_header_table, kv_header_table

    if isinstance(all_layout_schemes, list):
        table = ""
        for idx, layout_schemes in enumerate(all_layout_schemes):
            if idx != 0:
                table += "\n"
            table += "-" * 50 + f"layout_scheme_{idx+1}" + "-" * 50
            if layout_schemes['num_attention_heads'] == layout_schemes['num_key_value_heads']:
                qkv_header_table = get_table_string(layout_schemes)
                if table:
                    table += "\n"
                table += str(qkv_header_table)
            else:
                q_header_table, kv_header_table = get_table_string(layout_schemes)
                if table:
                    table += "\n"
                table += str(q_header_table) + "\n" + str(kv_header_table)
    elif isinstance(all_layout_schemes, dict):
        table = ""
        if all_layout_schemes['num_attention_heads'] == all_layout_schemes['num_key_value_heads']:
            qkv_header_table = get_table_string(all_layout_schemes)
            table += str(qkv_header_table)
        else:
            q_header_table, kv_header_table = get_table_string(all_layout_schemes)
            table = str(q_header_table) + "\n" + str(kv_header_table)
    return table


def get_llama_attn_best_layout_method_v2(global_tile_num, all_layout_schemes):
    best_layout_scheme_dict = {}
    for layout_scheme in all_layout_schemes:
        if layout_scheme['last_tile_num'] == global_tile_num:
            best_layout_scheme_dict = layout_scheme
            break
    return best_layout_scheme_dict


if __name__ == "__main__":
    num_attention_heads = 42
    num_key_value_heads = 6
    global_tile_num = 52
    all_layout_schemes = get_llama_attn_all_layout_method_v2(global_tile_num,
                                                             num_attention_heads,
                                                             num_key_value_heads,
                                                             head_dim=128,
                                                             min_tile_num=16,
                                                             max_tile_num=64)
    best_layout_scheme_dict = get_llama_attn_best_layout_method_v2(global_tile_num, all_layout_schemes)
    print(best_layout_scheme_dict)
    table1 = print_llama_layout_pretty_table_v2(all_layout_schemes)
    fp = open("layout_" + str(global_tile_num) + "_" + str(num_attention_heads) + "_" + str(num_key_value_heads) + "_v2.txt", "w", encoding='utf-8')
    fp.write(str(table1))
    fp.write("\n")

    table2 = print_llama_layout_pretty_table_v2(best_layout_scheme_dict)
    fp.write("*" * 50 + "best scheme" + "*" * 50)
    fp.write("\n")
    fp.write(str(table2))
    fp.close()
