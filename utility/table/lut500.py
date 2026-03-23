import numpy as np
import torch.nn as nn
import torch
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import os
from AGOPS.lib import lut_500_acc as lut_500_acc
import warnings
import math

warnings.filterwarnings("ignore")


class muls(nn.ELU):

    def forward(self, x):
        return x * self.alpha


class dgelu(nn.ELU):

    def forward(self, x):
        sqrt_two_over_pi = torch.sqrt(torch.tensor(2 * torch.pi))

        # phi(x) = exp(-0.5 * x^2) / sqrt(2 * pi)
        phi_x = torch.exp(-0.5 * x.pow(2))
        # erf(x / sqrt(2))
        erf_x = torch.erf(x / torch.sqrt(torch.tensor(2.0)))
        # dgelu
        y = 0.5 * (1 + erf_x) + x * phi_x
        return y


class dswish(nn.ELU):

    def forward(self, x):
        sigmoid = 1 / (1 + np.exp(-x))
        y = sigmoid * (1 + x * (1 - sigmoid))
        return y


class quick_gelu(nn.ELU):

    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class newgelu(nn.Module):

    def forward(self, x):
        y = 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
        return y


def get_torch_function(func_type: str, arg=None):
    func = None
    if func_type == "elu":
        func = nn.ELU(arg)
    elif func_type == "leakyrelu":
        func = nn.LeakyReLU(arg)
    elif func_type == "gelu":
        func = nn.GELU()
    elif func_type == "sigmoid":
        func = nn.Sigmoid()
    elif func_type == "mish":
        func = nn.Mish()
    elif func_type == "softplus":
        func = nn.Softplus()
    elif func_type == "tanh":
        func = nn.Tanh()
    elif func_type == "swish":
        func = nn.SiLU()
    elif func_type == 'muls':
        func = muls(arg)
    elif func_type == 'dgelu':
        func = dgelu()
    elif func_type == 'dswish':
        func = dswish()
    elif func_type == 'silu':
        func = nn.SiLU()
    elif func_type == "quick_gelu":
        func = quick_gelu()
    elif func_type == "gelu_new":
        func = newgelu()
    else:
        assert 0, f"Unsupported fucntion type : {func_type}"
    return func


def torch_compute(input_data: np.array, func_type: str, func_arg=0.1):
    """Use pytorch built-in functions to compute

    Args:
        input_data (np.array): input_data
        func_type (str): pytorch function
        func_arg (float, optional): some functions need args. Defaults to 0.1.

    Returns:
        np.array(fp32): data after compute
    """
    func = get_torch_function(func_type, func_arg)
    res = torch.tensor(input_data.astype(np.float32))
    res = func(res)
    res = res.detach().numpy()
    return res


def lut_compute(input_data: np.array,
                in_dytpe: str,
                out_dtype: str,
                func_type: str,
                func_arg=0.1,
                use_optimize=True,
                y_list=[-1, 0, 1, 2],
                g_list=[-5, -4, -3, -2],
                b_list=[-6, 3]):
    """Use lut to compute

    Args:
        input_data (_type_): input data
        in_dytpe (str): input data dtype
        out_dtype (str): output data dtype
        func_type (str): function
        func_arg (float, optional): some function need arg, eg:leakyrelu. Defaults to 0.1.
        use_optimize (bool, optional): optimize mode change boundary values of table. Defaults to False.
        y_list(list, optional): The four index matching values (y0, y1, y2, y3) for the yellow area.
        g_list(list, optional): The four index matching values (g0, g1, g2, g3) for the green area.
        b_list(list, optional): The tow index matching values (bl, bu) for the blue area.

    Returns:
        np.array: data after lut compute
    """
    func_type = func_type.lower()
    lut_config = LUT500TableConfig(func_type, func_arg, use_optimize, y_list, g_list, b_list)
    table_dict = lut_config.table_dict

    lut_core = LUT500TableCompute(in_dytpe, out_dtype, table_dict, y_list, g_list, b_list)
    output_data = lut_core.run(input_data)
    return output_data


def get_lut_table_info(func_type="sigmoid", arg=0.1, use_opt=True, y=[-1, 0, 1, 2], g=[-5, -4, -3, -2], b=[-6, 3]):
    lut_cfg = LUT500TableConfig(func_type=func_type, func_arg=arg, use_optimize=use_opt, y_list=y, g_list=g, b_list=b)
    return lut_cfg.get_lut_table_info()


class LUT500TableCompute:

    def __init__(self, lut_in_dtype, lut_out_dtype, table_dict, y_list=[-1, 0, 1, 2], g_list=[-5, -4, -3, -2], b_list=[-6, 3]):
        """Init for lut compute

        Args:
            lut_in_dtype (str): input data dtype
            lut_out_dtype (str): output data dtype
            table_dict (dict): gen from LUT500TableConfig
        """
        self.lut_in_dtype = lut_in_dtype.lower()
        self.lut_out_dtype = lut_out_dtype.lower()
        self.table = {k.astype(np.float32): v.astype(np.float32) for k, v in table_dict.items()}
        self.y_list = y_list  # y g b
        self.g_list = g_list
        self.b_list = b_list

    def run(self, input_data):
        out_data = None
        cur_shape = input_data.shape
        input_data = input_data.flatten()
        if self.lut_in_dtype == 'fp16':
            input_data = input_data.astype(np.float16)
            input_data = input_data.astype(np.float32)
        elif self.lut_in_dtype == 'bf16':
            input_data = lut_500_acc.fp32_to_bf16(input_data)
        elif self.lut_in_dtype == 'tf32':
            input_data = lut_500_acc.fp32_to_tf32(input_data)

        out_data = lut_500_acc.lut_fp32(input_data, self.table, self.y_list, self.g_list, self.b_list)  # lut_compute

        if self.lut_out_dtype == 'fp16':
            out_data = out_data.astype(np.float16)
        elif self.lut_out_dtype == 'bf16':
            out_data = lut_500_acc.fp32_to_bf16(out_data)
        elif self.lut_out_dtype == 'tf32':
            out_data = lut_500_acc.fp32_to_tf32(out_data)

        out_data = out_data.reshape(cur_shape)
        return out_data


class LUT500TableConfig:

    def __init__(self, func_type, func_arg=0.1, use_optimize=True, y_list=[-1, 0, 1, 2], g_list=[-5, -4, -3, -2], b_list=[-6, 3]):
        """Used to generate table entries for LUT500.

        Args:
            func_type (str): pytorch function name
            func_arg (float, optional): some pytorch function need arg,eg leakyrelu. Defaults to 0.1.
            use_optimize (bool, optional): The boundaries of certain functions have been optimized to improve accuracy.. Defaults to False.
            y_list (list, optional): yellow exp list. Defaults to [-1, 0, 1, 2].
            g_list (list, optional): green exp list. Defaults to [-5, -4, -3, -2].
            b_list (list, optional): blue exp list. Defaults to [-6, 3].
        """
        self.bl, self.bu = b_list
        self.g0, self.g1, self.g2, self.g3 = g_list
        self.y0, self.y1, self.y2, self.y3 = y_list

        self.func_type = func_type.lower()
        self.func_arg = func_arg
        self.func = get_torch_function(self.func_type, self.func_arg)
        self.use_optimize = use_optimize
        self.table_dict = None
        self.__get_tabel_dict()

    def __get_tabel_dict(self):
        if self.use_optimize:
            self.table_dict = self.__gen_lut_table_opt()
        else:
            self.table_dict = self.__gen_lut_table()
        return self.table_dict

    def __gen_lut_table(self):
        """Main function to gen lut. 
        There are requirements for the generation order

        Returns:
            dict(len==292): {idx0(float):[k0(np.fp16), b0(np.fp16)]], idx1(float):[k1(np.fp16), b1(np.fp16)]], ...}
        """
        lut_table_list = []  # LUT
        # yellow positive number
        for exp in [self.y0, self.y1, self.y2, self.y3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 5):
                lut_table_list.append(elem)
        # yellow negative number
        for exp in [self.y0, self.y1, self.y2, self.y3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 5, -1.0):
                lut_table_list.append(elem)
        # green positive number
        for exp in [self.g0, self.g1, self.g2, self.g3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 2):
                lut_table_list.append(elem)
        # green negative number
        for exp in [self.g0, self.g1, self.g2, self.g3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 2, -1.0):
                lut_table_list.append(elem)
        # blue positive number
        for exp in [self.bl, self.bu]:
            for elem in self.__gen_lut_by_exp_frac(exp, 0):
                lut_table_list.append(elem)
        # blue negative number
        for exp in [self.bl, self.bu]:
            for elem in self.__gen_lut_by_exp_frac(exp, 0, -1.0):
                lut_table_list.append(elem)

        lut_table_list = np.array(lut_table_list, dtype=np.float16)
        lut_table_dict = {sub_arr[0]: sub_arr[1:] for sub_arr in lut_table_list}  # elem -> {val, [k, b]}
        return lut_table_dict

    def __gen_lut_table_opt(self):
        lut_table_list = []  # LUT
        # yellow positive number
        for exp in [self.y0, self.y1, self.y2, self.y3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 5):
                lut_table_list.append(elem)
        # yellow negative number
        for exp in [self.y0, self.y1, self.y2, self.y3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 5, -1.0):
                lut_table_list.append(elem)
        # green positive number
        for exp in [self.g0, self.g1, self.g2, self.g3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 2):
                lut_table_list.append(elem)
        # green negative number
        for exp in [self.g0, self.g1, self.g2, self.g3]:
            for elem in self.__gen_lut_by_exp_frac(exp, 2, -1.0):
                lut_table_list.append(elem)
        # blue
        for exp in [self.bl, self.bu]:
            if self.func_type == 'swish' and exp == self.bu:
                lut_table_list.append([2**self.bu, 1, 0])
            else:
                for elem in self.__gen_lut_by_exp_frac(exp, 0):
                    lut_table_list.append(elem)
        # blue
        for exp in [self.bl, self.bu]:
            if self.func_type == 'swish' and exp == self.bu:
                lut_table_list.append([-2**self.bu, 0, 0])
            else:
                for elem in self.__gen_lut_by_exp_frac(exp, 0, -1.0):
                    lut_table_list.append(elem)

        lut_table_list = np.array(lut_table_list, dtype=np.float16)
        lut_table_list = {sub_arr[0]: sub_arr[1:] for sub_arr in lut_table_list}  # elem -> {val, [k, b]}
        return lut_table_list

    def __gen_lut_by_exp_frac(self, exp, frac, sign=1.0):
        tmp_lut_table = []

        pre_value = torch.tensor(sign * 2**(exp) * (1 + 2**(-frac) * 0), dtype=torch.float64)
        pre_res = self.func(pre_value)
        
        if frac == 0:
            if exp > 0:
                cur_value = torch.tensor(sign * torch.finfo(torch.float16).max, dtype=torch.float64)
                cur_res = self.func(cur_value)
                k = (cur_res - pre_res) / (cur_value - pre_value)
                b = pre_res - pre_value * k
                tmp_lut_table.append([pre_value.detach().numpy(), k.detach().numpy(), b.detach().numpy()])
                return tmp_lut_table
            elif exp < 0:
                cur_value = torch.tensor(sign * torch.finfo(torch.float16).tiny, dtype=torch.float64)
                cur_res = self.func(cur_value)
                k = (cur_res - pre_res) / (cur_value - pre_value)
                b = pre_res - pre_value * k
                tmp_lut_table.append([pre_value.detach().numpy(), k.detach().numpy(), b.detach().numpy()])
                return tmp_lut_table

        for i in range(1, 2**frac + 1):
            cur_value = torch.tensor(sign * 2**(exp) * (1 + 2**(-frac) * i), dtype=torch.float64)
            cur_res = self.func(cur_value)
            k = (cur_res - pre_res) / (cur_value - pre_value)
            b = pre_res - pre_value * k
            tmp_lut_table.append([pre_value.detach().numpy(), k.detach().numpy(), b.detach().numpy()])
            pre_value = cur_value
            pre_res = cur_res

        return tmp_lut_table

    def get_lut_table_info(self):
        """Output table information for LUT500.
        """
        table_list = []
        for k, v in self.table_dict.items():
            v = np.flip(v)
            for x in v:
                table_list.append(x)
        # y_list = [self.y0, self.y1, self.y2, self.y3]
        # g_list = [self.g0, self.g1, self.g2, self.g3]
        # b_list = [self.bl, self.bu]
        ygb_args = [self.y0, self.y1, self.y2, self.y3, self.g0, self.g1, self.g2, self.g3, self.bl, self.bu]
        offset_ygb_args = [a + 127 for a in ygb_args]
        table_ndarray = np.array(table_list, dtype=np.float16)
        ygb_args_ndarray = np.array(offset_ygb_args, dtype=np.uint8)
        return table_ndarray, ygb_args_ndarray


def draw_fig(attribute, data_l, data_r, num, output_dir):
    from sklearn.metrics import mean_squared_error
    from sklearn.metrics import mean_absolute_error
    from sklearn.metrics import r2_score

    func_type = attribute['func_type']
    func_arg = attribute['func_arg']
    lut_in_dtype = attribute['lut_in_dtype']
    lut_out_dtype = attribute['lut_out_dtype']
    opt = attribute['lut_use_optimize']

    os.makedirs("fig", exist_ok=True)
    os.makedirs("fig/" + output_dir, exist_ok=True)

    input_data = None
    if lut_in_dtype.lower() == 'fp16':
        input_data = (np.linspace(data_l, data_r, num=num)).astype(np.float16)
    elif lut_in_dtype.lower() == 'bf16':
        input_data = (np.linspace(data_l, data_r, num=num)).astype(np.float32)
    elif lut_in_dtype.lower() == 'fp32':
        input_data = (np.linspace(data_l, data_r, num=num)).astype(np.float32)
    elif lut_in_dtype.lower() == 'tf32':
        input_data = (np.linspace(data_l, data_r, num=num)).astype(np.float32)

    output_data1 = lut_compute(input_data, lut_in_dtype, lut_out_dtype, func_type, func_arg, opt)
    output_data2 = torch_compute(input_data, func_type, func_arg)

    output_df1 = pd.DataFrame({'x': input_data, 'y': output_data1})
    output_df2 = pd.DataFrame({'x': input_data, 'y': output_data2})
    abs_error_df = pd.DataFrame({'x': input_data, 'y': output_data1 - output_data2})
    relative_error_df = pd.DataFrame({'x': input_data, 'y': (output_data1 - output_data2) / output_data2})

    cos_sim = output_data2.dot(output_data1) / (np.linalg.norm(output_data2) * np.linalg.norm(output_data1))

    mae = mean_absolute_error(output_data2, output_data1)
    mse = mean_squared_error(output_data2, output_data1)
    sse = np.sum((output_data2 - output_data1)**2)
    r2 = r2_score(output_data2, output_data1)

    print('{}MAE = '.format(lut_in_dtype), mae)
    print('{}MSE = '.format(lut_in_dtype), mse)
    print('{}SSE = '.format(lut_in_dtype), sse)
    print('{}R^2 = '.format(lut_in_dtype), r2)
    print('{}COS_SIM = '.format(lut_in_dtype), '{:.18f}'.format(cos_sim))

    plt.figure(figsize=(20, 10))

    sns.lineplot(x='x', y='y', data=output_df1)
    sns.lineplot(x='x', y='y', data=output_df2)
    plt.title("compair({}) MSE = {}".format(func_type, mse))
    plt.savefig('./fig/{}/{}_compair.png'.format(output_dir, func_type))
    plt.clf()

    sns.lineplot(x='x', y='y', data=output_df1)
    plt.title("LUT simulate({})".format(func_type))
    plt.savefig('./fig/{}/{}_simu.png'.format(output_dir, func_type))
    plt.clf()

    sns.lineplot(x='x', y='y', data=abs_error_df)
    plt.title("abs error({})".format(func_type))
    plt.savefig('./fig/{}/{}_abs_error.png'.format(output_dir, func_type))
    plt.clf()

    sns.lineplot(x='x', y='y', data=relative_error_df)
    plt.title("relative error({})".format(func_type))
    plt.savefig('./fig/{}/{}_relative_error.png'.format(output_dir, func_type))
    plt.clf()


def draw_demo():
    import numpy as np
    scalar = np.float32(1 / np.sqrt(128))
    attribute = {'func_type': 'muls', 'lut_in_dtype': 'fp32', 'lut_out_dtype': 'fp32', 'func_arg': scalar, 'lut_use_optimize': True}
    o_dir = "{}_{}{}".format(attribute['func_type'], attribute['lut_in_dtype'], '_opt' if attribute['lut_use_optimize'] else '')
    draw_fig(attribute=attribute, data_l=-10, data_r=10, num=2000, output_dir=o_dir)


def draw_dgelu_demo():
    import numpy as np
    scalar = np.float32(1 / np.sqrt(128))
    attribute = {'func_type': 'dgelu', 'lut_in_dtype': 'fp32', 'lut_out_dtype': 'fp32', 'func_arg': 0.1, 'lut_use_optimize': True}
    o_dir = "{}_{}{}".format(attribute['func_type'], attribute['lut_in_dtype'], '_opt' if attribute['lut_use_optimize'] else '')
    draw_fig(attribute=attribute, data_l=-10, data_r=10, num=2000, output_dir=o_dir)


def draw_dswish_demo():
    import numpy as np
    scalar = np.float32(1 / np.sqrt(128))
    attribute = {'func_type': 'dswish', 'lut_in_dtype': 'fp32', 'lut_out_dtype': 'fp32', 'func_arg': 0.1, 'lut_use_optimize': True}
    o_dir = "{}_{}{}".format(attribute['func_type'], attribute['lut_in_dtype'], '_opt' if attribute['lut_use_optimize'] else '')
    draw_fig(attribute=attribute, data_l=-5, data_r=5, num=2000, output_dir=o_dir)


def time_demo():
    import time
    import datetime
    starttime = time.time()
    start = datetime.datetime.now()
    print("Program starttime: ", start)
    input_data = (np.linspace(-10, 10, num=4096 * 11008)).astype(np.float32)
    output_data = lut_compute(input_data, 'bf16', 'bf16', 'swish', use_optimize=True)
    endtime = time.time()
    print("Program runtime: ", endtime - starttime, 's')


def use_to_compute_demo():
    input_data = (np.linspace(-8, 8, num=100)).astype(np.float32)
    output_data = lut_compute(input_data, 'bf16', 'bf16', 'swish', use_optimize=True)
    print(output_data)


if __name__ == "__main__":
    # draw_demo()
    draw_dswish_demo()
    time_demo()
    get_lut_table_info(func_type="dswish")
