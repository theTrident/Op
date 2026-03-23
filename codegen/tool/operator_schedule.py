import os, subprocess
from AGOPS.config import DEBUG_MODE
if not DEBUG_MODE:
    import AGOPS.engine as ENGINE_MAPPING
else:
    ENGINE_MAPPING = None
from AGOPS.codegen.base import Max_INST_Size, run_simulator, log_op
from AGOPS.codegen.container import gen_op_cntr
from AGOPS.codegen.manager import ParamManager, StreamManager, RuntimeManager, BinManager
from AGOPS.utility import clear_op_vars, GraphMode, TCMOffset


def run_compiling(op_info, op_type, op_name='op_name', mode=GraphMode.inference, is_share=False):
    """
    run single operator 
    """
    # op-cntr
    op_cntr = gen_op_cntr(op_name, op_type, op_info)
    # stream
    param_mgr = ParamManager.create_by_args(op_name, is_share)
    param_mgr.bulid_base_info()

    stream_mgr = StreamManager(param_mgr.params)
    stream_mgr.codegen_node(op_cntr, mode=mode)
    stream_mgr.build_stream_info(cfg_addr=op_cntr.attrs['cfg_addr'])

    # bin_mgr = BinManager(param_mgr.params)
    # bin_mgr.save_tile_to_bin()

    runtime_mgr = RuntimeManager(param_mgr.params)

    return runtime_mgr


def temp_replace_test_file(var_dict):
    new_test = []
    with open("test.c", "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if "int main" not in line:
                new_test.append(line)
            else:
                if "int main(void)" in line:
                    new_test.append(line)
                else:
                    new_test.append("int main(void) {\n")
                    args_list = line.strip().split('(')[-1].split(')')[0].split(',')
                    args_list = [arg.replace("*", "").split() for arg in args_list]
                    for arg in args_list:
                        assert arg[1] in var_dict
                        val = var_dict[arg[1]]
                        if isinstance(val, list):
                            cur_val = str(val).replace("[", "{").replace("]", "}")
                            new_test.append(f"{arg[0]} {arg[1]}[{len(val)}] = {cur_val};\n")
                        else:
                            new_test.append(f"{arg[0]} {arg[1]} = {val};\n")
    new_test = "".join(new_test)
    with open("test.c", "w") as f:
        f.write(new_test)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    default_db500_root = os.path.join(current_dir, '..', '..')
    default_db500_root = os.path.abspath(default_db500_root)  # 转换为绝对路径
    RiscvInstCMD = os.path.join(os.getenv('DB500_ROOT', default_db500_root), 'codegen/base/gen_inst.sh norm')
    return_status = subprocess.run(f"{RiscvInstCMD}", shell=True)
    if return_status.returncode != 0:
        assert False, f"Please check test.c"


def run_testing(runtime_mgr, var_dict, op_info, op_type, op_name='op_name', is_compare=False, op_offset=None):
    """
    run single operator 
    """
    if op_offset is None:
        op_offset = {
            TCMOffset.Inst: 0x0,
            TCMOffset.Config: Max_INST_Size,
            TCMOffset.Offline: Max_INST_Size,
            TCMOffset.Online: Max_INST_Size, 
            TCMOffset.KVcache: Max_INST_Size,
            TCMOffset.Custom: Max_INST_Size
        }
    # replace
    param_mgr = ParamManager.create_by_args(op_name)
    param_mgr.bulid_base_info()
    ring_map = [int(tile, 16) for tile in param_mgr.params.cparams.tile_map]
    var_dict['ring_map'] = ring_map
    if 'AGOPS_REBORN' in os.environ and os.environ['AGOPS_REBORN'] == "1":
        temp_replace_test_file(var_dict)
    # gen op_container and engine_func
    op_cntr = gen_op_cntr(op_name, op_type, op_info)
    op_cntr_clone = clear_op_vars(op_cntr, var_dict)
    log_op(op_cntr_clone)
    # engine_result
    if is_compare:
        engine_func = ENGINE_MAPPING.get_operator(op_type)
        engine_func(op_cntr_clone.input_tensors, op_cntr_clone.output_tensors, op_cntr_clone.attrs)
    runtime_mgr.build_base_info(op_cntr=op_cntr, var_dict=var_dict, model_offset=op_offset, cfg_addr=op_cntr.attrs['cfg_addr'], compare=is_compare)

    if 'server_chip_die_info' not in op_info[2]:
        # npu_simulator
        run_simulator("npu_simulator ./")
        if is_compare:
            return BinManager.load_cntr_outs_from_bin(op_cntr_clone, is_compare)
    else:
        # server_simulator
        server_chip_die_info = op_info[2]['server_chip_die_info']
        server_num, chip_num, die_num = server_chip_die_info[0], server_chip_die_info[1], server_chip_die_info[2]

        all_folds_name = []
        for server_id in range(server_num):
            for chip_id in range(chip_num):
                for die_id in range(die_num):
                    folder_name = 'die_' + str(server_id) + str(chip_id) + str(die_id)
                    all_folds_name.append(folder_name)
                    if not os.path.exists(folder_name):
                        os.makedirs(folder_name)
                        print(f"folder '{folder_name}' created")
                    else:
                        print(f"folder '{folder_name}' has been created")

        for fold in all_folds_name:
            os.system(f'cp -rf ./test.c ./test  ./runtime.cfg ./tile.map ./tile_map.h ./{fold}')
            os.system(f'cp -rf *bin  ./{fold}')

        def gen_server_config(server_num, chip_num, die_num, topo_type=1):
            file = open("runtime_server.cfg", "w")
            file.write(f"server_num = {server_num}\nchip_num = {chip_num}\ndie_num = {die_num}\ntopo_type = {topo_type}")
            file.close()

        gen_server_config(server_num, chip_num, die_num, chip_num)
        run_simulator("server_simulator ./")
