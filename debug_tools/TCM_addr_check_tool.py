import re
import json
import argparse

FITLESS_LIST = []

wt_inst = ["wdma"]
rd_inst = []


def extract_functions(content):
    func_pattern = re.compile(r'(?P<return_type>\w[\w\s\*])\s+(?P<func_name>\w+)\s*\((?P<params>.*?)\)\s*\{', re.DOTALL)

    functions = []
    index = 0

    while index < len(content):
        #out = re.findall(func_pattern, content, re.DOTALL)
        match = func_pattern.search(content, index)
        if not match:
            break

        return_type = match.group("return_type").strip()
        func_name = match.group("func_name").strip()
        params = match.group("params").strip()

        func_start = match.end()

        body = ''
        stack = []
        i = func_start
        while i < len(content):
            char = content[i]
            body += char
            if char == '{':
                stack.append('{')
            elif char == '}':
                stack.pop()
                if len(stack) == 0:
                    break

            i += 1

        functions.append({"return_type": return_type, 'func_name': func_name, "params": params, 'body': body.strip()})

        index = i

        return functions


def re_reg_match(cfg_name, cfg):
    pattern = rf'\b{cfg_name}\s*\|\([a-z0-9]+?\|0x[a-z0-9]+?\)\s*([^#\n]+)'
    return re.findall(pattern, cfg, re.DOTALL)


def extract_wdma_functions(func_name, content, stand_dict):
    global FITLESS_LIST

    wdma_pattern = r'/\*{4,}\s*[.\s]*?#.+?\s*?\*{4,}/'
    # wdma_pattern = r'/\*{4,}\s*[.\s]*?#.+WDMAConfig.*?\*{4,}/'

    wdma_cfgs = re.findall(wdma_pattern, content, re.DOTALL)
    # wdma_cfgs = re.findall(wdma_pattern, content, )

    wdma_addr_info = []

    for cfg in wdma_cfgs:
        if 'WDMA' not in cfg:
            continue

        dst_type = re_reg_match("dst_type", cfg)
        if len(dst_type) > 0 and int(dst_type[0], 2) != 0:
            continue

        region_match = re_reg_match("offset_sel", cfg)
        cal_mode = re_reg_match("dst_base_en", cfg)

        if len(cal_mode) == 0 or int(cal_mode[0], 2) == 0:
            addr_match = re_reg_match("dst_address", cfg)
            length_match = re_reg_match("dst_length", cfg)
            region_value = int(region_match[0], 2)
            addr_value = int(addr_match[0], 2)
            size_value = int(length_match[0], 2)
            st_addr = addr_value
            end_addr = addr_value + size_value

        else:
            region_value = int(region_match[0], 2)
            addr_match = re_reg_match("dst_address", cfg)
            len_dict = dict()
            str_dict = dict()
            lenth = 0
            for i in range(4):
                len_n = f"len_{i}"
                try:
                    len_dict[len_n] = int(re_reg_match(f"dst_len{i}", cfg)[0], 2)
                except:
                    len_dict[len_n] = 1

                str_n = f"str_{i}"
                try:
                    str_dict[str_n] = int(re_reg_match(f"dst_str{i}", cfg)[0], 2)
                except:
                    str_dict[str_n] = 0

                len += len_dict[len_n] * str_dict[str_n]
            addr_value = int(addr_match[0], 2)
            st_addr = addr_value
            size_value = len * 128
            end_addr = addr_value + size_value
            # continue

        match_flag = 0
        Address_fit = 1
        for mem_info in stand_dict:
            region_info = mem_info["tcm_region"]
            addr_info = mem_info["addr"]
            size_info = mem_info["size"]

            if region_info == region_value:
                match_flag = 1
                if st_addr >= addr_info and end_addr <= addr_info + size_info:
                    Address_fit = 1
                    break
                else:
                    Address_fit = 0
            else:
                Address_fit = 0

        wdma_addr_info.append((region_value, addr_value, size_value, match_flag, Address_fit))
        if match_flag * Address_fit == 0:
            print(func_name + "'s WDMA is not fit to the TCM ADDR")
            FITLESS_LIST.append(func_name)

    return wdma_addr_info


wt_addr_func_dict = {"wdma": extract_wdma_functions}

rd_addr_func_dict = {}


class addr_check_tool:

    def __init__(self, file_path, check_json_path="./addr_check.json", ops_json_path="./ops_memory.json"):
        self.file_path = file_path
        self.check_json_path = check_json_path
        #self.check_json_path = os.path.dirname(os.path.abspath(cfg_json_path))+"/mem_chec"
        self.ops_json_path = ops_json_path
        self.addr_dict = dict()
        self.content = None
        self.ops_mem_dict = dict()
        self.stand_dict = dict()

    def read_file(self):
        with open(self.file_path, 'r', encoding='utf-8') as file:
            self.content = file.read()

        with open(self.ops_json_path, "r", encoding='utf-8') as file:
            self.ops_mem_dict = json.load(file)

    def extract_func(self):
        self.read_file()

        #import pdb;pdb.set_trace()

        # func_pattern = r'void\s+(\w+)\s*\(([^)]*)\)\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
        # func_pattern = re.compile(r'void\s+\(\w+)\s*((.*?)\)\s*\{',re.DOTALL)
        func_pattern = r'void\s+(\w+)\s*\(([^)]*)\)(.*?)(?=void)'

        functions = re.findall(func_pattern, self.content, re.DOTALL)
        func_names = [func[0] for func in functions]
        for func in functions:
            func_name = func[0]
            func_body = func[2]
            self.func_name = func_name
            try:
                self.stand_dict = self.ops_mem_dict[func_name]
            except:
                print(f"There is no op name as {func_name} in ops_memory.json, Please check it!!!")

            if func_name in ["main", "MAIN", "Main"]:
                continue
            else:
                self.addr_dict[func_name] = dict()
                self.addr_dict[func_name]["wt"] = self.wt_addr_check(func_body)
                self.addr_dict[func_name]["rd"] = self.rd_addr_check(func_body)

        #import pdb;pdb.set_trace()
        with open(self.check_json_path, "w") as f:
            json.dump(self.addr_dict, f, indent=4)

        print("Addr check json produced successfully with the path: " + self.check_json_path)
        if len(FITLESS_LIST) == 0:
            print("*" * 20)
            print("      PASS!!!  ")
            print("*" * 20)
        else:
            print("*" * 20)
            print("    PASS!!!  ")
            print("*" * 20)
            for ops in FITLESS_LIST:
                print(ops + " is not fitted to the TCM address")

    def wt_addr_check(self, content):
        wt_addr_check_dict = dict()
        for inst in wt_inst:
            func = wt_addr_func_dict[inst]
            wt_addr_check_dict[inst] = func(self.func_name, content, self.stand_dict)

        return wt_addr_check_dict

    def rd_addr_check(self, content):
        rd_addr_check_dict = dict()
        for inst in rd_inst:
            func = rd_addr_func_dict[inst]
            rd_addr_check_dict[inst] = func(self.func_name, content, self.stand_dict)
        return rd_addr_check_dict


def main():
    # import pdb;pdb.set_trace()
    parser = argparse.ArgumentParser(description="Produce TCM addr check json!")
    parser.add_argument("-f", "--file_path", type=str, default="./test.c", help="test.py path", required=False)
    parser.add_argument("-c", "--check_json_path", type=str, default="./addr_check.json", required=False, help="addr_check.json path")
    parser.add_argument("-o", "--ops_json_path", type=str, default="./ops_memory.json", required=False, help="ops_memory.json path")
    args = parser.parse_args()

    addr_checker = addr_check_tool(args.file_path, args.check_json_path, args.ops_json_path)
    # addr_checker = addr_check_tool("./test.c","./addr_check.json","./ops_memory.json" )

    addr_checker.extract_func()


# import pdb;pdb.set_trace()
if __name__ == '__main__':
    main()
