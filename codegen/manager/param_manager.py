# system module
import os, subprocess

# standard module
import pickle

# self-build module
from AGOPS.codegen.base import GraphNodeCls
from AGOPS.codegen.container import ParamsCNTR


class ParamManager():

    def __init__(self) -> None:
        self.params: ParamsCNTR = None

    @staticmethod
    def create_by_args(name: str, is_share: bool = False):
        params_mgr = ParamManager()
        params = ParamsCNTR(name, is_share)
        params_mgr.set_params_info(params)
        return params_mgr

    ## Operator
    def bulid_base_info(self):
        self.params.hparams.set_info(True, True, True)

    # Base-set/load/dump-api
    def set_params_info(self, params: ParamsCNTR):
        assert self.params is None
        self.params = params

    def load(self, file_path: str):
        assert os.path.isfile(file_path)
        with open(file_path, "rb") as f:
            params = pickle.load(f)
        return params

    def dump(self):
        file_name = "param_mgr.pkl"
        file_path = os.path.join(os.getcwd(), file_name)
        with open(file_path, "wb") as f:
            pickle.dump(self.params, f)
        return file_path
