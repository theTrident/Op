import networkx as nx
from typing import Dict, Any, List, Optional
from enum import Enum
from abc import abstractclassmethod
from AGOPS.operator_compiler.task.common import OpInfo, LayoutKind, TensorInfo, DataOperation
from AGOPS.utility.data.shape_norm import is_broadcast, broadcast_canonicalization, check_broadcast_state, trans_merge_same_state
from AGOPS.utility.data.common import prod
from AGOPS.utility.task import ExprProxy


class NodeType(Enum):
    INPUT = "input"
    OPERATION = "operation"
    CONDITION = "condition"
    LOOP = "loop"
    MERGE = "merge"


class DAGSimulator:

    def __init__(self):
        self.dag = nx.DiGraph()

    def add_input_node(self, name: str, value: Any) -> None:
        """Add input node"""
        self.dag.add_node(name, type=NodeType.INPUT, value=value)

    def add_operation_node(self, name: str, operation: str) -> None:
        """Add operation node"""
        self.dag.add_node(name, type=NodeType.OPERATION, operation=operation)

    def add_condition_node(self, name: str, condition: str) -> None:
        """Add condition node (if/else)"""
        self.dag.add_node(name, type=NodeType.CONDITION, condition=condition)

    def add_loop_node(self, name: str, loop_type: str) -> None:
        """Add loop node (while/for)"""
        self.dag.add_node(name, type=NodeType.LOOP, loop_type=loop_type)

    def add_merge_node(self, name: str) -> None:
        """Add merge node to combine control flow paths"""
        self.dag.add_node(name, type=NodeType.MERGE)

    def add_edge(self, from_node: str, to_node: str, label: Optional[str] = None) -> None:
        """Add edge with optional label for control flow"""
        self.dag.add_edge(from_node, to_node, label=label)

    def get_node_info(self) -> Dict[str, Dict[str, Any]]:
        """Get node information"""
        node_info = {}
        for node in self.dag.nodes():
            node_data = self.dag.nodes[node]
            node_info[node] = {
                "type": node_data["type"],
                "operation": node_data.get("operation"),
                "condition": node_data.get("condition"),
                "loop_type": node_data.get("loop_type"),
                "value": node_data.get("value"),
                "inputs": list(self.dag.predecessors(node)),
                "outputs": list(self.dag.successors(node)),
                "edge_labels": {pred: self.dag.edges[pred, node].get("label") for pred in self.dag.predecessors(node)}
            }
        return node_info

    def traverse_operation_nodes(self) -> List[Dict[str, Any]]:
        """Traverse all operation type nodes

        Returns:
            List[Dict[str, Any]]: List containing information about operation nodes, each node info includes:
                - name: Node name
                - operation: Operation type
                - inputs: List of input nodes
                - outputs: List of output nodes
                - edge_labels: Dictionary of input edge labels
        """
        operation_nodes = []
        for node in self.dag.nodes():
            node_data = self.dag.nodes[node]
            if node_data.get("type") == NodeType.OPERATION:
                operation_nodes.append({
                    "name": node,
                    "operation": node_data.get("operation"),
                    "inputs": list(self.dag.predecessors(node)),
                    "outputs": list(self.dag.successors(node)),
                    "edge_labels": {pred: self.dag.edges[pred, node].get("label") for pred in self.dag.predecessors(node)}
                })
        return operation_nodes


class BaseAnalyzer(object):

    def __init__(self, i_list, o_list, attrs) -> None:
        self.noc_list = [False] * len(i_list)
        self.attrs = attrs
        self.graph = None
        self.op_info = None
        self.tensor_infos = None
        self.i_dtype = []
        self.o_dtype = []
        self.i_list = i_list
        self.o_list = o_list
        self.i_shape = []
        self.o_shape = []
        self.gen_shape_and_dtype(i_list, o_list)

    def gen_shape_and_dtype(self, i_list, o_list):
        self.i_shape = [_.shape for _ in i_list]
        self.o_shape = [_.shape for _ in o_list]
        for _ in i_list:
            self.i_dtype.append(_.dtype)
        for _ in o_list:
            self.o_dtype.append(_.dtype)

    def tile_split(self):
        for t in [*self.i_list, *self.o_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                assert t.shape[t.tile_map.axis] == t.tile_map.tile_num, '[Task][add]-nonsupport tile num != axis.'
                new_shape = t.shape
                new_shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num
                t.reshape(tuple(new_shape))

    @abstractclassmethod
    def build_parallelism_strategy(self):
        ...

    @abstractclassmethod
    def gen_resource_constriant(self):
        ...

    @abstractclassmethod
    def construct_computation_graph(self):
        ...

    @abstractclassmethod
    def configure_memory_access_pattern(self):
        ...

    @abstractclassmethod
    def generate_operation_metadata(self):
        ...

    @abstractclassmethod
    def preprocess_metadata(self):
        ...

    def execute(self):
        self.preprocess_metadata()
        self.generate_operation_metadata()
        self.build_parallelism_strategy()
        self.configure_memory_access_pattern()
        self.gen_resource_constriant()
        self.construct_computation_graph()
        return self.op_info, self.tensor_infos, self.graph


class GemmAnalyzer(BaseAnalyzer):

    def __init__(self, i_list, o_list, attrs) -> None:
        super().__init__(i_list, o_list, attrs)
        self.tensor_infos = [0] * (len(i_list) + len(o_list))

    def construct_computation_graph(self):
        simulator = DAGSimulator()
        simulator.add_input_node("i_feature", 'feature')
        simulator.add_input_node("weight", "weight")
        if len(self.i_list) == 3:
            simulator.add_input_node('bias', 'bias')

        simulator.add_operation_node('load_i_feature', 'load')
        simulator.add_operation_node('gemm', 'compute')
        simulator.add_operation_node('store_o_feature', 'store')
        simulator.add_edge('i_feature', 'load_i_feature')
        simulator.add_edge('load_i_feature', 'gemm')
        simulator.add_edge('gemm', 'store_o_feature')
        self.graph = simulator.traverse_operation_nodes()


class BMMAnalyzer(GemmAnalyzer):

    def __init__(self, i_list, o_list, attrs) -> None:
        super().__init__(i_list, o_list, attrs)
        self.tensor_infos = [0] * (len(i_list) + len(o_list))

    def generate_operation_metadata(self):
        self.op_info = OpInfo('BMM', self.i_list, self.o_list)
        self.op_info.add_attribute('k', self.i_shape[0][-3] * self.i_shape[0][-1])
        self.op_info.add_attribute('n', self.o_shape[0][-3] * self.o_shape[0][-1])
        self.op_info.add_attribute('h', self.i_shape[0][1])

    def configure_memory_access_pattern(self):
        self.tensor_infos[0] = TensorInfo(DataOperation.LOAD, LayoutKind.BKMK16, LayoutKind.KMK16, self.i_list[0].addr, self.i_dtype[0],
                                          self.i_shape[0], self.i_shape[0][1])
        self.tensor_infos[0].tiling_axis = -2
        self.tensor_infos[1] = TensorInfo(DataOperation.LOAD, LayoutKind.BNKN16K16, LayoutKind.NKN16K16, self.i_list[1].addr, self.i_dtype[1],
                                          self.i_shape[1], self.i_shape[1][1])
        self.tensor_infos[2] = TensorInfo(DataOperation.STROE, LayoutKind.BKMK16, LayoutKind.KMK16, self.o_list[0].addr, self.o_dtype[0],
                                          self.o_shape[0], self.o_shape[0][1])
        self.tensor_infos[2].tiling_axis = -2


class RDMsAnalyzer(BaseAnalyzer):

    def __init__(self, i_list, o_list, attrs) -> None:
        super().__init__(i_list, o_list, attrs)
        self.tensor_infos = [0] * (len(i_list) + 1)

    def generate_operation_metadata(self):
        self.op_info = OpInfo('RDMs', self.i_list, self.o_list)
        self.op_info.add_attribute('scalar', self.attrs['scalar'])

    def configure_memory_access_pattern(self):
        self.tensor_infos[0] = TensorInfo(DataOperation.LOAD, LayoutKind.MK, LayoutKind.MK, self.i_list[0].addr, self.i_dtype[0], self.i_shape[0])
        self.tensor_infos[0].tiling_axis = -2
        self.tensor_infos[1] = TensorInfo(DataOperation.STROE, LayoutKind.MK, LayoutKind.MK, self.o_list[0].addr, self.o_dtype[0], self.o_shape[0])
        self.tensor_infos[1].tiling_axis = -2

    # TODO
    def construct_computation_graph(self):
        ...


class VVVAnalyzer(BaseAnalyzer):

    def __init__(self, i_list, o_list, attrs) -> None:
        super().__init__(i_list, o_list, attrs)
        self.tensor_infos = [0] * (len(i_list) + 1)

    def layout_make_sure(self, shape):
        if len(shape) in [3] and shape[-1] == 16:
            layout = LayoutKind.KMK16
        elif len(shape) in [4]:
            layout = LayoutKind.KMM16K16
        elif len(shape) == 2 and shape[-1] != 1 and shape[-2] != 1:
            layout = LayoutKind.MK
        elif len(shape) == 2 and shape[-1] == 1:
            layout = LayoutKind.M1
        elif len(shape) == 2 and shape[-2] == 1:
            layout = LayoutKind.M
        elif len(shape) == 1:
            layout = LayoutKind.ELEMENT_WISE
        else:
            layout = None

        return layout

    def generate_operation_metadata(self):
        self.op_info = OpInfo(self.attrs['vvv_op'], self.i_list, self.o_list)
        layout_in0 = self.layout_make_sure(self.op_info.i_list[0].shape)
        layout_in1 = self.layout_make_sure(self.op_info.i_list[1].shape)

        self.op_info.add_attribute('layout_in0', layout_in0)
        self.op_info.add_attribute('layout_in1', layout_in1)
        self.op_info.add_attribute('tile_n', False)



    def tile_split(self):
        for t in [*self.i_list, *self.o_list]:
            if t.tile_map is not None:
                shape = list(t.shape)
                if len(shape) == 1:
                    continue
                shape[t.tile_map.axis] = shape[t.tile_map.axis] // t.tile_map.tile_num
                t.shape = tuple(shape)

    def preprocess_metadata(self):
        self.tile_split()
        if is_broadcast(self.i_list[0], self.i_list[1]):
            if ExprProxy(self.i_list[0].shape[1]) ==ExprProxy(1):
                l_s, r_s = self.i_list[0].shape[1:], self.i_list[1].shape[1:]
            else:
                l_s, r_s = broadcast_canonicalization(self.i_list[0].shape[1:], self.i_list[1].shape[1:])
            if len(l_s) > 3:
                self.trans_record = []
                iter_l_s = l_s
                iter_r_s = r_s
                while 1:
                    state = check_broadcast_state(iter_l_s, iter_r_s)
                    order = trans_merge_same_state(state, len(state) - 3 - 1)
                    after_trans_l = [iter_l_s[o] for o in order]
                    after_trans_r = [iter_r_s[o] for o in order]
                    self.trans_record.append((order, iter_l_s, iter_r_s))
                    iter_l_s, iter_r_s = broadcast_canonicalization(after_trans_l, after_trans_r)
                    if len(iter_l_s) <= 3:
                        break

            self.i_list[0].reshape(l_s)
            self.i_list[1].reshape(r_s)
            o_s = self.o_list[0].shape[1:]
            #self.o_list[0].reshape(o_s)
            self.o_list[0].reshape(l_s)
            #add broadcast attrs
            assert len(l_s) in [2, 3], 'unsupport other shape type'
            state = check_broadcast_state(l_s, r_s)

            if state[0] == 0 and state[1] == 1:
                self.attrs['broadcast'] = 'm_packed'
            elif state[0] == 1 and state[1] == 0:
                self.attrs['broadcast'] = 'n'
            elif state[0] == 0 and state[1] == 3:
                self.attrs['broadcast'] = 'n'
                # reshape k',m,k16 to k',m',m4,m4*k16
                shape_0 = self.i_list[0].shape 
                if shape_0[-1]*shape_0[-2]<131072:
                    new_shape_0 = (shape_0[0], 4, shape_0[1]//4 , shape_0[2])
                else:
                    new_shape_0 = (shape_0[0], shape_0[-1]*shape_0[-2]//32768,32768//shape_0[2] ,shape_0[2])
            
                self.i_list[0].reshape(new_shape_0)
                self.o_list[0].reshape(new_shape_0)
                shape_1 = self.i_list[1].shape
                new_shape_1 = (shape_1[0],1,1,shape_1[2])
                self.i_list[1].reshape(new_shape_1)

        else:
            l_s, r_s, o_s = (self.i_list[0].shape[1:], self.i_list[1].shape[1:], self.o_list[0].shape[1:])
            #shape = []
            var_list = []
            lenth = 1
            for s in l_s:
                # if s.__class__.__name__ == "Var":
                #     var_list.append(s)
                # else:
                lenth *= s

            # lenth = lenth//16
            # var_list.append(16)

            # while lenth > 4196:
            #     lenth = lenth//16
            #     var_list.append(16)

            # shape_m = 1
            # for x in var_list:
            #     shape_m *= x
            # shape_k = lenth

            shape = tuple([lenth])

            # l_len = [1*s for s in l_s]
            # r_len = [1*s for s in r_s]
            # o_len = [1*s for s in o_s]
            # l_s_prod = (16, l_len[0]//16)
            # r_s_prod = (16, r_len[0]//16)
            # o_s_prod = (16, o_len[0]//16)

            # l_s_prod = (l_s[0]*l_s[1], int(np.prod(l_s[2:])))
            # r_s_prod = (r_s[0]*r_s[1], int(np.prod(r_s[2:])))
            # o_s = self.o_list[0].shape[1:]
            # o_s_prod = (o_s[0]*o_s[1], int(np.prod(o_s[2:])))
            io_shape = self.i_shape[0]
            head, *rest = io_shape
            len_rest = 1
            for x in rest:
                len_rest *= x
            io_shape = (head, len_rest // lenth, lenth)

            self.i_shape[0] = shape
            self.i_shape[1] = shape
            self.o_shape[0] = shape

            self.i_list[0].reshape(shape)
            self.i_list[1].reshape(shape)
            self.o_list[0].reshape(shape)
            self.attrs['nobroad'] = 1

    def configure_memory_access_pattern(self):
        layout_in0 = self.op_info.layout_in0
        layout_in1 = self.op_info.layout_in1
        if len(self.i_list[0].shape)==2: 
            # Use post-preprocess shapes to keep TensorInfo aligned with broadcast canonicalization.
            cur_i0_shape = self.i_list[0].shape
            cur_i1_shape = self.i_list[1].shape
            cur_o_shape = self.o_list[0].shape
            self.tensor_infos[0] = TensorInfo(DataOperation.LOAD, layout_in0, layout_in0, self.i_list[0].addr, self.i_list[0].ele_bytes, cur_i0_shape)
            self.tensor_infos[0].tiling_axis = -1 if layout_in0 in [LayoutKind.ELEMENT_WISE] else -2
            self.tensor_infos[1] = TensorInfo(DataOperation.LOAD, layout_in1, layout_in1, self.i_list[1].addr, self.i_list[1].ele_bytes, cur_i1_shape)
            self.tensor_infos[1].tiling_axis = -1 if layout_in1 in [LayoutKind.ELEMENT_WISE, LayoutKind.M] else -2
            self.tensor_infos[2] = TensorInfo(DataOperation.STROE, layout_in0, layout_in0, self.o_list[0].addr, self.o_list[0].ele_bytes, cur_o_shape)
            self.tensor_infos[2].tiling_axis = -1 if layout_in0 in [LayoutKind.ELEMENT_WISE] else -2
        else:
            self.tensor_infos[0] = TensorInfo(DataOperation.LOAD, layout_in0, layout_in0, self.i_list[0].addr, self.i_list[0].ele_bytes, self.i_list[0].shape)
            self.tensor_infos[0].tiling_axis = -3 if layout_in0 in ['KMM16K16'] else -1
            # if layout_in0 in ['KMM16K16']:
            #     self.tensor_infos[0].batch = self.tensor_infos[0].shape[0]
            self.tensor_infos[1] = TensorInfo(DataOperation.LOAD, layout_in1, layout_in1, self.i_list[1].addr, self.i_list[1].ele_bytes, self.i_list[1].shape)
            self.tensor_infos[1].tiling_axis = 0 if layout_in0 in ['KMM16K16'] else -1
            self.tensor_infos[2] = TensorInfo(DataOperation.STROE, layout_in0, layout_in0, self.o_list[0].addr, self.o_list[0].ele_bytes, self.o_list[0].shape)
            self.tensor_infos[2].tiling_axis = -3 if layout_in0 in ['KMM16K16'] else -1


class VSVAnalyzer(BaseAnalyzer):

    def __init__(self, i_list, o_list, attrs) -> None:
        super().__init__(i_list, o_list, attrs)
        self.tensor_infos = [0] * (len(i_list) + 1)

    def generate_operation_metadata(self):
        self.op_info = OpInfo(self.attrs['vsv_op'], self.i_list, self.o_list)
        self.op_info.add_attribute('scalar', self.attrs['scalar'])

    def preprocess_metadata(self):
        self.tile_split()
        shape = self.i_list[0].shape
        norm_shape = prod(shape)
        self.i_list[0].reshape((norm_shape,))
        self.o_list[0].reshape((norm_shape,))

    def configure_memory_access_pattern(self):
        self.tensor_infos[0] = TensorInfo(DataOperation.LOAD, LayoutKind.ELEMENT_WISE, LayoutKind.ELEMENT_WISE, self.i_list[0].addr, self.i_list[0].ele_bytes,
                                          self.i_shape[0])
        self.tensor_infos[0].tiling_axis = -1
        self.tensor_infos[1] = TensorInfo(DataOperation.STROE, LayoutKind.ELEMENT_WISE, LayoutKind.ELEMENT_WISE, self.o_list[0].addr, self.o_list[0].ele_bytes,
                                          self.o_shape[0])
        self.tensor_infos[1].tiling_axis = -1
