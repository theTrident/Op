from AGOPS.utility import SHType


class BaseVars:
    Var_Dtype = SHType.uint32
    Var_Bytes = 4
    Max_Mem_Plan_Size = 0x10000

    class GlobalBaseVar:
        name = "global_base_addr"
        addr = 0
        value = 0x400


class LLamaVars(BaseVars):

    class LoopVar:
        block_id = "block_id"
        batch_id = "batch_id"

    LoopVar_List = [LoopVar.block_id, LoopVar.batch_id]

    class NormVar:
        batch_size = "batch_size"
        token_len = "token_len"
        kvcache_nums = "kvcache_nums"
        kvcache_size = "kvcache_size"
        attention_stage_id = "attention_stage_id"

    NormVar_List = [NormVar.batch_size, NormVar.token_len, NormVar.kvcache_nums, NormVar.kvcache_size, NormVar.attention_stage_id]

    class ListVar:
        valid_len = "valid_len"
        q_valid_len = "q_valid_len"
        kv_valid_len = "kv_valid_len"
        past_valid_len = "past_valid_len"
        k_past_valid_ids = "k_past_valid_ids"
        k_past_addr_ids = "k_past_addr_ids"
        v_past_valid_ids = "v_past_valid_ids"
        v_past_addr_ids = "v_past_addr_ids"

    ListVar_List = [
        ListVar.valid_len,
        ListVar.q_valid_len,
        ListVar.kv_valid_len,
        ListVar.past_valid_len,
        ListVar.k_past_valid_ids,
        ListVar.k_past_addr_ids,
        ListVar.v_past_valid_ids,
        ListVar.v_past_addr_ids,
    ]

    class SpeListVar:
        k_past_valid_ids = "k_past_valid_ids"
        v_past_valid_ids = "v_past_valid_ids"

    SpeListVar_List = [
        ListVar.k_past_valid_ids,
        ListVar.v_past_valid_ids,
    ]

    class LListVar:
        kcache_index = "kcache_index"
        vcache_index = "vcache_index"

    LListVar_List = [
        LListVar.kcache_index,
        LListVar.vcache_index,
    ]

    Var_List = NormVar_List + ListVar_List + SpeListVar_List + LListVar_List
    Var_Nums = len(Var_List)


class MllamaVisionVars(BaseVars):

    class NormVar:
        attention_stage_id = "attention_stage_id"
        valid_len = "valid_len"

    NormVar_List = [NormVar.attention_stage_id, NormVar.valid_len]

    Var_List = NormVar_List
    Var_Nums = len(Var_List)


class MllamaLanguageVars(BaseVars):

    class LoopVar:
        block_id = "block_id"
        batch_id = "batch_id"

    LoopVar_List = [LoopVar.block_id, LoopVar.batch_id]

    class NormVar:
        batch_size = "batch_size"
        token_len = "token_len"
        kvcache_nums = "kvcache_nums"
        kvcache_size = "kvcache_size"
        attention_stage_id = "stage_id"

    NormVar_List = [NormVar.batch_size, NormVar.token_len, NormVar.kvcache_nums, NormVar.kvcache_size, NormVar.attention_stage_id]

    class ListVar:
        valid_len = "valid_len"
        q_valid_len = "q_valid_len"
        kv_valid_len = "kv_valid_len"
        past_valid_len = "past_valid_len"
        k_past_valid_ids = "k_past_valid_ids"
        k_past_addr_ids = "k_past_addr_ids"
        v_past_valid_ids = "v_past_valid_ids"
        v_past_addr_ids = "v_past_addr_ids"

    ListVar_List = [
        ListVar.valid_len,
        ListVar.q_valid_len,
        ListVar.kv_valid_len,
        ListVar.past_valid_len,
        ListVar.k_past_valid_ids,
        ListVar.k_past_addr_ids,
        ListVar.v_past_valid_ids,
        ListVar.v_past_addr_ids,
    ]

    class SpeListVar:
        k_past_valid_ids = "k_past_valid_ids"
        v_past_valid_ids = "v_past_valid_ids"

    SpeListVar_List = [
        ListVar.k_past_valid_ids,
        ListVar.v_past_valid_ids,
    ]

    class LListVar:
        kcache_index = "kcache_index"
        vcache_index = "vcache_index"

    LListVar_List = [
        LListVar.kcache_index,
        LListVar.vcache_index,
    ]

    Var_List = NormVar_List + ListVar_List + SpeListVar_List + LListVar_List
    Var_Nums = len(Var_List)
