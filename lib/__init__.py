from AGOPS.config import ENABLE_BF16SKL

if ENABLE_BF16SKL:
    from AGOPS.lib import bf16skl
else:
    # 调试模式下使用 stub
    from AGOPS.utility._stubs import bf16skl
