"""AGOPS Global Configuration.

Environment Variables:
    AGOPS_DEBUG_MODE: Set to '1' to enable debug mode, skip SO library dependencies
    USE_NNRTL: Set to '1' to use nnrt-l version of vector operators

Usage:
    export AGOPS_DEBUG_MODE=1
    export USE_NNRTL=1
    python your_script.py
"""
import os

DEBUG_MODE = os.environ.get('AGOPS_DEBUG_MODE', '').lower() in ('1', 'true', 'yes')

# Use nnrt-l version of vector operators
USE_NNRTL = os.environ.get('USE_NNRTL', '').lower() in ('1', 'true', 'yes')

# Individual SO library control (for finer-grained control if needed)
ENABLE_AGCONFIG = not DEBUG_MODE
ENABLE_BF16SKL = not DEBUG_MODE
ENABLE_LIBFP32 = not DEBUG_MODE
