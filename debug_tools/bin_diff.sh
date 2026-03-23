#!/bin/bash

if [[ $# -ne 2 ]]; then
    echo "usage: bash bin_diff.sh file.bin file2.bin"
    exit 0
fi

xxd $1 > diff_t1.txt
xxd $2 > diff_t2.txt

vimdiff diff_t1.txt diff_t2.txt
