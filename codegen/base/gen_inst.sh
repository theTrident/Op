#!/bin/bash

# AGIC_HOME不存在
if test -z "${AGIC_HOME}";then
    echo "not found ENV: AGIC_HOME"
    exit -1
else
    unset RISC32_GCC_HOME
    unset DB500_SIMULATOR_HOME
    export RISC32_GCC_HOME=${AGIC_HOME}/opt/gcc-riscv32-corev-elf
    export DB500_SIMULATOR_HOME=${AGIC_HOME}
fi

if [ $# -eq 0 ]; then
    $RISC32_GCC_HOME/bin/riscv32-corev-elf-gcc -O1 -march=rv32imfc -mabi=ilp32f -o test -g \
        -I $DB500_SIMULATOR_HOME/include/ test.c
    $RISC32_GCC_HOME/bin/riscv32-corev-elf-objcopy -O binary test test.bin
else
        param=$1
        if [ $param == "pre" ];then
                $RISC32_GCC_HOME/bin/riscv32-corev-elf-gcc -I $DB500_SIMULATOR_HOME/include/ -E test.c -o test.i
        elif [ $param == "de" ];then
                $RISC32_GCC_HOME/bin/riscv32-corev-elf-objdump -fahdlS test > test.D
        elif [ $param == "norm" ];then
                $RISC32_GCC_HOME/bin/riscv32-corev-elf-gcc -O1 -march=rv32imfc -mabi=ilp32f -o test -g \
                        -I $DB500_SIMULATOR_HOME/include \
                        -T $DB500_SIMULATOR_HOME/share/db500-simulator/cv32e40p/cv32e40p.ld  test.c  \
                        $DB500_SIMULATOR_HOME/share/db500-simulator/cv32e40p/vectors.S  \
                        $DB500_SIMULATOR_HOME/share/db500-simulator/cv32e40p/handlers.S  \
                        $DB500_SIMULATOR_HOME/share/db500-simulator/cv32e40p/crt0.S \
                        -Wall -ffunction-sections -fdata-sections \
                        -static -nostartfiles -Wl,--fatal-warning \
                        --specs=nosys.specs -Wl,--gc-sections \
                        -Wl,--start-group -Wl,--end-group
                $RISC32_GCC_HOME/bin/riscv32-corev-elf-objcopy -O binary test test.bin 
        elif [ $param == "bin" ];then
                $RISC32_GCC_HOME/bin/riscv32-corev-elf-objcopy -O binary test test.bin 
        fi
fi
