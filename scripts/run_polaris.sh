#!/bin/sh
#PBS -l select=2:system=polaris
#PBS -l place=scatter
#PBS -l walltime=0:05:00
#PBS -l filesystems=home:grand
#PBS -A VeloC

#load required modules
module swap PrgEnv-nvhpc PrgEnv-gnu
# module load libfabric/1.15.2.0
module load conda/2022-09-08
# activate the python environment
conda activate ${HOME}/.local/my_cenv

app=${app:-"nt3"}

run_single_app() {
    local a=$1
    local ckpt_intervals_lst
    local max_bts
    if [ ${a} == "nt3" ]; then
        #ckpt_intervals_lst=(448 224 112 56 28 14 7 4)
        ckpt_intervals_lst=(56)
        max_bts=448
    elif [ ${a} == "tc1" ]; then
        # ckpt_intervals_lst=(9 18 54 108 216 864 3456)
        ckpt_intervals_lst=(216)
        max_bts=1728
    elif [ ${a} == "ptychonn" ]; then
        # iters per epoch = 805
        ckpt_intervals_lst=(644)
        max_bts=9660
    else
        echo "Invalid app name: ${a}"
        return 1
    fi

    for interval in "${ckpt_intervals_lst[@]}"
    do
        echo "App ${a}, Current checkpoint interval: $interval"
        ./run_app.sh $a $interval $max_bts
        sleep 60
    done
}

if [ ${app} == "all" ]; then
    for a in nt3 tc1 ptychonn; do
        run_single_app $a
    done
else
    run_single_app $app
fi

