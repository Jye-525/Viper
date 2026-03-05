#!/bin/bash

if [ $# -lt 3 ]; then
    echo "Usage: $0 <app> <ckpt_intervals> <max_bts>"
    exit 1
fi
cur_hostname=$(hostname)

echo "run_app.sh running on ${cur_hostname}"
app=$1
ckpt_intervals=$2
# nt3: 8 epochs, tc1: 10 epochs, ptychonn: 15 epochs
MAX_BTS=$3

# Change to working directory
cd ${PBS_O_WORKDIR}
VIPER_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# set variables
NNODES=`wc -l < $PBS_NODEFILE`
NRANKS_PER_NODE=1
PROD_RANKS=1
CONS_RANKS=1

REDIS_IP=`cat $PBS_NODEFILE|head -1|awk -F"." '{print $1}'`
STORAGE_PATH=${HOME}/viper_storage
WORK_DIR=${VIPER_DIR}
MODEL_PATH=${STORAGE_PATH}/models
UP_FREQ=${ckpt_intervals} # 56 batches/epoch & #UP_FREQ iterations/checkpoint
INFER_MODE=1 # 0 refers to fixed time, 1 refers to fixed reqs (25000)
TRANSFER_MODE="p2p-mem-cpu" # choices: pfs, p2p-mem-cpu, p2p-mem-gpu, raw-pfs, lowfive-mem
ALG="fixed" # choices: fixed, greedy, DP
TS_TYPE="r" # choices: r -- real, p -- pd
ASYNC_MODE=0 # 0 refers to sync, 1 refers to async
LOG_NAME="log"
RF_LOG=${WORK_DIR}/${LOG_NAME}/${app}_${ALG}/raw5_pfs_fixReqs/${TS_TYPE}_ckpt_${UP_FREQ}
LF_LOG=${WORK_DIR}/${LOG_NAME}/${app}_${ALG}/h5py_pfs_fixReqs/${TS_TYPE}_ckpt_${UP_FREQ}
LM_LOG=${WORK_DIR}/${LOG_NAME}/${app}_${ALG}/low5_mem_fixReqs/${TS_TYPE}_ckpt_${UP_FREQ}
DM_LOG=${WORK_DIR}/${LOG_NAME}/${app}_${ALG}/cpu_mem_fixReqs/${TS_TYPE}_ckpt_${UP_FREQ}
GM_LOG=${WORK_DIR}/${LOG_NAME}/${app}_${ALG}/gpu_mem_fixReqs/${TS_TYPE}_ckpt_${UP_FREQ}
# TYPE=2 # 0 refers to file while 1 refers to mem, 2 refers both file and mem 3, other test (low5 perf)
REPEATS=1
cpu_cores=4

# start redis-server
rm -f ${HOME}/redis/dump.rdb
killall redis-server
sleep 5
$HOME/redis/redis-server $HOME/redis/redis.conf
pgrep -x "redis-server"
sleep 5

# run the script
echo "NUM_OF_NODES=${NNODES} RANKS_PER_NODE=${NRANKS_PER_NODE}"
cat $PBS_NODEFILE
if [ ${app} == "ptychonn" ]; then
    cd ${VIPER_DIR}/apps/ptyNN
elif [ ${app} == "nt3" ]; then
    cd ${VIPER_DIR}/apps/NT3
elif [ ${app} == "tc1" ]; then
    cd ${VIPER_DIR}/apps/TC1
fi

rm -rf ${MODEL_PATH}/*
if [ $TRANSFER_MODE == "pfs" ]
then
    # PFS (using viper)
    for ((i = 1; i <= ${REPEATS}; i++)); do
        #rm -rf ${MODEL_PATH}/*
        sleep 20 # avoid filesystem noise casued by remove files
        F_LOG=${RF_LOG}"_"${i}
        if [ ${app} == "nt3" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE}
        elif [ ${app} == "tc1" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE}
        elif [ ${app} == "ptychonn" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE} 
        fi
      sleep 1
    done
elif [ $TRANSFER_MODE == "p2p-mem-cpu" ]
then 
    for ((i = 1; i <= ${REPEATS}; i++)); do
        if [ $ASYNC_MODE == 0 ]
        then
            #sync 
            M_LOG=${DM_LOG}"_Sync_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi 
        else
            #async
            M_LOG=${DM_LOG}"_Async_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi  
        fi
        sleep 1
    done
elif [ $TRANSFER_MODE == "p2p-mem-gpu" ]
then
    for ((i = 1; i <= ${REPEATS}; i++)); do
        if [ $ASYNC_MODE == 0 ]
        then
            #sync 
            M_LOG=${GM_LOG}"_Sync_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi 
        else
            #async
            M_LOG=${GM_LOG}"_Async_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi 
        fi
        sleep 1
    done
elif [ $TRANSFER_MODE == "lowfive-mem" ]
then
    source ${VIPER_DIR}/scripts/lowfive-vol-plugin.sh
    for ((i = 1; i <= ${REPEATS}; i++)); do
        if [ $ASYNC_MODE == 0 ]
        then
            #sync 
            M_LOG=${LM_LOG}"_Sync_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi 
        else
            #async
            M_LOG=${LM_LOG}"_Async_"${i}
            if [ ${app} == "nt3" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "tc1" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE}
            elif [ ${app} == "ptychonn" ]; then
                mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} --async-mode --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${M_LOG} --transfer-mode=${TRANSFER_MODE} 
            fi 
        fi
        sleep 1
    done
elif [ $TRANSFER_MODE == "raw-pfs" ]
then
    # PFS (using h5py)
    for ((i = 1; i <= ${REPEATS}; i++)); do
        sleep 20 # avoid filesystem noise casued by remove files
        F_LOG=${LF_LOG}"_"${i}
        if [ ${app} == "nt3" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_nt3_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE}
        elif [ ${app} == "tc1" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python candel_tc1_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE}
        elif [ ${app} == "ptychonn" ]; then
            mpiexec --hostfile $PBS_NODEFILE -np ${PROD_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_prod.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --update-freq=${UP_FREQ} --max-bts=${MAX_BTS} : -np ${CONS_RANKS} --ppn ${NRANKS_PER_NODE} --depth ${cpu_cores} --cpu-bind depth python ptyNN_cons.py --model-path=${MODEL_PATH} --redis-ip=${REDIS_IP} --log-path=${F_LOG} --transfer-mode=${TRANSFER_MODE} --infer-methods=${INFER_MODE} 
        fi
      sleep 1
    done
fi
cd -
