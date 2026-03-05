import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tensorflow as tf
import threading
import random
import timeit,time, datetime,os,sys
import yaml,json
import redis
import common.comm_util as comm_util
import common.statistic_util as statistic_util
import inputs
import nt3_model
import viper
import functools
import nvtx

g_model_ver = 0
g_load_model, g_tmp_model, g_infer_model = None, None, None
g_lock = threading.Lock()
g_x_test, g_y_test = None, None
g_start_inference = False
g_logger = None
g_location = "PFS"

def notify_start_infer():
    global g_start_inference
    g_start_inference = True
    g_logger.log("[Load Thread] - Start timer inference...")

def update_model_wts(ver, model_path):
    global g_lock, g_load_model, g_tmp_model, g_model_ver, g_logger, g_location, vol
    # print(f"[Load Thread] - Update model weights func, model_ver: {ver}, model_path: {model_path}, thread_id: {threading.get_ident()}" )
    if g_location == "Raw_PFS" or g_location == "Lowfive_MEM":
        # load model weights from PFS
        start = timeit.default_timer()
        g_load_model.load_weights(model_path)
        end = timeit.default_timer()
    elif g_location == "PFS":
        # load model weights from PFS
        start = timeit.default_timer()
        wts_names = [layer_wt.name for layer_wt in g_load_model.weights]
        wts_lst = [layer_wt.read_value_no_copy() for layer_wt in g_load_model.weights]
        viper.read_wts_file(model_path, wts_names, wts_lst)
        end = timeit.default_timer() 
    elif g_location == "P2P_MEM_CPU" or g_location == "P2P_MEM_GPU":
        # get current model weights lists (tensorflow tensors)
        wts_lst = [layer_wt.read_value_no_copy() for layer_wt in g_load_model.weights]
        # print("Before changing weights device: ", g_load_model.weights[0].device)
        start = timeit.default_timer()
        # update model weights
        if g_location == "P2P_MEM_CPU":
            viper.recv_wts(0, wts_lst) # receive from rank 0 when using memory
        if g_location == "P2P_MEM_GPU":
            viper.recv_wts_gpu(0, wts_lst) # receive from rank 0 when using memory
        end = timeit.default_timer()
    sw_start = timeit.default_timer()
    g_lock.acquire()
    # g_tmp_model, g_load_model = g_load_model, g_tmp_model
    # g_model_ver += 1 # the model version should be passed from the input parameter
    g_model_ver = ver
    g_lock.release()
    # print("After changing weights device: ", g_load_model.weights[0].device) 
    g_logger.log("[Load Thread] - Update model weights to %d ...recv weights from %s cost %.3f thread_id: %d" % (g_model_ver, g_location, end - start, threading.get_native_id()), sw_start)


def inference_thread(cmd_args, infer_statis):
    global g_lock, g_tmp_model, g_load_model, g_infer_model, g_model_ver, g_start_inference, g_logger
    redis_ = redis.Redis(host=cmd_args.redis_ip, port=6379, decode_responses=True)
    testdata_nums = len(g_x_test)
    indices = np.random.randint(0, testdata_nums, cmd_args.infer_reqs) 
    model_ver = 0
    t_infer_reqs = 0
    infer_reqs = 0
    tmp_start_t = 0
    start_infer_t = 0
    is_warmpup = False
    total_infer_loss = 0.0
    
    while True:
        if is_warmpup == False:
            y_pred = g_infer_model(g_x_test[0:1], training=False)
            infer_loss = tf.keras.losses.CategoricalCrossentropy()(g_y_test[0:1], y_pred).numpy()
            y_pred_1 = g_load_model(g_x_test[0:1], training=False)
            infer_loss_1 = tf.keras.losses.CategoricalCrossentropy()(g_y_test[0:1], y_pred_1).numpy()
            is_warmpup = True

        if g_start_inference == False:
            time.sleep(0.001)
            continue
 
        # check if there is model update
        if model_ver != g_model_ver:
            # record the infer count of the previous model
            # infer_count_stat.append({'ver': model_ver, "infers": infer_reqs, "dur": (timeit.default_timer() - tmp_start_t)})
            infer_statis.add_stats([model_ver, infer_reqs, (timeit.default_timer() - tmp_start_t)])
            infer_reqs = 0
            total_infer_loss = 0.0
            # swap models to get the latest version model
            with nvtx.annotate(message="swap_model", color="purple"): 
                start = timeit.default_timer()
                g_lock.acquire()
                model_ver = g_model_ver
                # g_infer_model, g_tmp_model = g_tmp_model, g_infer_model
                g_infer_model, g_load_model = g_load_model, g_infer_model
                g_lock.release()
            g_logger.log("[Inference Thread] - Start serving with new model version %d " % model_ver, start)
            if model_ver == 1:
                first_model_avail_t = timeit.default_timer()

        # perform inference query from the initial model (model version 0)
        if t_infer_reqs == 0:
            g_logger.log("[Inference Thread] - Start timer inference... thread_id: %d" % threading.get_native_id()) 
            start_infer_t = timeit.default_timer()
        if infer_reqs == 0:
            tmp_start_t = timeit.default_timer()
        # select a random test image and perform inference
        # idx = int((testdata_nums - 1) * random.random())
        idx = indices[t_infer_reqs]
        infer_t1, inter_s_timestamp = timeit.default_timer(), datetime.datetime.now()
        #y_pred,y_real = g_infer_model.predict(g_x_test[idx:idx+1], batch_size=1, verbose=0), g_y_test[idx]
        # with nvtx.annotate(message="infer", color="black"): 
        y_pred,y_real = g_infer_model(g_x_test[idx:idx+1], training=False).numpy(), g_y_test[idx:idx+1]
        infer_t2 = timeit.default_timer()
        infer_loss=tf.keras.losses.CategoricalCrossentropy()(y_real, y_pred).numpy()
        infer_t3 = timeit.default_timer()
        # update infer count and add the inference statistics
        infer_reqs += 1
        t_infer_reqs += 1
        total_infer_loss += infer_loss
        # infer_statis.append({"timestamp": inter_s_timestamp, "infer_no": t_infer_reqs, "ver": model_ver, "dur": infer_t2-infer_t1, "input_id": idx, "pred_res": y_pred[0], "real_res": y_real[0]})
        infer_statis.add_infer_req([inter_s_timestamp, t_infer_reqs, model_ver, infer_t2-infer_t1, infer_t3-infer_t1, idx, infer_loss])

        if infer_reqs % 10 == 0:
            # update the inference loss
            cur_avg_los = total_infer_loss / infer_reqs
            redis_.set("nt3_cur_infer_loss", cur_avg_los)

        # check if the inference thread should be stopped
        if cmd_args.infer_methods == 0:
            # fixed duration method
            current_t = timeit.default_timer()
            if current_t - start_infer_t >= cmd_args.infer_dur: 
                infer_statis.add_stats([model_ver, infer_reqs, (current_t - tmp_start_t)])
                g_logger.log("[Inference Thread] - Stop inference query.....")
                if model_ver == 0:
                    first_model_avail_t = current_t
                g_logger.log("[Inference Thread] - [fixed duration]Total inference requests are %d, dur: %.3f, first_avil_model_dur: %.3f" % (t_infer_reqs, current_t - start_infer_t, first_model_avail_t - start_infer_t))
                break
        else:
            # fixed number of inference requests method
            if t_infer_reqs >= cmd_args.infer_reqs:
                current_t = timeit.default_timer() 
                infer_statis.add_stats([model_ver, infer_reqs, (current_t - tmp_start_t)])
                g_logger.log("[Inference Thread] - Stop inference query.....")
                if model_ver == 0:
                    first_model_avail_t = current_t
                g_logger.log("[Inference Thread] - [fixed reqs]Total inference requests are %d, dur: %.3f, first_avil_model_dur: %.3f" % (t_infer_reqs, current_t - start_infer_t, first_model_avail_t - start_infer_t))
                break

if __name__ == "__main__":
    from mpi4py import MPI
    import lowfive
    # Parse commandline parameters
    cmd_args = comm_util.cmd_args_parser()
    if cmd_args.transfer_mode != "pfs" and cmd_args.transfer_mode != "p2p-mem-cpu" and cmd_args.transfer_mode != "p2p-mem-gpu" and cmd_args.transfer_mode != "raw-pfs" and cmd_args.transfer_mode != "lowfive-mem":
        print(f"Invalid transfer mode: {cmd_args.transfer_mode}. Force using pfs.")
        cmd_args.transfer_mode = "pfs"

    print("Number of CPUs in consumer node:", os.cpu_count())

    # parse yaml file to get producer/consumer ranks information
    with open(cmd_args.conf_file) as yaml_f:
        data = yaml.load(yaml_f, Loader=yaml.loader.SafeLoader)
    prod_ranks = data['producer']['start_proc'] + data['producer']['nprocs']
    prod_start_rank = data['producer']['start_proc']

    # Get MPI information
    g_rank = MPI.COMM_WORLD.Get_rank()
    g_size = MPI.COMM_WORLD.Get_size()

    # rank = MPI.COMM_WORLD.Get_rank()
    is_producer = g_rank < prod_ranks
    # Get local communicator of the consumer
    cons_local_comm = MPI.COMM_WORLD.Split(is_producer)
    # Get intercomms of tasks
    cons_inter_comm = cons_local_comm.Create_intercomm(0, MPI.COMM_WORLD, prod_start_rank, 0)
    # Get producer local rank and size
    cons_rank = cons_local_comm.Get_rank()
    cons_size = cons_local_comm.Get_size()
    print("Consumer's local rank ", str(cons_rank), " within size of ", str(cons_size))

    # set the random seed to make it reproducible
    seed = 7102 + cons_rank
    print(f"cons seed is {seed}, transfer_mode={cmd_args.transfer_mode}")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.set_visible_devices(gpus, 'GPU')
     
    # set location
    if cmd_args.transfer_mode == "raw-pfs":
        g_location = "Raw_PFS"
    elif cmd_args.transfer_mode == "lowfive-mem":
        g_location = "Lowfive_MEM"
    elif cmd_args.transfer_mode == "pfs":
        g_location = "PFS"
    elif cmd_args.transfer_mode == "p2p-mem-cpu":
        g_location = "P2P_MEM_CPU"
    elif cmd_args.transfer_mode == "p2p-mem-gpu":
        g_location = "P2P_MEM_GPU"
    

    # build the model 
    g_logger = comm_util.Logger("con-loadmodel", cmd_args.log_path)
    # load input data
    test_file = cmd_args.data_path + "/nt3/nt_test2.csv"
    g_x_test, g_y_test = inputs.load_nt3_test_data(test_file, g_logger)
    # g_x_test, g_y_test = inputs.load_nt3_train_data(test_file, g_logger)
    g_logger.log("Total elements in x_test and y_test are %d, %d" % (len(g_x_test), len(g_y_test)))
    # build the initial model and warm up each model
    # with tf.device("/job:localhost/replica:0/task:0/device:GPU:0"):
    g_infer_model = nt3_model.build_model(g_x_test.shape[1], cmd_args.dense, 2, g_logger)
    if cmd_args.warmup_eps == 1:
        base_model_file = "/lus/grand/projects/VeloC/jye/triple_r/base_model/base_nt3_1700.h5"
        # base_model_file = "/lus/grand/projects/VeloC/jye/triple_r/base_model/base_nt3_2g_1eps.h5"
    else:
        base_model_file = "/lus/grand/projects/VeloC/jye/triple_r/base_model/base_nt3_1700_2eps.h5"

    g_infer_model.load_weights(base_model_file)
    # wts_names = [layer_wt.name for layer_wt in g_infer_model.weights]
    # wts_lst = [layer_wt.read_value_no_copy() for layer_wt in g_infer_model.weights]
    # viper.read_wts_file("/lus/grand/projects/VeloC/jye/triple_r/base_model/simple_model_0_9.h5", wts_names, wts_lst) 
    
    init_model_wts = g_infer_model.get_weights()
    print("g_infer_model weights device: ", g_infer_model.weights[0].device)
    # with tf.device("/job:localhost/replica:0/task:0/device:GPU:2"):
    # g_tmp_model = tf.keras.models.clone_model(g_infer_model) 
    # g_tmp_model.set_weights(init_model_wts)
    # with tf.device("/job:localhost/replica:0/task:0/device:GPU:1"):
    g_load_model = tf.keras.models.clone_model(g_infer_model)
    g_load_model.set_weights(init_model_wts)
    print("g_load_model weights device: ", g_load_model.weights[0].device)
    
    # set low-five 
    vol = lowfive.create_DistMetadataVOL(cons_local_comm, cons_inter_comm)
    # if cmd_args.transfer_mode == "lowfive-pfs":
    #     vol.set_passthru("*", "*")
    if cmd_args.transfer_mode == "lowfive-mem":
        vol.set_memory("*", "*")
        vol.set_intercomm("*", "*", 0)

    # create model load thread and register the callback functions 
    if cmd_args.transfer_mode == "p2p-mem-gpu" :
        model_load_thread = viper.CLoadModelThread(cmd_args.redis_ip, 6379, 0)
    else:
        # get the max elements in weights
        elements = comm_util.max_ndarray_size(init_model_wts)
        model_load_thread = viper.CLoadModelThread(cmd_args.redis_ip, 6379, elements) 
    
    model_load_thread.reg_start_callback(notify_start_infer)
    model_load_thread.reg_update_callback(update_model_wts)
    
    # Create inference thread
    infer_statis = statistic_util.InferenceStatistics()
    infer_thread = threading.Thread(target = inference_thread, args=(cmd_args, infer_statis))

    # start threads
    infer_thread.start()
    model_load_thread.start_thread()

    # wait the threads to finish
    infer_thread.join()
    model_load_thread.join_thread()
    del model_load_thread

    # write the inference statistics to a csv file
    infer_statis.save_statistics(cmd_args.log_path, g_logger)
    g_logger.log("**********Consumer is terminated************")
