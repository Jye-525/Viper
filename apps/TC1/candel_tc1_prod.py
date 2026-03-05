import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorflow as tf
import horovod.tensorflow.keras as hvd
import yaml
import common.comm_util as comm_util
import lowfive
import trainthread

if __name__ == "__main__":
    from mpi4py import MPI
    # Parse commandline parameters
    args = comm_util.cmd_args_parser()
    if args.transfer_mode != "pfs" and args.transfer_mode != "p2p-mem-cpu" and args.transfer_mode != "p2p-mem-gpu" and args.transfer_mode != "raw-pfs" and args.transfer_mode != "lowfive-mem":
        print(f"Invalid transfer mode: {args.transfer_mode}. Force using pfs.")
        args.transfer_mode = "pfs"
    # modify model path
    print("TC1 Producer Started....")
    print("The transfer mode is ", args.transfer_mode)
    args.model_path = os.path.join(args.model_path, args.model_name)
    os.makedirs(args.model_path, exist_ok=True)

    # Get MPI information
    g_rank = MPI.COMM_WORLD.Get_rank()
    g_size = MPI.COMM_WORLD.Get_size()

    # parse yaml file to get producer/consumer ranks information
    with open(args.conf_file) as yaml_f:
        data = yaml.load(yaml_f, Loader=yaml.loader.SafeLoader)
    # producer's local communicator
    producer_ranks = data['producer']['start_proc'] + data['producer']['nprocs']
    cons_start_rank = data['consumer']['start_proc']
    is_producer = g_rank < producer_ranks
    # Get local communicator of the producer
    prod_local_comm = MPI.COMM_WORLD.Split(is_producer)
    # Get intercomms of tasks
    prod_inter_comm = prod_local_comm.Create_intercomm(0, MPI.COMM_WORLD, cons_start_rank, 0)
    # Get producer local rank and size
    prod_rank = prod_local_comm.Get_rank()
    prod_size = prod_local_comm.Get_size()
    print("Producer's local rank ", str(prod_rank), " within size of ", str(prod_size))

    # change a different seed to see if data shuffle correct
    seed = 1337 + prod_rank
    print(f"prod seed is {seed}, transfer_mode={args.transfer_mode}")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    # Horovod: init, only the subranks in producer side assigned to horovod
    hvd.init(prod_local_comm) if args.wt_hvd else hvd.init([prod_rank])
    # Horovod: pin GPU to be used to process local rank (one GPU per process)
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.set_visible_devices(gpus, 'GPU')
 
    # Create Logger
    logger = comm_util.Logger("prod", args.log_path, prod_rank)
    #lowfive.create_logger("debug")
    vol = lowfive.create_DistMetadataVOL(prod_local_comm, prod_inter_comm)
    # if args.transfer_mode == "lowfive-pfs":
    #     vol.set_passthru("*","*")
    if args.transfer_mode == "lowfive-mem":
        vol.set_memory("*","*")

    # create and start threads
    trainThread = trainthread.TrainingThread(args, logger, prod_rank, MPI.COMM_WORLD, "tc1")
    trainThread.start()
    trainThread.join()
    
    print("**********TC1 Producer is terminated************")
