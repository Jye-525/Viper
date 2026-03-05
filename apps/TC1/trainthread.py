import timeit, threading, time
import redis
import numpy as np
import tensorflow as tf
import horovod.tensorflow.keras as hvd
from tensorflow.keras.callbacks import ReduceLROnPlateau
import inputs
import nt3_model, tc1_model
import ckpt_cbk
import viper

class TrainingThread(threading.Thread):
    def __init__(self, args, logger, rank, _comm, model_type):
        super().__init__()
        self.args = args
        self.logger = logger
        self.rank = rank
        self.redis = redis.Redis(host=self.args.redis_ip, port=6379, decode_responses=True)
        self.pubsub_chnl = 'p' + str(self.rank) + '_models'
        self.comm = _comm
        self.asyncSaveModel = None
        if self.args.async_mode and (self.args.transfer_mode == "p2p-mem-cpu" or self.args.transfer_mode == "p2p-mem-gpu"):
            is_gpu_transfer = False
            if self.args.transfer_mode == 'p2p-mem-gpu':
                is_gpu_transfer = True
            self.asyncSaveModel = viper.CAsyncSaveModel(self.args.redis_ip, 6379, self.args.log_path, 1, is_gpu_transfer)
        self.model_type = model_type # "nt3" or "tc1"

    def run(self):
        if self.model_type == "nt3": 
            train_file = self.args.data_path + "/nt3/nt_train2.csv"
            classes = 2
            # load input data
            x_train, y_train= inputs.load_nt3_train_data(train_file, self.logger)
            # (x_train, y_train), (x_test, y_test) = inputs.load_nt3_data(train_file, self.logger)
            # x_train, y_train = inputs.load_nt3_test_data(train_file, self.logger)
            # build the model
            model = nt3_model.build_model(x_train.shape[1], self.args.dense, classes, self.logger)
            # compile the model
            model = nt3_model.compile_model(model, self.args, self.logger)
        else:
            # tc1 model
            train_file = self.args.data_path + "/tc1/type_18_300_train.csv"
            # test_file = self.args.data_path + "/tc1/type_18_300_test.csv"
            classes = 36
            # load input data
            x_train, y_train= inputs.load_tc1_train_data(train_file, classes, self.logger)
            # x_test, y_test = inputs.load_tc1_test_data1(test_file, classes, self.logger)
            # build the model
            model = tc1_model.build_model(x_train.shape[1], self.args.dense, classes, self.logger)
            # compile the model
            model = tc1_model.compile_model(model, self.args, self.logger)
        
        # start asynchronous save model thread
        if self.asyncSaveModel:
            self.asyncSaveModel.start_thread()

        # define call backs
        cbacks = [hvd.callbacks.BroadcastGlobalVariablesCallback(0),
                  #ReduceLROnPlateau(monitor='loss', factor=0.1, patience=10, verbose=1, mode='auto', min_delta=0.0001, cooldown=0, min_lr=0),
                  ckpt_cbk.CustomModelCheckPoint(self.rank, self.args, self.logger, self.redis, self.pubsub_chnl, self.comm, self.asyncSaveModel),
                #   reduce_lr,
                  ]
        # train the model
        if self.model_type == "nt3":
            model = nt3_model.train_model(model, x_train, y_train, cbacks, self.args, self.logger)
            # model = nt3_model.train_model1(model, x_train, y_train, x_test, y_test, cbacks, self.args, self.logger)
        else:
            model = tc1_model.train_model(model, x_train, y_train, cbacks, self.args, self.logger)
            # model = tc1_model.train_model1(model, x_train, y_train, x_test, y_test, cbacks, self.args, self.logger)

        time.sleep(1) 
        # Notify consumer there is no more model updates
        start = timeit.default_timer()
        if self.asyncSaveModel:
            self.asyncSaveModel.done()
            self.logger.log("Notify consumer no more model update, chnnel: %s" % self.pubsub_chnl, start)
            time.sleep(1)
            self.asyncSaveModel.join_thread()
        else:
            self.redis.publish(self.pubsub_chnl, "Done")
            self.logger.log("Notify consumer no more model update, chnnel: %s" % self.pubsub_chnl, start)
        
        
