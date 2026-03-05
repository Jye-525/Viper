import timeit, threading, time
import redis
import numpy as np
import tensorflow as tf
# import horovod.tensorflow.keras as hvd
import inputs
import ptyNN_model
import ckpt_cbk
import viper

class TrainingThread(threading.Thread):
    def __init__(self, args, logger, rank, _comm):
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

    def run(self): 
        # load input data
        x_train, y_train = inputs.load_ptyNN_data(self.args.data_path, "train", self.logger)
        print(x_train.shape, y_train[0].shape, y_train[1].shape)
        # tf.keras.backend.clear_session()
        # build the model
        model = ptyNN_model.build_model(self.logger)
        # compile the model
        model = ptyNN_model.compile_model(model, self.args, self.logger)
        model.load_weights("/lus/grand/projects/VeloC/jye/triple_r/base_model/base_ptychoNN_init.h5")
        
        # start asynchronous save model thread
        if self.asyncSaveModel:
            self.asyncSaveModel.start_thread()

        # define call backs
        cbacks = [
            # tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5,
            #                   patience=1, min_lr=0.0001, verbose=1),
            ckpt_cbk.CustomModelCheckPoint(self.rank, self.args, self.logger, self.redis, self.pubsub_chnl, self.comm, self.asyncSaveModel)
                  ]
        
        # train the model
        model = ptyNN_model.train_model(model, x_train, y_train, cbacks, self.args, self.logger)
        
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
        
        
