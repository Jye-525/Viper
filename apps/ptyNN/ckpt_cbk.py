import io,os
import lowfive
import timeit
import tensorflow as tf
import redis
import json
import copy
import nvtx
import common.perf_predictor as perf_predictor

class CustomModelCheckPoint(tf.keras.callbacks.Callback):
    def __init__(self, rank, args, logger, redis_, pubsub_channel, _comm, asyncSaveModel=None):
        self.args = args
        self.logger = logger
        self.rank = rank
        self.epoch = 0
        self.batch_no = 0
        self.sum_batches = 0
        self.train_start = timeit.default_timer()
        self.train_start1 = timeit.default_timer()
        self.batch_ts = timeit.default_timer()
        self.pre_batch_ts = timeit.default_timer()
        self.save_freq = args.update_freq # integer, save the model after save_freq batches
        self.model_ver = 1
        self.redis = redis_
        self.channel = pubsub_channel 
        self.check_cpt = True
        self.comm = _comm
        self.asyncSaveModel = asyncSaveModel
        self.max_files = 10
        self.greedy_predictor = None
        self.iters_per_ep = 805
        self.ckpt_method = "fixed"
        # self.ckpt_method = "greedy"
        # self.ckpt_list = [2059, 2691, 3610, 4999, 7245, 10906]

    def on_train_start(self, logs):
        self.train_start = timeit.default_timer()
        
    def on_epoch_begin(self, epoch, logs):
        if self.epoch == self.args.warmup_eps:
            self.train_start1 = timeit.default_timer()
            self.logger.log("Notify consumer to start, chnnel: %s" % self.channel)
            # Notify consumer side to start timer
            self.redis.publish(self.channel, "Start")

    def on_batch_begin(self, batch, logs):
        self.batch_ts = timeit.default_timer()
        if self.epoch == 0 and self.batch_no == 0:
            self.pre_batch_ts = timeit.default_timer()

    def on_batch_end(self, batch, logs):
        batch_end = timeit.default_timer()
        # self.logger.log("[begin_end: %.3f][predend_end: %.3f]Finished_1 epoch %d batch %d. loss=%.6f, acc=%.6f" % 
        #     ((batch_end - self.batch_ts), (batch_end - self.pre_batch_ts), self.epoch, batch, logs['loss'], 
        #     logs['accuracy']), self.batch_ts)
        self.logger.log("[begin_end: %.3f][predend_end: %.3f]Finished_1 epoch %d batch %d. loss=%.6f" % 
            ((batch_end - self.batch_ts), (batch_end - self.pre_batch_ts), self.epoch, batch, logs['loss']), self.batch_ts)  

        if self.epoch < self.args.warmup_eps:
            # finish warm up stages
            return

        self.batch_no += 1
        self.sum_batches += 1

        if self.ckpt_method == "fixed":
            if self.batch_no >= self.save_freq:
                # save the model
                self.save_model_weights(self.model_ver, logs)
                self.model_ver += 1
                self.batch_no = 0
        elif self.ckpt_method == "greedy" or self.ckpt_method == "dp":
            #dynamic programming predictor
            current_batch_id = self.sum_batches + self.args.warmup_eps * self.iters_per_ep
            if self.model_ver <= len(self.ckpt_list) and current_batch_id == self.ckpt_list[self.model_ver - 1]:
               # checkpoint
               self.save_model_weights(self.model_ver, logs)
               self.model_ver += 1

        if self.sum_batches >= self.args.max_bts:
            self.model.stop_training = True

        self.pre_batch_ts = timeit.default_timer()

    def on_epoch_end(self, epoch, logs):
        self.epoch += 1
        # if self.epoch == self.args.warmup_eps and self.ckpt_method == "greedy":
        #     # init the greedy predictor
        #     self.greedy_predictor = perf_predictor.greedy_predictor(logs['loss'])
        # if self.epoch >= self.args.warmup_eps:
        #     cur_infer_loss = self.redis.get("nt3_cur_infer_loss")
        #     self.logger.log("Current inference loss is %s" % cur_infer_loss)   
    
    def on_train_end(self, logs):
        self.logger.log("call back train end(from infer start)", self.train_start1)
        self.logger.log("call back train end", self.train_start)
        # if self.greedy_predictor is not None:
        #     self.logger.log("checkpoint schedule from greedy algorithm: %s " % (self.greedy_predictor.ckpt_intervals))

    def save_model_weights(self, ver, logs):
        model_name = self.args.model_name + "_" + str(self.rank) + "_" + str(ver)
        tmp_ver = ((ver - 1) % self.max_files) + 1
        tmp_name = self.args.model_name + "_" + str(self.rank) + "_" + str(tmp_ver) 
        full_path = self.args.model_path + '/' + tmp_name + '.' + self.args.save_fmt
        model_md = {'name': model_name, 'version': ver, 'type': 'keras.h5', 'file_path': full_path}
        #Method 2. save to buffer
        if self.args.transfer_mode == "raw-pfs":
            tmp_ver = ((ver - 1) % self.max_files) + 1
            start = timeit.default_timer()
            self.model.save_weights(full_path, save_format=self.args.save_fmt)
            # self.logger.log("Save model %s through low-five to PFS. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
            self.logger.log("Save model %s through low-five to PFS. loss=%.6f" % (model_name, logs["loss"]), start)
            # notify consumer
            start = timeit.default_timer()
            self.redis.publish(self.channel, json.dumps(model_md))
            self.logger.log("Notify consumer model %s is available " % model_name, start)

        if self.args.transfer_mode == "lowfive-mem": 
            start = timeit.default_timer()
            self.redis.publish(self.channel, json.dumps(model_md))
            self.logger.log("Notify consumer model %s is available " % model_name, start)
            start = timeit.default_timer()
            self.model.save_weights(full_path, save_format=self.args.save_fmt) 
            # self.logger.log("Save model %s through low-five to Mem. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
            self.logger.log("Save model %s through low-five to Mem. loss=%.6f" % (model_name, logs["loss"]), start)

        if self.args.transfer_mode == "pfs":
            import viper
            start = timeit.default_timer()
            wts_names = [layer_wt.name for layer_wt in self.model.weights]
            viper.write_wts_file(self.model.get_weights(), wts_names, full_path)
            # self.logger.log("Save model %s through PFS. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
            self.logger.log("Save model %s through PFS. loss=%.6f" % (model_name, logs["loss"]), start)
            # notify consumer
            start = timeit.default_timer()
            self.redis.publish(self.channel, json.dumps(model_md))
            self.logger.log("Notify consumer model %s is available " % model_name, start)

        # mpi4py peer-to-peer memory transfer
        if self.args.transfer_mode == "p2p-mem-cpu" or self.args.transfer_mode == "p2p-mem-gpu":
            if self.asyncSaveModel:
                start = timeit.default_timer()
                if self.args.transfer_mode == "p2p-mem-cpu":
                    with nvtx.annotate(message="get_weights", color="purple"):
                        wts_lst = self.model.get_weights()
                    with nvtx.annotate(message="viper_save_weights", color="gray"): 
                        self.asyncSaveModel.save_weights(wts_lst) 
                if self.args.transfer_mode == "p2p-mem-gpu":
                    # gpu transfer, make a copy of tensor on gpu
                    wts_lst = [tf.identity(layer_wt.read_value_no_copy()) for layer_wt in self.model.weights]
                    self.asyncSaveModel.save_weights_gpu(wts_lst) 
                # self.logger.log("Save model %s through MPI peer-to-peer Mem in Async mode. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)  
                self.logger.log("Save model %s through MPI peer-to-peer Mem in Async mode. loss=%.6f" % (model_name, logs["loss"]), start)  
            else:
                import viper
                # notify consumer ready to receive
                start = timeit.default_timer()
                self.redis.publish(self.channel, json.dumps(model_md))
                self.logger.log("Notify consumer model %s is available " % model_name, start)
                start = timeit.default_timer()
                if self.args.transfer_mode == "p2p-mem-cpu": 
                    viper.send_wts(self.model.get_weights(), 1) # send data to rank 1
                if self.args.transfer_mode == "p2p-mem-gpu":
                    wts_lst = [layer_wt.read_value_no_copy() for layer_wt in self.model.weights]
                    viper.send_wts_gpu(wts_lst, 1) # send data to rank 1
                # self.logger.log("Save model %s through MPI peer-to-peer Mem. model accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
                self.logger.log("Save model %s through MPI peer-to-peer Mem. model loss=%.6f" % (model_name, logs["loss"]), start)  

