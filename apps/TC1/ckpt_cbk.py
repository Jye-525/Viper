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
        self.max_files = 10 # max number of model files in the model directory
        self.greedy_predictor = None
        self.iters_per_ep = 56
        self.ckpt_method = "fixed" # fixed, dp or greedy
        ## greedy_1 for NT3
        # self.ckpt_list = [156, 207, 269, 346, 449]
        # self.ckpt_list = [115, 119, 123, 127, 131, 135, 139, 143, 147, 151, 155, 159, 163, 167, 171, 175, 179, 183, 187, 191, 195, 199, 203, 207, 211, 215, 219, 223, 227, 231, 235, 240, 245, 250, 255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305, 311, 317, 323, 329, 335, 341, 347, 353, 359, 366, 373, 380, 387, 394, 401, 408, 416, 424, 432, 440, 448, 457, 466, 475, 484, 494, 504]  
        ## greedy_2 for NT3
        # self.ckpt_list = [118, 124, 130, 136, 142, 148, 154, 160, 167, 174, 181, 188, 195, 202, 209, 217, 225, 233, 241, 249, 258, 267, 276, 285, 295, 305, 315, 326, 337, 348, 360, 372, 385, 398, 412, 426, 441, 457, 474, 492]
        ## greedy_3 for NT3
        # self.ckpt_list = [117, 122, 127, 132, 137, 142, 147, 153, 159, 165, 171, 177, 183, 189, 195, 201, 207, 214, 221, 228, 235, 242, 249, 257, 265, 273, 281, 289, 297, 306, 315, 324, 333, 343, 353, 363, 374, 385, 396, 408, 420, 433, 446, 460, 475, 490]
        ## greedy_1 for TC1 
        # self.ckpt_list = [457, 482, 507, 533, 559, 586, 613, 640, 668, 696, 725, 754, 783, 813, 843, 874, 905, 937, 970, 1003, 1037, 1071, 1106, 1142, 1178, 1215, 1253, 1292, 1332, 1372, 1413, 1455, 1498, 1542, 1587, 1634, 1682, 1731, 1781, 1833, 1886, 1941, 1998, 2056, 2116, 2178, 2243, 2310, 2379, 2451, 2526, 2604, 2686, 2772, 2862, 2957, 3057, 3163, 3275, 3394, 3522, 3659, 3808]
        ## greedy_2 for TC1 
        # self.ckpt_list = [457, 482, 507, 533, 559, 586, 613, 640, 668, 696, 725, 754, 784, 814, 844, 875, 907, 939, 972, 1005, 1039, 1074, 1109, 1145, 1182, 1219, 1257, 1296, 1336, 1377, 1419, 1462, 1506, 1551, 1597, 1644, 1692, 1741, 1792, 1844, 1898, 1953, 2010, 2069, 2130, 2193, 2258, 2326, 2396, 2469, 2545, 2625, 2708, 2795, 2887, 2984, 3086, 3194, 3309, 3432, 3564, 3706, 3860]
        ## greedy_3 for TC1
        # self.ckpt_list = [457, 482, 507, 533, 559, 585, 612, 639, 667, 695, 724, 753, 782, 812, 842, 873, 904, 936, 969, 1002, 1036, 1070, 1105, 1141, 1177, 1214, 1252, 1291, 1331, 1371, 1412, 1454, 1497, 1541, 1586, 1632, 1680, 1729, 1779, 1831, 1884, 1939, 1995, 2053, 2113, 2175, 2239, 2306, 2375, 2447, 2522, 2600, 2682, 2767, 2857, 2951, 3050, 3155, 3266, 3385, 3512, 3648, 3795]
        ## greedy_4 for TC1-DRAM and PFS
        # self.ckpt_list = [491, 552, 615, 680, 747, 817, 890, 966, 1045, 1128, 1215, 1306, 1402, 1503, 1610, 1724, 1845, 1975, 2115, 2266, 2431, 2612, 2813, 3039, 3298, 3600]
        # self.ckpt_list = [594, 772, 969, 1190, 1442, 1735, 2084, 2516, 3084]

    def on_train_start(self, logs):
        self.train_start = timeit.default_timer() 

    def on_epoch_begin(self, epoch, logs):
        if self.epoch == self.args.warmup_eps:
            # Notify consumer side to start timer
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
        self.logger.log("[begin_end: %.3f][predend_end: %.3f]Finished_1 epoch %d batch %d. loss=%.6f, acc=%.6f, mae=%.6f, cross_entropy=%.6f" % 
            ((batch_end - self.batch_ts), (batch_end - self.pre_batch_ts), self.epoch, batch, logs['loss'], 
            logs['accuracy'], logs['mae'], logs['categorical_crossentropy']), self.batch_ts) 
        
        if self.epoch < self.args.warmup_eps:
            # warmup stage, no need to save model
            return

        # start = timeit.default_timer()
        self.batch_no += 1
        self.sum_batches += 1
        if self.ckpt_method == "fixed":
            if self.batch_no >= self.save_freq:
                # save the model
                self.save_model_weights(self.model_ver, logs)
                self.model_ver += 1
                self.batch_no = 0
        elif self.ckpt_method == "greedy" or self.ckpt_method == "dp":
            # if self.greedy_predictor is not None:
            #    if self.greedy_predictor.is_checkpoint(logs['loss']):
            #        self.save_model_weights(self.model_ver, logs)
            #        self.model_ver += 1
            #        self.greedy_predictor.update_ckpt(self.sum_batches, logs['loss'])
        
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
        # self.logger.log("Finished_1 epoch %d. loss=%.6f, acc=%.6f, mae=%.6f, cross_entropy=%.6f, val_loss=%.6f, val_acc=%.6f, val_mae=%.6f, val_cross_entropy=%.6f" % (self.epoch, logs['loss'], logs['accuracy'], logs['mae'], logs['categorical_crossentropy'], logs['val_loss'], logs['val_accuracy'], logs['val_mae'], logs['val_categorical_crossentropy']))
        if self.epoch == self.args.warmup_eps and self.ckpt_method == "greedy":
            # init the greedy predictor
            self.greedy_predictor = perf_predictor.greedy_predictor(logs['loss'])
        if self.epoch >= self.args.warmup_eps:
            cur_infer_loss = self.redis.get("nt3_cur_infer_loss")
            self.logger.log("Current inference loss is %s" % cur_infer_loss)
    
    def on_train_end(self, logs):
        self.logger.log("call back train end(from infer start)", self.train_start1)
        self.logger.log("call back train end", self.train_start)
        if self.greedy_predictor is not None:
            self.logger.log("checkpoint schedule from greedy algorithm: %s " % (self.greedy_predictor.ckpt_intervals))

    def save_model_weights(self, ver, logs):
        model_name = self.args.model_name + "_" + str(self.rank) + "_" + str(ver)
        tmp_ver = ((ver - 1) % self.max_files) + 1
        tmp_name = self.args.model_name + "_" + str(self.rank) + "_" + str(tmp_ver) 
        full_path = self.args.model_path + '/' + tmp_name + '.' + self.args.save_fmt
        # full_path = self.args.model_path + '/' + model_name + '.' + self.args.save_fmt
        model_md = {'name': model_name, 'version': ver, 'type': 'keras.h5', 'file_path': full_path}
        #Method 2. save to buffer
        if self.args.transfer_mode == "raw-pfs":
            tmp_ver = ((ver - 1) % self.max_files) + 1
            start = timeit.default_timer()
            self.model.save_weights(full_path, save_format=self.args.save_fmt)
            self.logger.log("Save model %s through low-five to PFS. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
            # notify consumer
            start = timeit.default_timer()
            self.redis.publish(self.channel, json.dumps(model_md))
            self.logger.log("Notify consumer model %s is available " % model_name, start)

        if self.args.transfer_mode == "lowfive-mem":
            # Synchonize method to transfer the model to consumer
            # notify consumer ready to receive
            start = timeit.default_timer()
            self.redis.publish(self.channel, json.dumps(model_md))
            self.logger.log("Notify consumer model %s is available " % model_name, start)
            start = timeit.default_timer()
            self.model.save_weights(full_path, save_format=self.args.save_fmt) 
            self.logger.log("Save model %s through low-five to Mem. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
                

        if self.args.transfer_mode == "pfs":
            import viper
            start = timeit.default_timer()
            wts_names = [layer_wt.name for layer_wt in self.model.weights]
            viper.write_wts_file(self.model.get_weights(), wts_names, full_path)
            self.logger.log("Save model %s through PFS. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)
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
                self.logger.log("Save model %s through MPI peer-to-peer Mem in Async mode. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)   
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
                self.logger.log("Save model %s through MPI peer-to-peer Mem. accuracy=%.6f loss=%.6f" % (model_name, logs["accuracy"], logs["loss"]), start)  

        
