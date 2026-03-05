import timeit
import common.comm_util as comm_util
import tensorflow as tf
import horovod.tensorflow.keras as hvd
from tensorflow.keras.layers import Input, Dense, Dropout, Activation, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.models import Sequential

# Note: P == x_train.shape[1]
def build_model(P, dense, classes, logger: comm_util.Logger):
    # start = timeit.default_timer()
    model = Sequential()
    model.add(Conv1D(filters=128, kernel_size=20, strides=1, padding='valid', input_shape=(P, 1)))
    model.add(Activation('relu'))
    model.add(MaxPooling1D(pool_size=1))
    model.add(Conv1D(filters=128, kernel_size=10, strides=1, padding='valid'))
    model.add(Activation('relu'))
    model.add(MaxPooling1D(pool_size=10))
    model.add(Flatten())
    model.add(Dense(dense))  # Change here to make the model bigger 
    model.add(Activation('relu'))
    model.add(Dropout(0.1))
    model.add(Dense(20))
    model.add(Activation('relu'))
    model.add(Dropout(0.1))
    model.add(Dense(classes))
    model.add(Activation('softmax'))
    # logger.log("Build DNN model for nt3", start)
    return model

def compile_model(model, args, logger: comm_util.Logger):
    start = timeit.default_timer()
    opt = tf.keras.optimizers.SGD(learning_rate=args.base_lr, momentum=args.momentum)
    # opt = tf.keras.optimizers.SGD(learning_rate=args.base_lr) 
    # opt = hvd.DistributedOptimizer(opt, op=horovod.tensorflow.Sum)
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=["accuracy", 'mae', 'categorical_crossentropy'])
    logger.log("Compile the TC1 DNN model", start)
    return model

def train_model(model, x_train, y_train, cbacks, args, logger: comm_util.Logger): 
    t_epochs = args.warmup_eps + args.epochs
    #t_epochs = args.epochs 
    start = timeit.default_timer()
    model.fit(x_train, y_train, shuffle=True,
                batch_size=args.bs,
                epochs=t_epochs,
                verbose=0,
                #validation_data=(x_test, y_test),
                callbacks=cbacks)
    logger.log("Training TC1 model %s" % (args.model_name), start)
    return model

def train_model1(model, x_train, y_train, x_test, y_test, cbacks, args, logger: comm_util.Logger): 
    t_epochs = args.warmup_eps + args.epochs
    #t_epochs = args.epochs 
    start = timeit.default_timer()
    model.fit(x_train, y_train, shuffle=True,
                batch_size=args.bs,
                epochs=t_epochs,
                verbose=0,
                validation_data=(x_test, y_test),
                callbacks=cbacks)
    logger.log("Training TC1 model %s" % (args.model_name), start)
    return model