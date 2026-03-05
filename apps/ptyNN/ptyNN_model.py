import timeit
import common.comm_util as comm_util
import tensorflow as tf

from keras.layers import Input, Conv2D, MaxPool2D, UpSampling2D, BatchNormalization, ReLU
from keras.models import Model

def Conv_Pool_block(x0,nfilters,w1=3,w2=3,p1=2,p2=2, padding='same', data_format='channels_last'):
    # x0 = Conv2D(nfilters, (w1, w2), activation='relu', padding=padding, data_format=data_format)(x0)
    # x0 = Conv2D(nfilters, (w1, w2), activation='relu', padding=padding, data_format=data_format)(x0)
    # x0 = MaxPool2D((p1, p2), padding=padding, data_format=data_format)(x0)
    x0 = Conv2D(nfilters, (w1, w2), padding=padding, data_format=data_format)(x0)
    x0 = BatchNormalization()(x0)
    x0 = ReLU()(x0)
    x0 = Conv2D(nfilters, (w1, w2), padding=padding, data_format=data_format)(x0)
    x0 = BatchNormalization()(x0)
    x0 = ReLU()(x0)
    x0 = MaxPool2D((p1, p2), padding=padding, data_format=data_format)(x0) 
    return x0

def Conv_Up_block(x0,nfilters,w1=3,w2=3,p1=2,p2=2,padding='same', data_format='channels_last'):
    # x0 = Conv2D(nfilters, (w1, w2), activation='relu', padding=padding, data_format=data_format)(x0)
    # x0 = Conv2D(nfilters, (w1, w2), activation='relu', padding=padding, data_format=data_format)(x0)
    # x0 = UpSampling2D((p1, p2), data_format=data_format)(x0)
    x0 = Conv2D(nfilters, (w1, w2), padding=padding, data_format=data_format)(x0)
    x0 = BatchNormalization()(x0)
    x0 = ReLU()(x0)
    x0 = Conv2D(nfilters, (w1, w2), padding=padding, data_format=data_format)(x0)
    x0 = BatchNormalization()(x0)
    x0 = ReLU()(x0)
    x0 = UpSampling2D((p1, p2), data_format=data_format)(x0) 
    return x0

def build_model(logger: comm_util.Logger):
    h, w = 64, 64
    input_img = Input(shape=(h, w, 1)) 

    # encoder filters
    # e_para1, e_para2, e_para3 = 32, 64, 128
    e_para1, e_para2, e_para3 = 512, 1024, 2048
    e_para4 = 4096
    w1, w2 = 3, 3 
    # e_para1, e_para2, e_para3 = 1280, 2560, 3840 
    x = Conv_Pool_block(input_img,e_para1,w1=w1,w2=w2,p1=2,p2=2, padding='same', data_format='channels_last')
    x = Conv_Pool_block(x,e_para2,w1=w1,w2=w2,p1=2,p2=2, padding='same', data_format='channels_last')
    x = Conv_Pool_block(x,e_para3,w1=w1,w2=w2,p1=2,p2=2, padding='same', data_format='channels_last')
    x = Conv_Pool_block(x,e_para4,w1=w1,w2=w2,p1=2,p2=2, padding='same', data_format='channels_last')
    #Activations are all ReLu
    encoded=x

    # decoder filters
    # d_para1, d_para2, d_para3 = 128, 64, 32
    d_para1 = e_para4
    d_para2, d_para3, d_para4 = e_para3, e_para2, e_para1
    #Decoding arm 1
    x1 = encoded
    x1=Conv_Up_block(x1,d_para1,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x1=Conv_Up_block(x1,d_para2,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x1=Conv_Up_block(x1,d_para3,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x1=Conv_Up_block(x1,d_para4,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')

    decoded1 = Conv2D(1, (w1, w2), padding='same')(x1)

    #Decoding arm 2
    x2 = encoded
    x2=Conv_Up_block(x2,d_para1,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x2=Conv_Up_block(x2,d_para2,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x2=Conv_Up_block(x2,d_para3,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')
    x2=Conv_Up_block(x2,d_para4,w1=w1,w2=w2,p1=2,p2=2,padding='same', data_format='channels_last')

    decoded2 = Conv2D(1, (w1, w2), padding='same')(x2)

    #Put together
    autoencoder = Model(input_img, [decoded1, decoded2])

    return autoencoder

def compile_model(model, args, logger: comm_util.Logger):
    start = timeit.default_timer()
    opt = tf.keras.optimizers.Adam(learning_rate=0.001)
    # opt = tf.keras.optimizers.SGD(learning_rate=0.0001)
    # model.compile(optimizer='adam', loss='mean_absolute_error')
    model.compile(optimizer=opt, loss='mean_absolute_error')
    logger.log("Compile the DNN model", start)
    return model

def train_model(model, x_train, y_train, cbacks, args, logger: comm_util.Logger): 
    t_epochs = args.warmup_eps + args.epochs
    # t_epochs = 2
    batch_size = args.bs
    #t_epochs = args.epochs 
    start = timeit.default_timer()
    model.fit(x_train, y_train, shuffle=True, batch_size=batch_size, verbose=0, 
                           epochs=t_epochs, callbacks=cbacks)
    logger.log("Training model %s" % (args.model_name), start)
    return model
