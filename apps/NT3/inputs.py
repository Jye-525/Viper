import timeit
import common.comm_util as comm_util
import numpy as np
from sklearn.preprocessing import MaxAbsScaler

# tasken from Tensorflow
def to_categorical(y, num_classes=None):
    """Converts a class vector (integers) to binary class matrix.
    E.g. for use with categorical_crossentropy.
    Parameters
    ----------
    y: numpy array
        class vector to be converted into a matrix
        (integers from 0 to num_classes).
    num_classes: int
        total number of classes.
    Returns
    -------
    categorical: numpy array
        A binary matrix representation of the input. The classes axis is placed
        last.
    """
    y = np.array(y, dtype="int")
    input_shape = y.shape
    if input_shape and input_shape[-1] == 1 and len(input_shape) > 1:
        input_shape = tuple(input_shape[:-1])
    y = y.ravel()
    if not num_classes:
        num_classes = np.max(y) + 1
    n = y.shape[0]
    categorical = np.zeros((n, num_classes), dtype=np.float32)
    categorical[np.arange(n), y] = 1
    output_shape = input_shape + (num_classes,)
    categorical = np.reshape(categorical, output_shape)
    return categorical

def load_nt3_data(dataset_file: str, logger: comm_util.Logger):
    assert(dataset_file != None and dataset_file != "")
    import pickle
    try:
        start = timeit.default_timer()
        with open(dataset_file, "rb") as fn:
            x_train = pickle.load(fn)
            y_train = pickle.load(fn)
            x_test = pickle.load(fn)
            y_test = pickle.load(fn)
        # preprocessing Data
        x_train = np.expand_dims(x_train, axis=2)
        x_test = np.expand_dims(x_test, axis=2)
        x = np.concatenate((x_train, x_test), axis=0)
        y = np.concatenate((y_train, y_test), axis=0)
        nums = int(len(x)*0.8)
        x_train, y_train = x[:nums], y[:nums]
        x_test, y_test = x[nums:], y[nums:]
        logger.log("Load and preprocessing the candle-nt3 data. x_train.shape: %s, y_train.shape: %s, x_test.shape: %s, y_test.shape: %s" % (x_train.shape, y_train.shape, x_test.shape, y_test.shape), start)
        return (x_train, y_train), (x_test, y_test)
    except Exception as err:
        print(f"Unexpected error when open the dataset file (%s):\n\t%s" % (dataset_file, str(err)))

def load_nt3_test_data(train_file: str, logger: comm_util.Logger):
    assert(train_file != None and train_file != "")
    import pandas as pd
    start = timeit.default_timer()
    df_train = (pd.read_csv(train_file, header=None, usecols=None).values).astype("float32")
    # preprocessing training data
    seqlen = df_train.shape[1]
    df_x_train = df_train[:, 1:seqlen].astype("float32")
    # scaling the array 
    X_train = df_x_train
    X_train = MaxAbsScaler().fit_transform(X_train)
    # reshape the array
    X_train = np.expand_dims(X_train, axis=2)

    df_y_train = df_train[:, 0].astype("int")
    Y_train = to_categorical(df_y_train, 2)
    # # remove the abnormal data
    # obj = [221, 266]
    # X_train = np.delete(X_train, obj, axis=0)
    # Y_train = np.delete(Y_train, obj, axis=0)
    logger.log("Load and preprocessing the candle-nt3 data. x_test.shape: %s, y_test.shape: %s" % (X_train.shape, Y_train.shape), start)
    return (X_train, Y_train) 

def load_nt3_train_data(test_file: str, logger: comm_util.Logger):
    assert(test_file != None and test_file != "")
    import pandas as pd
    start = timeit.default_timer()
    df_test = (pd.read_csv(test_file, header=None, usecols=None).values).astype("float32")
    # preprocessing training data
    seqlen = df_test.shape[1]
    df_x_test = df_test[:, 1:seqlen].astype("float32")
    # scaling the array
    X_test = df_x_test 
    X_test = MaxAbsScaler(copy=False).fit_transform(X_test)
    # reshape the array
    X_test = np.expand_dims(X_test, axis=2)

    df_y_test = df_test[:, 0].astype("int")
    Y_test = to_categorical(df_y_test, 2)
    logger.log("Load and preprocessing the TC1 data. X_test.shape: %s, Y_test.shape: %s" % (X_test.shape, Y_test.shape), start) 
    return (X_test, Y_test)

def load_tc1_train_data(train_file: str, classes: int, logger: comm_util.Logger):
    '''Load training data from the specified csv file with the first column to use as label.
    This function assumes that the file does not have header row.'''
    assert(train_file != None and train_file != "")
    import pandas as pd
    start = timeit.default_timer()
    df_train = (pd.read_csv(train_file, header=None, usecols=None).values).astype("float32")
    # preprocessing training data
    seqlen = df_train.shape[1]
    df_x_train = df_train[:, 1:seqlen].astype("float32")
    # scaling the array 
    X_train = df_x_train
    X_train = MaxAbsScaler().fit_transform(X_train)
    # reshape the array
    X_train = np.expand_dims(X_train, axis=2)

    df_y_train = df_train[:, 0].astype("int")
    Y_train = to_categorical(df_y_train, classes)

    logger.log("Load and preprocessing the TC1 data. X_train.shape: %s, Y_train.shape: %s" % (X_train.shape, Y_train.shape), start)

    return X_train, Y_train

def load_tc1_test_data(test_file: str, classes: int, logger: comm_util.Logger):
    '''Load training data from the specified csv file with the first column to use as label.
    This function assumes that the file does not have header row.
    url: 
    '''
    assert(test_file != None and test_file != "")
    import pandas as pd
    start = timeit.default_timer()
    df_test = (pd.read_csv(test_file, header=None, usecols=None).values).astype("float32")
    # preprocessing training data
    seqlen = df_test.shape[1]
    df_x_test = df_test[:, 1:seqlen].astype("float32")
    # scaling the array
    X_test = df_x_test 
    X_test = MaxAbsScaler(copy=False).fit_transform(X_test)
    # reshape the array
    X_test = np.expand_dims(X_test, axis=2)

    df_y_test = df_test[:, 0].astype("int")
    Y_test = to_categorical(df_y_test, classes)

    # repeat the dataset by 5 times
    # X_test = np.repeat(X_test, 5, axis=0)
    # Y_test = np.repeat(Y_test, 5, axis=0)
    # X_test, Y_test = sklearn.utils.shuffle(X_test, Y_test) 

    logger.log("Load and preprocessing the TC1 data. X_test.shape: %s, Y_test.shape: %s" % (X_test.shape, Y_test.shape), start)

    return X_test, Y_test

def load_tc1_test_data1(test_file: str, classes: int, logger: comm_util.Logger):
    '''Load training data from the specified csv file with the first column to use as label.
    This function assumes that the file does not have header row.
    url: 
    '''
    assert(test_file != None and test_file != "")
    import pandas as pd
    start = timeit.default_timer()
    df_test = (pd.read_csv(test_file, header=None, usecols=None).values).astype("float32")
    # preprocessing training data
    seqlen = df_test.shape[1]
    df_x_test = df_test[:, 1:seqlen].astype("float32")
    # scaling the array
    X_test = df_x_test 
    X_test = MaxAbsScaler(copy=False).fit_transform(X_test)
    # reshape the array
    X_test = np.expand_dims(X_test, axis=2)

    df_y_test = df_test[:, 0].astype("int")
    Y_test = to_categorical(df_y_test, classes)

    # repeat the dataset by 5 times
    # X_test = np.repeat(X_test, 5, axis=0)
    # Y_test = np.repeat(Y_test, 5, axis=0)
    # X_test, Y_test = sklearn.utils.shuffle(X_test, Y_test) 

    logger.log("Load and preprocessing the TC1 data. X_test.shape: %s, Y_test.shape: %s" % (X_test.shape, Y_test.shape), start)

    return X_test, Y_test
