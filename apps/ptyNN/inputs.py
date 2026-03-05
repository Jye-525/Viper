import timeit
import common.comm_util as comm_util
import numpy as np

def load_ptyNN_data(data_path: str, type: str, logger: comm_util.Logger):
    assert type == "train" or type == "test"
    start = timeit.default_timer()
    x_file = f"{data_path}X_{type}.npy"
    y_I_file = f"{data_path}Y_I_{type}.npy"
    y_phi_file = f"{data_path}Y_phi_{type}.npy" 
    
    # load the data
    X = np.load(x_file)
    Y_I = np.load(y_I_file)
    Y_phi = np.load(y_phi_file)

    print(f"X_{type}.shape = {X.shape}")
    print(f"Y_I_{type}.shape = {Y_I.shape}")
    print(f"Y_phi_{type}.shape = {Y_phi.shape}")
    logger.log(f"Load PtychoNN {type} data: X.shape = {X.shape}, Y_I.shape = {Y_I.shape}, Y_phi.shape = {Y_phi.shape}", start)
    return X, [Y_I, Y_phi]
