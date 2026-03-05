"""
One-time preprocessing script for PtychoNN data.

Downloads the raw diffraction and real-space data, resizes, splits into
train/test sets, and saves as .npy files for use by the ptyNN producer.

For the raw PtychoNN dataset, see: https://github.com/mcherukara/PtychoNN

Usage:
    python preprocess_data.py <data_path>

    <data_path>  Directory containing the raw PtychoNN files:
                   - 20191008_39_diff.npz
                   - 20191008_39_amp_pha_10nm_full.npy

    Processed output files (X_train.npy, Y_I_train.npy, Y_phi_train.npy,
    X_test.npy, Y_I_test.npy, Y_phi_test.npy) will be saved to the same directory.
"""
import sys
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
from sklearn.utils import shuffle

if len(sys.argv) < 2:
    print("Usage: python preprocess_data.py <data_path>")
    print("  <data_path>: directory containing raw PtychoNN .npz/.npy files")
    sys.exit(1)

data_path = sys.argv[1].rstrip('/') + '/'
h, w = 64, 64

data_diffr = np.load(data_path + '20191008_39_diff.npz')['arr_0']
# pre-process the diff data
data_diffr_red = np.zeros((data_diffr.shape[0], data_diffr.shape[1], 64, 64), float)
for i in tqdm(range(data_diffr.shape[0])):
    for j in range(data_diffr.shape[1]):
        data_diffr_red[i, j] = resize(data_diffr[i, j, 32:-32, 32:-32], (64, 64), preserve_range=True, anti_aliasing=True)
        data_diffr_red[i, j] = np.where(data_diffr_red[i, j] < 3, 0, data_diffr_red[i, j])

# read the real space data
real_space = np.load(data_path + '20191008_39_amp_pha_10nm_full.npy')
amp = np.abs(real_space)
ph = np.angle(real_space)

# print original data shape
print("data_diffr_red.shape = ", data_diffr_red.shape)
print("real_space amp.shape = ", amp.shape)
print("real_space ph.shape = ", ph.shape)

# split the dataset into training and testing
# 1. Specify the lines of data for training and the lines of data for testing
nltrain = 100  # How many lines of data to use for training?
nltest = 60    # How many lines for the test set?
tst_strt = amp.shape[0] - nltest  # Where to index from

# 2. Split the dataset
X_train = data_diffr_red[:nltrain, :].reshape(-1, h, w)[:, :, :, np.newaxis]
X_test = data_diffr_red[tst_strt:, tst_strt:].reshape(-1, h, w)[:, :, :, np.newaxis]
Y_I_train = amp[:nltrain, :].reshape(-1, h, w)[:, :, :, np.newaxis]
Y_I_test = amp[tst_strt:, tst_strt:].reshape(-1, h, w)[:, :, :, np.newaxis]
Y_phi_train = ph[:nltrain, :].reshape(-1, h, w)[:, :, :, np.newaxis]
Y_phi_test = ph[tst_strt:, tst_strt:].reshape(-1, h, w)[:, :, :, np.newaxis]

ntrain = X_train.shape[0] * X_train.shape[1]
ntest = X_test.shape[0] * X_test.shape[1]

# 3. shuffle the training and testing data
X_train, Y_I_train, Y_phi_train = shuffle(X_train, Y_I_train, Y_phi_train, random_state=0)
X_test, Y_I_test, Y_phi_test = shuffle(X_test, Y_I_test, Y_phi_test, random_state=0)

# 4. Save the train and test data set
# train dataset
np.save(data_path + 'X_train.npy', X_train)        # Diffraction data
np.save(data_path + 'Y_I_train.npy', Y_I_train)    # Intensity data
np.save(data_path + 'Y_phi_train.npy', Y_phi_train) # Phase data

# test dataset
np.save(data_path + 'X_test.npy', X_test)
np.save(data_path + 'Y_I_test.npy', Y_I_test)
np.save(data_path + 'Y_phi_test.npy', Y_phi_test)

print(f"Saved preprocessed data to {data_path}")
print(f"  Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
