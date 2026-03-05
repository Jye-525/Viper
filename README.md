# Viper

**Viper** is a high-performance I/O framework for transparently updating, storing, and transferring Deep Neural Network (DNN) models between producers (training servers) and consumers (inference servers). It addresses two core challenges in scientific DL workflows: balancing the trade-off between model update frequency and training/inference performance, and accelerating model data discovery and delivery.

## Project Structure

```
Viper/
├── viper/                    # Core C++/CUDA library (builds to viper.cpython-*.so)
│   ├── src/                  # C++ source files
│   ├── include/              # C++ headers
│   └── CMakeLists.txt
├── apps/                     # Application examples
│   ├── common/               # Shared utilities (logging, arg parsing, statistics)
│   ├── NT3/                  # CANDLE NT3 benchmark (producer + consumer)
│   ├── TC1/                  # CANDLE TC1 benchmark (producer + consumer)
│   └── ptyNN/                # PtychoNN benchmark (producer + consumer)
├── external_libraries/       # Third-party dependencies (see external_libraries/README.md)
├── scripts/                  # Job submission scripts for ALCF Polaris
├── requirements.txt          # Python dependencies
└── README.md
```

## Prerequisites

### System Requirements

- Linux with CUDA-capable GPU
- MPI implementation (e.g., MPICH, Cray MPICH)
- CUDA toolkit
- CMake >= 3.18
- C++20 compiler
- Python >= 3.8
- Redis

### Build External Libraries

Viper depends on several C/C++ libraries. Sources are provided in `external_libraries/`. See [`external_libraries/README.md`](external_libraries/README.md) for detailed build instructions.

```bash
export INSTALL_PREFIX=$HOME/viper_deps

# Build in order: hiredis → redis-plus-plus → rapidjson → HDF5 → LowFive
# See external_libraries/README.md for step-by-step commands
```

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note:** On HPC systems like ALCF Polaris, TensorFlow and Horovod are typically available through pre-built conda environments. Use the system-provided environment when available.

## Building and Installing Viper

### Option 1: pip install (recommended)

This installs the `viper` module directly into your Python environment:

```bash
export VIPER_DEP_INSTALL_DIR=$INSTALL_PREFIX
export NVTX_DIR=$(pwd)/external_libraries/NVTX

cd viper
pip install .
```

After installation, `import viper` works from anywhere in your Python environment.

### Option 2: CMake build (development)

For iterative development without reinstalling:

```bash
cd viper
mkdir -p build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DVIPER_DEP_INSTALL_DIR=$INSTALL_PREFIX \
  -DNVTX_DIR=$(pwd)/../../external_libraries/NVTX
make -j
```

This produces `viper.cpython-*.so` in the build directory. Add it to your `PYTHONPATH`:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```

## Data Preparation

### PtychoNN

The ptyNN app requires preprocessed PtychoNN data. This is a **one-time** step.

1. Download the raw PtychoNN dataset from the [PtychoNN repository](https://github.com/mcherukara/PtychoNN). You need:
   - `20191008_39_diff.npz` (diffraction patterns)
   - `20191008_39_amp_pha_10nm_full.npy` (amplitude and phase)

2. Run the preprocessing script to resize, split, and save train/test `.npy` files:

```bash
python apps/ptyNN/preprocess_data.py /path/to/ptychonn/data/
```

This produces `X_train.npy`, `Y_I_train.npy`, `Y_phi_train.npy`, `X_test.npy`, `Y_I_test.npy`, `Y_phi_test.npy` in the same directory. Pass this directory as `--data-path` when running the ptyNN app.

### NT3 / TC1

The NT3 and TC1 apps use CANDLE benchmark datasets (CSV format). Place them in your data directory and pass the path via `--data-path`.

## Running Applications

Viper includes three benchmark applications that demonstrate the producer-consumer pattern:

| App | Description | Producer | Consumer |
|-----|-------------|----------|----------|
| **NT3** | CANDLE NT3 cancer classification | `candel_nt3_prod.py` | `candel_nt3_cons.py` |
| **TC1** | CANDLE TC1 tumor classification | `candel_tc1_prod.py` | `candel_tc1_cons.py` |
| **ptyNN** | PtychoNN phase retrieval | `ptyNN_prod.py` | `ptyNN_cons.py` |

### Quick Start (Local)

Each app requires **2 MPI ranks** — one producer (training) and one consumer (inference), each with its own GPU. You need either a machine with 2 GPUs or 2 separate nodes.

```bash
# 1. Start Redis server
redis-server &

# 2. Create directories for model checkpoints and logs
mkdir -p /tmp/viper_models /tmp/viper_logs

# 3. Run NT3 example with p2p-mem-cpu transfer (from the Viper root directory)
cd apps/NT3
mpiexec \
  -np 1 python candel_nt3_prod.py \
    --conf-file=../prod_cons.yaml \
    --model-path=/tmp/viper_models \
    --redis-ip=127.0.0.1 \
    --log-path=/tmp/viper_logs \
    --transfer-mode=p2p-mem-cpu \
    --update-freq=56 \
    --max-bts=448 \
  : \
  -np 1 python candel_nt3_cons.py \
    --conf-file=../prod_cons.yaml \
    --model-path=/tmp/viper_models \
    --redis-ip=127.0.0.1 \
    --log-path=/tmp/viper_logs \
    --transfer-mode=p2p-mem-cpu \
    --infer-methods=1
```

The `apps/prod_cons.yaml` config file defines the MPI rank mapping between producer and consumer processes. See `scripts/run_app.sh` for a full example with all transfer modes.

### Running on ALCF Polaris

Job submission scripts are provided in `scripts/`:

```bash
# Submit a job for a specific app (nt3, tc1, or ptychonn)
qsub -v app=nt3 scripts/run_polaris.sh

# Run all three apps sequentially
qsub -v app=all scripts/run_polaris.sh
```

### Transfer Modes

Viper supports multiple data transfer methods, set via `--transfer-mode`:

| Mode | Description |
|------|-------------|
| `p2p-mem-cpu` | MPI point-to-point via CPU memory (default) |
| `p2p-mem-gpu` | MPI point-to-point via GPU memory (zero-copy) |
| `pfs` | Save/Load HDF5 files on parallel filesystem using viper |
| `raw-pfs` | Save/Load HDF5 files on parallel filesystem using h5py |
| `lowfive-mem` | In-memory transfer via LowFive HDF5 VOL plugin |

### Command-Line Options

Key options accepted by all producer/consumer scripts:

| Option | Default | Description |
|--------|---------|-------------|
| `--transfer-mode` | `pfs` | Data transfer method (see above) |
| `--async-mode` | disabled | Enable async transfer (for p2p-mem modes) |
| `--redis-ip` | `127.0.0.1` | Redis server address |
| `--update-freq` | varies | Checkpoint every N training iterations |
| `--max-bts` | varies | Max training iterations |
| `--epochs` | varies | Training epochs |
| `--bs` | `20` | Training batch size |
| `--model-path` | varies | Path to save/load model checkpoints |
| `--log-path` | varies | Path for log output |
| `--infer-methods` | `1` | 0: fixed duration, 1: fixed request count |
| `--infer-reqs` | varies | Number of inference requests (when `--infer-methods=1`) |
