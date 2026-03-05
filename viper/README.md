# Viper

Viper is a C++/CUDA Python extension module for high-performance model weight
transfer in a producer-consumer architecture. It enables ML pipelines to
asynchronously send/receive model weights between a training application and an
inference server using MPI (direct host/GPU memory) and Redis (pub/sub
coordination), with support for both CPU (NumPy) and GPU (TensorFlow) tensors.

The module is built with [nanobind](https://github.com/wjakob/nanobind) and
produces a single shared library (`viper.cpython-*.so`) importable as
`import viper`.

## Directory Layout

```
viper/
├── CMakeLists.txt      # CMake build definition
├── pyproject.toml      # Python packaging (pip install .)
├── src/                # C++/CUDA source files
│   ├── viper.cpp               # nanobind module definition
│   ├── AsyncSaveModel.cpp      # Producer-side async weight sender
│   ├── LoadModelThread.cpp     # Consumer-side Redis-driven loader
│   ├── ModelThread.cpp         # Consumer-side direct MPI loader
│   └── sendRecvWeights.cpp     # Low-level MPI/CUDA weight transfer
└── include/            # Header files
    ├── AsyncSaveModel.h
    ├── LoadModelThread.h
    ├── ModelThread.h
    └── sendRecvWeights.h
```

## Prerequisites

### System Requirements

- CUDA toolkit
- MPI (e.g., MPICH, OpenMPI, or Cray MPICH on HPC systems)
- Python 3.8+
- CMake 3.18+

### Python Dependencies

```bash
pip install nanobind
```

### External C/C++ Libraries

Viper depends on the following third-party C/C++ libraries:

| Library | Purpose |
|---|---|
| hiredis | C client for Redis |
| redis-plus-plus | C++ Redis client (wraps hiredis) |
| rapidjson | JSON parsing for Redis messages |
| NVTX | NVIDIA profiling annotations (header-only) |
| HDF5 | Weight file serialization |

Source archives and build instructions are in
[`../external_libraries/README.md`](../external_libraries/README.md).
Build and install them to a common prefix (e.g., `$HOME/viper_deps`) before
building Viper.

## Installation

### Option A: pip install (recommended)

This is the standard way to install a Python package. After installation,
`import viper` works from anywhere — no need to copy `.so` files around.

```bash
cd viper/

pip install . \
  -C cmake.define.VIPER_DEP_INSTALL_DIR=$HOME/viper_deps \
  -C cmake.define.NVTX_DIR=/path/to/external_libraries/NVTX
```

This invokes CMake under the hood via
[scikit-build-core](https://scikit-build-core.readthedocs.io/) and installs the
built `viper` module into your Python environment.

To install in **development mode** (editable — rebuilds on import after source
changes):

```bash
pip install --no-build-isolation -e . \
  -C cmake.define.VIPER_DEP_INSTALL_DIR=$HOME/viper_deps \
  -C cmake.define.NVTX_DIR=/path/to/external_libraries/NVTX
```

### Option B: Manual CMake build

If you prefer to build manually:

```bash
cd viper/
mkdir build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DVIPER_DEP_INSTALL_DIR=$HOME/viper_deps \
  -DNVTX_DIR=/path/to/external_libraries/NVTX
make -j
```

This produces `viper.cpython-*.so` in the build directory. To use it, either:

- Copy/symlink the `.so` into your application directory, **or**
- Add the build directory to `PYTHONPATH`:
  ```bash
  export PYTHONPATH=/path/to/viper/build:$PYTHONPATH
  ```

### Verifying the Installation

```python
python -c "import viper; print('viper loaded successfully')"
```
