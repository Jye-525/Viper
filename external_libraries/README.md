# External Libraries for Viper

Viper depends on the following third-party libraries. Download each source archive,
place it in this directory, and build/install them to a common install prefix
(e.g. `$HOME/viper_deps`).

## Required Libraries

| Library | Version | Source URL |
|---|---|---|
| hiredis | 1.1.0 | https://github.com/redis/hiredis/archive/refs/tags/v1.1.0.tar.gz |
| redis-plus-plus | 1.3.8 | https://github.com/sewenew/redis-plus-plus/archive/refs/tags/1.3.8.tar.gz |
| rapidjson | 1.1.0 | https://github.com/Tencent/rapidjson/archive/refs/tags/v1.1.0.tar.gz |
| NVTX | latest | https://github.com/NVIDIA/NVTX (clone the repo) |
| HDF5 | 1.12.1 | https://github.com/HDFGroup/hdf5/archive/refs/tags/hdf5-1_12_1.tar.gz |
| LowFive | latest | https://github.com/diatomic/LowFive (clone the repo) |

## Directory Structure

After downloading and extracting, this directory should look like:

```
external_libraries/
├── README.md
├── hiredis-1.1.0/
├── redis-plus-plus-1.3.8/
├── rapidjson-1.1.0/
├── NVTX/
├── hdf5-1_12_1/
└── LowFive/
```

## Build Instructions

Set a common install prefix:

```bash
export INSTALL_PREFIX=$HOME/viper_deps
mkdir -p $INSTALL_PREFIX
```

### 1. hiredis

```bash
cd external_libraries/hiredis-1.1.0
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX
make -j && make install
```

### 2. redis-plus-plus

Requires hiredis to be installed first.

```bash
cd external_libraries/redis-plus-plus-1.3.8
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX \
         -DCMAKE_PREFIX_PATH=$INSTALL_PREFIX
make -j && make install
```

### 3. rapidjson

Header-only library — just install headers.

```bash
cd external_libraries/rapidjson-1.1.0
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX \
         -DRAPIDJSON_BUILD_DOC=OFF \
         -DRAPIDJSON_BUILD_EXAMPLES=OFF \
         -DRAPIDJSON_BUILD_TESTS=OFF
make install
```

### 4. NVTX

Header-only. No build required — just point `NVTX_DIR` to the `NVTX/` directory
when building Viper.

### 5. HDF5

```bash
cd external_libraries/hdf5-1_12_1
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX \
         -DHDF5_BUILD_CPP_LIB=OFF \
         -DBUILD_TESTING=OFF
make -j && make install
```

### 6. LowFive

LowFive is an HDF5 VOL (Virtual Object Layer) plugin for in situ data transport.
It allows producer-consumer workflows to communicate via in-memory data and MPI
message passing, using the HDF5 API. It requires MPI, HDF5, and Python (with
pybind11 for Python bindings, mpi4py for MPI-aware Python support).

LowFive bundles its own dependencies (diy, fmt, spdlog, pybind11) under `ext/`.

```bash
cd external_libraries/LowFive
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX \
         -DCMAKE_PREFIX_PATH=$INSTALL_PREFIX \
         -Dwrapped_mpi=ON \
         -Dlowfive_python=ON
make -j && make install
```

**CMake options:**

| Option | Default | Description |
|---|---|---|
| `wrapped_mpi` | OFF | Set ON when using MPI compiler wrappers (e.g. `mpicxx`) so CMake skips `find_package(MPI)` |
| `lowfive_python` | ON | Build Python bindings (requires pybind11, bundled in `ext/`) |
| `lowfive_backward` | ON | Include backward-cpp for debug stack traces |
| `lowfive_caliper` | OFF | Enable Caliper profiling |

**Runtime setup (for lowfive-mem transfer mode):**

Source the VOL plugin script before running:

```bash
source scripts/lowfive-vol-plugin.sh
```

This sets `HDF5_VOL_CONNECTOR` and `HDF5_PLUGIN_PATH` to load LowFive as an
HDF5 VOL plugin. By default it points to `$INSTALL_PREFIX/lib`
(i.e. `$HOME/viper_deps/lib`). Override `INSTALL_PREFIX` or `HDF5_PLUGIN_PATH`
if you installed LowFive elsewhere.

Also ensure the Python bindings are importable:

```bash
export PYTHONPATH=$PYTHONPATH:external_libraries/LowFive/build/bindings/python
```

## Building Viper

Once all dependencies are installed:

```bash
cd Viper
mkdir build && cd build
cmake .. \
  -DVIPER_DEP_INSTALL_DIR=$INSTALL_PREFIX \
  -DNVTX_DIR=/path/to/external_libraries/NVTX
make -j
```
