#ifndef SENDRECVWEIGHTS_H
#define SENDRECVWEIGHTS_H

#include <iostream>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/nanobind.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>

namespace nb = nanobind;
using NumpyVector = std::vector<nb::ndarray<nb::numpy, float>>;
using StrVector = std::vector<std::string>;
using TFVector = std::vector<nb::ndarray<nb::tensorflow, float>>;

void initialize(int element_nums);
void finalize();

void send_wts(const NumpyVector &wts_lst, int dst_rank);
void recv_wts(int src_rank, TFVector& original_wts_lst);

void write_wts_file(const NumpyVector &wts_lst, const StrVector &wts_names, std::string& file_name);
void read_wts_file(std::string& file_name, const StrVector &wts_names, TFVector &original_wts_lst);


void send_wts_gpu(const TFVector &wts_lst, int dst_rank);
void recv_wts_gpu(int src_rank, TFVector& original_wts_lst);

// util functions
// time format: 2021-03-31 16:00:00.000000
std::string get_currentTime();
#endif