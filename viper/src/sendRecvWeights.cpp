#include "sendRecvWeights.h"
#include <chrono>
#include <iostream>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <nvtx3/nvtx3.hpp>
#include "hdf5.h"
#include <thread>

// global variables
cudaStream_t stream;
float *buffer = nullptr;

void initialize(int element_nums) {
    NVTX3_FUNC_RANGE();  // Range around the whole function
    // allocate cuda stream
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    // allocate pinned memory
    cudaError_t result = cudaMallocHost((void **)&buffer, sizeof(float) * element_nums);
}

void finalize() {
    NVTX3_FUNC_RANGE();  // Range around the whole function
    // free pinned memory
    if (buffer != nullptr) {
        cudaFreeHost(buffer);
    }    
    // destroy cuda stream
    cudaStreamDestroy(stream);
}

void send_wts(const NumpyVector &wts_lst, int dst_rank) {
    // Each eights needs to call an MPI_Send.
    // Consider to use one MPI interface to send all weights at once.
    // auto start = std::chrono::high_resolution_clock::now();  
    size_t ft_size  = sizeof(float);
    size_t element_nums = 0;
    for(const nb::ndarray<nb::numpy, float>& wts: wts_lst) {
        // auto s1 = std::chrono::high_resolution_clock::now();
        element_nums = wts.size();
        // std::cout << "Bytes need to send: " << (ft_size * element_nums) << std::endl;
        // only send weights data, assume that the model structure is same in producer and consumer
        MPI_Send(wts.data(), element_nums, MPI_FLOAT, dst_rank, 0, MPI_COMM_WORLD);
        // auto e1 = std::chrono::high_resolution_clock::now();
        // std::cout << "Send " << element_nums << " data cost " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(e1 - s1).count()) * 1e-9) << std::endl;
    }
    // auto end = std::chrono::high_resolution_clock::now();
    // std::string currentTimeString = get_currentTime(); 
    // std::cout << "[" << currentTimeString <<"] Send data time: " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()) * 1e-9) << " s" << std::endl; 
}

void recv_wts(int src_rank, TFVector& original_wts_lst) { 
    NVTX3_FUNC_RANGE();  // Range around the whole function
    // auto start = std::chrono::high_resolution_clock::now();
    // // create only one stream, 
    // // 1. if create stream in each iteration, the stream will be destroyed after each iteration
    // cudaStream_t stream;
    // cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    // auto end = std::chrono::high_resolution_clock::now();

    size_t offset = 0;
    size_t elem_nums = 0;
    int layer_idx = 0;
    for(nb::ndarray<nb::tensorflow, float>& wts : original_wts_lst) {
        // auto s1 = std::chrono::high_resolution_clock::now();
        // get elements numbers
        elem_nums = wts.size();
        // std::cout << "layer: " << layer_idx << ", element nums: " << elem_nums << std::endl;
        // Allocate a buffer to hold the incoming data
        // allocatre memory once, and reuse it
        // float *buffer = (float *)malloc(elem_nums * sizeof(float));
        // receive data from producer
        // measure MPI_recv time
        {
            nvtx3::scoped_range loop{"mpi_recv"};  // Range for iteration
            MPI_Recv(buffer, elem_nums, MPI_FLOAT, src_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } 
        
        // auto s2 = std::chrono::high_resolution_clock::now();
        
        if(wts.device_type() == nb::device::cpu::value) {
            std::memcpy(wts.data(), buffer, sizeof(float) * elem_nums);
        } else if (wts.device_type() == nb::device::cuda::value) {
            nvtx3::scoped_range loop{"cudamemcpyAsync"};  // Range for iteration 
            // copy data to gpu
            cudaMemcpyAsync(wts.data(), buffer, sizeof(float) * elem_nums, cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream); 
        }
        // free buffer
        // free(buffer);
        layer_idx++;
        // auto e1 = std::chrono::high_resolution_clock::now();
        // std::cout << "Recv " << elem_nums << " data cost " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(s2 - s1).count()) * 1e-9) << std::endl;
        // std::cout << "Copy " << elem_nums << " data cost " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(e1 - s2).count()) * 1e-9) << std::endl; 
    }
    // destroy stream
    // cudaStreamDestroy(stream);
}

void write_wts_file(const NumpyVector &wts_lst, const StrVector &wts_names, std::string& file_name) {
    //  create a hdf5 file
    hid_t file = H5Fcreate(file_name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    hid_t grp;
    herr_t status;
    size_t ft_size  = sizeof(float);
    size_t element_nums = 0;
    int idx = 0;
    for(const nb::ndarray<nb::numpy, float>& wts: wts_lst) {
        // create dataspace
        hid_t dataspace = H5Screate_simple(wts.ndim(), (const hsize_t*)wts.shape_ptr(), NULL);
        // create dataset
        std::string str_datasetName = "weights:" + std::to_string(idx);
        // std::cout << "write weights name: " << str_datasetName << std::endl;
        hid_t dataset = H5Dcreate2(file, str_datasetName.c_str(), H5T_IEEE_F32LE, dataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        // write dataset to file
        status = H5Dwrite(dataset, H5T_IEEE_F32LE, H5S_ALL, H5S_ALL, H5P_DEFAULT, wts.data());
        // close dataset
        H5Sclose(dataspace);
        H5Dclose(dataset);
        idx++;
    }
    H5Fflush(file, H5F_SCOPE_GLOBAL); 
    // close file
    H5Fclose(file);
}

void read_wts_file(std::string& file_name, const StrVector &wts_names, TFVector &original_wts_lst) {
    NVTX3_FUNC_RANGE();  // Range around the whole function
    bool is_release = false;
    if (buffer == nullptr)
    {
        auto max_elems_nums = 0;
        for(nb::ndarray<nb::tensorflow, float>& wts : original_wts_lst) {
            if (wts.size() > max_elems_nums) {
                max_elems_nums = wts.size();
            }
        }
        initialize(max_elems_nums);
        is_release = true;
    }
    
    herr_t status;
    // open hdf5 file
    hid_t file = H5Fopen(file_name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    // cudaStream_t stream;
    // cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    size_t offset = 0;
    size_t elem_nums = 0;
    int idx = 0;
    for(nb::ndarray<nb::tensorflow, float>& wts : original_wts_lst) {
        // get elements numbers
        elem_nums = wts.size();
        // // Allocate a buffer to hold the incoming data
        // float *buffer = (float *)malloc(elem_nums * sizeof(float));
        std::string str_datasetName = "weights:" + std::to_string(idx);
        // std::cout << "read weights name: " << str_datasetName << std::endl;
        // open an existing dataset
        hid_t dataset = H5Dopen2(file, str_datasetName.c_str(), H5P_DEFAULT);
        {
            nvtx3::scoped_range loop{"read_dataset"};  // Range for iteration
            status = H5Dread(dataset, H5T_IEEE_F32LE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer);
        } 
        
        if(wts.device_type() == nb::device::cpu::value) {
            std::memcpy(wts.data(), buffer, sizeof(float) * elem_nums);
        } else if (wts.device_type() == nb::device::cuda::value) {
            nvtx3::scoped_range loop{"cudamemcpyAsync"};  // Range for iteration
            // copy data to gpu
            cudaMemcpyAsync(wts.data(), buffer, sizeof(float) * elem_nums, cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
        }
        H5Dclose(dataset);
        // // free buffer
        // free(buffer);
        idx++;
    }
    // // destroy stream
    // cudaStreamDestroy(stream);
    if (is_release) {
        finalize();
    }
    // close file
    H5Fclose(file);
}

// interface for transferring data from GPU to GPU
void send_wts_gpu(const TFVector &wts_lst, int dst_rank) {
    size_t element_nums = 0;
    for(const nb::ndarray<nb::tensorflow, float>& wts : wts_lst) {
        // auto s1 = std::chrono::high_resolution_clock::now();
        element_nums = wts.size();
        // std::cout << "element_nums send on producer side--GPU: " << element_nums << std::endl;
        MPI_Send(wts.data(), element_nums, MPI_FLOAT, dst_rank, 0, MPI_COMM_WORLD);
        // auto e1 = std::chrono::high_resolution_clock::now();
        // std::cout << "Send " << element_nums << " data cost " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(e1 - s1).count()) * 1e-9) << std::endl;
    } 
}

void recv_wts_gpu(int src_rank, TFVector& original_wts_lst) {
    NVTX3_FUNC_RANGE();  // Range around the whole function
    size_t element_nums = 0;
    for(nb::ndarray<nb::tensorflow, float>& wts1 : original_wts_lst) {
        nvtx3::scoped_range loop{"mpi_recv_gpu"};  // Range for iteration
        // auto s1 = std::chrono::high_resolution_clock::now(); 
        element_nums = wts1.size();
        // std::cout << "nums need to receive----GPU: " << element_nums << std::endl; 
        MPI_Recv(wts1.data(), element_nums, MPI_FLOAT, src_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // auto e1 = std::chrono::high_resolution_clock::now();
        // std::cout << "Recv " << element_nums << " data cost " << ((std::chrono::duration_cast<std::chrono::nanoseconds>(e1 - s1).count()) * 1e-9) << std::endl;
    }  
}

// util functions
std::string get_currentTime() {
    // Get current time as a time_point object
    auto now = std::chrono::system_clock::now();
    // Convert to time_t for use with ctime
    std::time_t t = std::chrono::system_clock::to_time_t(now); 
    // Convert to tm for easy formatting
    std::tm* tm = std::localtime(&t);
    // Construct a string stream for output
    std::ostringstream oss;
    // Write the time into the string stream with the desired format
    oss << std::put_time(tm, "%Y-%m-%d %H:%M:%S");
    // To get the current microseconds
    auto microsec = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()) % 1000000;
    // Append the microseconds to the end of the string
    oss << '.' << std::setw(6) << std::setfill('0') << microsec.count();
    // Return the resulting string
    return oss.str();
}
