
#ifndef ASYNC_SAVE_MODEL_H
#define ASYNC_SAVE_MODEL_H

#include <fstream>
#include <string>
#include <thread>
#include <mutex>
#include <chrono>
#include <queue>
#include <unistd.h>
#include <sw/redis++/redis++.h>
#include <nanobind/stl/vector.h>
#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>

namespace nb = nanobind;
using namespace sw::redis;
using NumpyVector = std::vector<nb::ndarray<nb::numpy, float>>;
using TFVector = std::vector<nb::ndarray<nb::tensorflow, float>>;

class CAsyncSaveModel {
public:
    CAsyncSaveModel(const std::string &redis_ip, int port, const std::string& log_path, int dst_rank, bool isGPU);
    ~CAsyncSaveModel();

    // Prevent copy and movement
    CAsyncSaveModel(const CAsyncSaveModel&) = delete;
    CAsyncSaveModel& operator=(const CAsyncSaveModel&) = delete;
    CAsyncSaveModel(CAsyncSaveModel&&) = delete;
    CAsyncSaveModel& operator=(CAsyncSaveModel&&) = delete;

    void startThread();
    void joinThread();

    void save_weights(NumpyVector& wts_vec);
    void save_weights_gpu(TFVector& wts_vec);

    void Done();

private:
    void run();
    void log_message(const std::string& msg);
    void save_model_(const NumpyVector& wts_vec, int ver, Redis &redis_conn);
    void save_model_(const TFVector& wts_vec, int ver, Redis &redis_conn);

private:
    std::thread m_thread;
    ConnectionOptions   m_connOpts;
    // a instance of std::mutex to protect weights queue
    std::mutex m_queMutex;
    std::queue<NumpyVector> m_weightsQueue;
    std::queue<TFVector> m_weightsQueueGPU;
    bool m_doneFlag;
    std::ofstream m_logfile;
    int m_dstRank;
    std::string m_pubsubChannel;
    bool m_isGPU; 
};
#endif