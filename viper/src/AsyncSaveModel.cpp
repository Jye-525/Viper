#include "AsyncSaveModel.h"
#include "sendRecvWeights.h"
#include <sstream>
#include <iostream>
#include <ctime>
#include <locale>
#include <sched.h>

CAsyncSaveModel::CAsyncSaveModel(const std::string &redis_ip, int port, const std::string& log_path, int dst_rank, bool isGPU) {
    // std::cout << "CAsyncSaveModel::CAsyncSaveModel, redis_ip: " << redis_ip << ", port:" << port << ", log_path: " << log_path << std::endl;
    m_connOpts.host = redis_ip;
    m_connOpts.port = port;
    m_connOpts.socket_timeout = std::chrono::milliseconds(100);
    m_doneFlag = false;
    m_dstRank = dst_rank;
    m_pubsubChannel = "p0_models";
    std::string logFileName = log_path + "/save_model.log";
    m_logfile.open(logFileName, std::ofstream::out);
    m_isGPU = isGPU;
}

CAsyncSaveModel::~CAsyncSaveModel() {
    if (m_thread.joinable())
        m_thread.join();
    // close the log file
    m_logfile.close();
}

void CAsyncSaveModel::startThread() {
    m_thread = std::thread(&CAsyncSaveModel::run, this);
}

void CAsyncSaveModel::joinThread() {
    if (m_thread.joinable())
        m_thread.join();
    // std::cout << "End of CAsyncSaveModel::join_thread" << std::endl;
}

void CAsyncSaveModel::save_weights(NumpyVector& wts_vec) {
    // put the weights into a queue
    std::lock_guard<std::mutex> lock(m_queMutex);
    m_weightsQueue.push(wts_vec);
}

void CAsyncSaveModel::save_weights_gpu(TFVector& wts_vec) {
    // put the weights into a queue
    std::lock_guard<std::mutex> lock(m_queMutex);
    m_weightsQueueGPU.push(wts_vec);
}

void CAsyncSaveModel::Done() {
    // Set the done flag to true
    m_doneFlag = true;
}

void CAsyncSaveModel::run() {
    // set cpu affinity
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(4, &cpuset);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    // connect to redis
    auto redis_conn = Redis(m_connOpts);
    std::ostringstream metadata_stream;
    int ver = 1;
    std::string model_name;
    std::string model_fullPath;
    // std::string metadata_str;
    std::mutex iomutex;

    while (true) {
        if (m_isGPU) {
            // Transfer weights through GPU memory
            TFVector wts_vec;
            // check if the queue is empty; if not, pop the weights and save them; otherwise, sleep for 100ms
            m_queMutex.lock();
            if(!m_weightsQueueGPU.empty()) {
                    wts_vec = std::move(m_weightsQueueGPU.front());
                    m_weightsQueueGPU.pop();
                }
            m_queMutex.unlock();

            if (wts_vec.size() > 0) {
                save_model_(wts_vec, ver, redis_conn);
                ver++;
            }
        }
        else {
            // Transfer weights through host memory
            NumpyVector wts_vec;
            // check if the queue is empty; if not, pop the weights and save them; otherwise, sleep for 100ms
            m_queMutex.lock();
            if(!m_weightsQueue.empty()) {
                    wts_vec = std::move(m_weightsQueue.front());
                    m_weightsQueue.pop();
                }
            m_queMutex.unlock();

            if (wts_vec.size() > 0) {
                save_model_(wts_vec, ver, redis_conn);
                ver++;
            }
        }
        
        // check if the done flag is set; if so, break the loop
        if (m_doneFlag){
            // send done flag to consumer and stop the thread
            redis_conn.publish(m_pubsubChannel, "Done"); 
            break;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void CAsyncSaveModel::log_message(const std::string& msg) {
    // get system current time
    m_logfile <<"[" << get_currentTime() <<"] " << msg << "\n";
    m_logfile.flush();
}

void CAsyncSaveModel::save_model_(const NumpyVector& wts_vec, int ver, Redis &redis_conn) {
    std::ostringstream oss;
    // int ver = 1;
    std::string model_name{"simple_0_" + std::to_string(ver)};
    std::string model_fullPath{"./" + model_name + ".h5"};
    // compose the metdata string
    oss << "{\"name\": \"" << model_name << "\", \"version\": " << ver << ", \"type\": \"keras.h5\", \"file_path\": \"" << model_fullPath << "\"}";
    // publish the metadata to the channel
    redis_conn.publish(m_pubsubChannel, oss.str());
    // send the weights to consumer
    auto start = std::chrono::high_resolution_clock::now();
    send_wts(wts_vec, m_dstRank);
    auto end = std::chrono::high_resolution_clock::now();
    // compose log message string
    oss.str("");
    oss << "Save mode" << " through Host Mem cost " << (std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()) * 1e-9 <<" s"; 
    log_message(oss.str());
}

void CAsyncSaveModel::save_model_(const TFVector& wts_vec, int ver, Redis &redis_conn) {
    std::ostringstream oss;
    // int ver = 1;
    std::string model_name{"simple_0_" + std::to_string(ver)};
    std::string model_fullPath{"./" + model_name + ".h5"};
    // compose the metdata string
    oss << "{\"name\": \"" << model_name << "\", \"version\": " << ver << ", \"type\": \"keras.h5\", \"file_path\": \"" << model_fullPath << "\"}";
    // publish the metadata to the channel
    redis_conn.publish(m_pubsubChannel, oss.str());
    // send the weights to consumer
    auto start = std::chrono::high_resolution_clock::now();
    send_wts_gpu(wts_vec, m_dstRank);
    auto end = std::chrono::high_resolution_clock::now();
    // compose log message string
    oss.str("");
    oss << "Save mode" << " through GPU Mem cost " << (std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()) * 1e-9 <<" s"; 
    log_message(oss.str()); 
}