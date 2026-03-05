#include <nanobind/nanobind.h>
#include <iostream>
#include <chrono>
#include <string>
#include "LoadModelThread.h"
#include "sendRecvWeights.h"

namespace nb = nanobind;

CLoadModelThread::CLoadModelThread(const std::string &redis_ip, int port, int element_num) {
    m_connOpts.host = redis_ip;
    m_connOpts.port = port;
    m_connOpts.socket_timeout = std::chrono::milliseconds(100);
    m_bStopRunning = false;
    m_bSkipMsg = false;
    m_element_num = element_num;  
    // std::cout << "[" << get_currentTime() << "] - CLoadModelThread constructor" << std::endl;
}

CLoadModelThread::~CLoadModelThread() { 
    if (m_thread.joinable())
        m_thread.join();
    // finialize
    if (m_element_num > 0) {
        finalize();
    }
    // std::cout << "[" << get_currentTime() << "] - CLoadModelThread destructor" << std::endl;
}

void CLoadModelThread::regStartCb(const pyCallback &start_cb) {
    // std::cout << "CLoadModelThread regStartCb function" << std::endl;
    m_pyStartCallback = start_cb;
}

void CLoadModelThread::regModelUpdateCb(const pyCallback1 &update_cb) {
    // std::cout << "CLoadModelThread regModelUpdateCb function" << std::endl;
    m_PyUpdateCallback = update_cb;
}

void CLoadModelThread::startThread() {
    // std::cout << "CLoadModelThread thread start running" << std::endl;
    m_thread = std::thread(&CLoadModelThread::run, this);
}

void CLoadModelThread::joinThread() {
    // std::cout << "Calling CLoadModelThread::join_thread" << std::endl;
    if (m_thread.joinable())
        m_thread.join();
    std::cout << "End of CLoadModelThread::join_thread" << std::endl;
}

auto CLoadModelThread::subscribeChannel(const std::string &channel) {
    // Connect to Redis server and create subscriber object.
    auto redis_conn = Redis(m_connOpts);
    auto sub = redis_conn.subscriber();
    // set redis callback functions
    sub.on_meta([this](Subscriber::MsgType type, OptionalString channel, long long num) {
        if (type == Subscriber::MsgType::SUBSCRIBE)
            this->m_bSkipMsg = true;
        else if (type == Subscriber::MsgType::UNSUBSCRIBE)
            this->m_bSkipMsg = true;
    }); 

    sub.on_message([this](std::string channel, std::string msg) {
        // Process message of MESSAGE type.
        // std::cout << "Received on channel " << channel << ": " << msg << std::endl;
        if (msg == "Done") {
            this->m_bStopRunning = true;
            // std::cout << "Set m_bStopRunning flag to " << (this->m_bStopRunning) << std::endl;
        }
        else if(msg == "Start") {
            // this->m_bNotifyStart = true;
            this->m_bSkipMsg = true;
            // std::cout << "Received start message from python side" << std::endl;
            // notify python side to start performing inference
            nb::gil_scoped_acquire acquire;
            this->m_pyStartCallback();
        }
        else {
            // std::cout << "******The GIL state is " << PyGILState_Check() << " before calling python callback" <<std::endl;
            // receive model updates message. The msg is a json string, so parse the message
            rapidjson::Document document;
            document.Parse(msg.c_str());

            // extract model version and model file path
            int model_ver = document["version"].GetInt();
            std::string model_path = document["file_path"].GetString();
            // std::cout << "Received model version " << model_ver << " and model path " << model_path << std::endl;

            nb::gil_scoped_acquire acquire;
            this->m_PyUpdateCallback(model_ver, model_path);
        }
    });

    // Subscribe to channels.
    sub.subscribe(channel);
    return sub;
}

void CLoadModelThread::run() {
    // Initialize the global variables for receiving weights
    if (m_element_num > 0) {
        initialize(m_element_num);
    }
    
    auto sub = subscribeChannel("p0_models");
    while (true) {
        try {
            sub.consume(); // consume message
            if (m_bStopRunning) break;
            if (m_bSkipMsg) {
                m_bSkipMsg = false;
                continue;
            }
            // sleep for 1 ms
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } catch (const Error &err) {
            // do nothing
        }
    } 
}