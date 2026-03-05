#include <nanobind/nanobind.h>
#include <iostream>
#include <chrono>
#include <string>
#include "ModelThread.h"
#include "sendRecvWeights.h"

namespace nb = nanobind;

CModelThread::CModelThread(int rank, int element_num) {
    m_element_num = element_num;  
    // std::cout << "[" << get_currentTime() << "] - CLoadModelThread constructor" << std::endl;
}

CModelThread::~CModelThread() { 
    if (m_thread.joinable())
        m_thread.join();
    // finialize
    if (m_element_num > 0) {
        finalize();
    }
    // std::cout << "[" << get_currentTime() << "] - CModelThread destructor" << std::endl;
}

void CModelThread::regModelUpdateCb(const pyCallback1 &update_cb) {
    // std::cout << "CModelThread regModelUpdateCb function" << std::endl;
    m_PyUpdateCallback = update_cb;
}

void CModelThread::startThread() {
    // std::cout << "CModelThread thread start running" << std::endl;
    m_thread = std::thread(&CModelThread::run, this);
}

void CModelThread::joinThread() {
    // std::cout << "Calling CModelThread::join_thread" << std::endl;
    if (m_thread.joinable())
        m_thread.join();
    std::cout << "End of CModelThread::join_thread" << std::endl;
}

void CModelThread::run() {
    // Initialize the global variables for receiving weights
    if (m_element_num > 0) {
        initialize(m_element_num);
    }
    
    int i = 1;
    while (i <= 5) {
        nb::gil_scoped_acquire acquire;
        this->m_PyUpdateCallback(i, "test");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        i += 1;
    } 
}