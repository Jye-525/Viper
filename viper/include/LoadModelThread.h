#include <thread>
#include <memory>
#include <sw/redis++/redis++.h>
#include <rapidjson/document.h>

using namespace sw::redis;
using pyCallback = std::function<void()>;
using pyCallback1 = std::function<void(int, const std::string &)>;

class CLoadModelThread {
public:
    CLoadModelThread(const std::string &redis_ip, int port, int element_num);
    ~CLoadModelThread();

    // Prevent copy and movement
    CLoadModelThread(const CLoadModelThread&) = delete;
    CLoadModelThread& operator=(const CLoadModelThread&) = delete;
    CLoadModelThread(CLoadModelThread&&) = delete;
    CLoadModelThread& operator=(CLoadModelThread&&) = delete;

    void regStartCb(const pyCallback &start_cb); 
    void regModelUpdateCb(const pyCallback1 &update_cb);

    void startThread();
    void joinThread();

protected:
    void run();
    auto subscribeChannel(const std::string &channel);

private: 
    std::thread         m_thread;
    ConnectionOptions   m_connOpts;
    pyCallback          m_pyStartCallback;
    pyCallback1         m_PyUpdateCallback;
    bool                m_bStopRunning;
    bool                m_bSkipMsg;
    int                 m_element_num;
    // bool                m_bNotifyStart;
};
