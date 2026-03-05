#include <thread>
#include <memory>
#include <sw/redis++/redis++.h>
#include <rapidjson/document.h>

using namespace sw::redis;
using pyCallback = std::function<void()>;
using pyCallback1 = std::function<void(int, const std::string &)>;

class CModelThread {
public:
    CModelThread(int rank, int element_num);
    ~CModelThread();

    // Prevent copy and movement
    CModelThread(const CModelThread&) = delete;
    CModelThread& operator=(const CModelThread&) = delete;
    CModelThread(CModelThread&&) = delete;
    CModelThread& operator=(CModelThread&&) = delete;

    void regModelUpdateCb(const pyCallback1 &update_cb);

    void startThread();
    void joinThread();

protected:
    void run();

private: 
    std::thread         m_thread;
    pyCallback1         m_PyUpdateCallback; 
    int                 m_element_num;
    // bool                m_bNotifyStart;
};