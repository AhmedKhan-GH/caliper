#pragma once

#include "service_proxy.h"
#include <map>
#include <list>

namespace caliper_host {
class JobSystem;
}

namespace caliper_surface::service {

class RemoteJobs {
public:
    RemoteJobs();
    ~RemoteJobs();

    Message job_update(const Message& request);

private:
    caliper_host::JobSystem& jobs_;
    std::map<uint64_t, uint64_t> active_;  // child ID to app ID
    uint64_t newest_ = 0;
};

// One publisher belongs to the child's status worker.
class JobPublisher {
public:
    void publish(bool flush);
private:
    std::list<uint64_t> running;
    uint64_t newest = 0;
    bool announce = true;
};

} // namespace caliper_surface::service
