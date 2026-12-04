#pragma once
#include "data_store.h"
#include "remote_query.h"

namespace caliper_host {
// The service lane keeps one connection per instrument on the app's store.
// It creates the connection on first use and closes it when the lane exits.
class DataStore::RemoteSession {
public:
    RemoteSession(DataStore& store, RemoteQueryCancellation& cancellation);
    ~RemoteSession();

    bool query(const std::string& sql, const RemoteArrowConsumer& consume);
    bool register_dataset(const std::string& name, const std::string& uri);
    bool open_dataset(const std::string& name, const RemoteArrowConsumer& consume);

private:
    bool connect();  // The caller holds the store mutex.

    struct Impl;
    DataStore& store_;
    RemoteQueryCancellation& cancellation_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_host
