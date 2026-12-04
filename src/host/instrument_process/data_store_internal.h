#pragma once
#include "../data_store.h"
#include <duckdb.hpp>
#include <mutex>

namespace caliper_host {
struct DataStore::Impl {
    std::unique_ptr<duckdb::DuckDB>     db;
    std::unique_ptr<duckdb::Connection> con;
    std::mutex mu;
    bool opened = false;
};

namespace data_store_detail {
extern thread_local std::string t_last_error;
void set_error(const std::string& message);
bool is_identifier(const std::string& name);
std::string dataset_registration_sql(const std::string& name, const std::string& uri,
                                     bool temporary = false);
}
}  // namespace caliper_host
