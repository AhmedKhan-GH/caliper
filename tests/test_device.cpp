#include <doctest/doctest.h>
#include "device_query.h"
#include "renderer/cuda_driver.h"
using namespace caliper_host;

TEST_CASE("device: detection is stable and sane on this machine") {
    const DeviceInfo& a = device_info();
    const DeviceInfo& b = device_info();
    CHECK(&a == &b);                       // detect-once, cached
#ifdef __APPLE__
    // This repo's suite runs on Apple Silicon (environment-dependent by
    // design — the host's job is to detect THIS machine).
    CHECK(a.kind == CALIPER_DEV_METAL);
    CHECK_FALSE(a.name.empty());
    CHECK(a.free_memory_hint > 0);
#else
    // Non-Apple: CUDA when an NVIDIA driver is present (Phase 4 detection via
    // the runtime-loaded driver API), CPU otherwise. Both are sane here.
    CHECK((a.kind == CALIPER_DEV_CPU || a.kind == CALIPER_DEV_CUDA));
    if (a.kind == CALIPER_DEV_CUDA) CHECK_FALSE(a.name.empty());
#endif
    CHECK(a.index == 0);
}

TEST_CASE("device: selected CUDA ordinal has independent ATS and shared memory attributes") {
    using namespace cudadrv;
    DeviceQueryApi driver;
    driver.get = [](CUdevice* device, int ordinal) {
        if (ordinal < 0 || ordinal > 3) return 1;
        *device = 10 + ordinal;
        return CUDA_SUCCESS;
    };
    driver.attribute = [](int* value, int attribute, CUdevice device) {
        switch (attribute) {
            case 18: *value = device == 10 || device == 12; break;
            case 88: *value = device != 12; break;
            case 100:
                *value = 1;
                if (device == 13) return 1;
                break;
            default: return 1;
        }
        return CUDA_SUCCESS;
    };
    driver.total = [](std::size_t* bytes, CUdevice device) {
        *bytes = 1024 * (device - 9);
        return CUDA_SUCCESS;
    };

    const auto integrated_ats = query_device(0, driver);
    CHECK(integrated_ats.ats_access);
    CHECK(integrated_ats.shared_physical_memory);
    CHECK(integrated_ats.total_bytes == 1024);

    const auto discrete_ats = query_device(1, driver);
    CHECK(discrete_ats.ats_access);
    CHECK_FALSE(discrete_ats.shared_physical_memory);
    CHECK(discrete_ats.total_bytes == 2048);

    const auto integrated = query_device(2, driver);
    CHECK_FALSE(integrated.ats_access);
    CHECK(integrated.shared_physical_memory);
    CHECK_FALSE(query_device(3, driver).ats_access);
    CHECK_FALSE(query_device(-1, driver).found);
    CHECK_FALSE(query_device(4, driver).found);

    driver.attribute = nullptr;
    const auto missing_attribute_symbol = query_device(0, driver);
    CHECK_FALSE(missing_attribute_symbol.ats_access);
    CHECK_FALSE(missing_attribute_symbol.shared_physical_memory);
    CHECK(missing_attribute_symbol.total_bytes == 1024);
    CHECK_FALSE(query_device(0, {}).found);
}
