#pragma once

#include "sycl.h"

#include <sycl/sycl.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct syclPlatform_st {
    sycl::platform val;
};

struct syclDevice_st {
    sycl::device val;
};

struct syclContext_st {
    sycl::context val;
};

// asynchronous errors reported to a queue's handler, until they are taken
struct syclAsyncErrors {
    std::mutex lock;
    std::vector<std::string> messages;
};

struct syclQueue_st {
    sycl::queue val;
    std::shared_ptr<syclAsyncErrors> errors;
};

struct syclEvent_st {
    sycl::event val;
};
