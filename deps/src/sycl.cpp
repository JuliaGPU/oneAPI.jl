#include "sycl.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

// https://github.com/intel/llvm/blob/sycl/sycl/include/sycl/ext/oneapi/backend/level_zero.hpp

extern "C" int syclPlatformCreate(syclPlatform_t *obj,
                                  ze_driver_handle_t driver) {
    auto sycl_platform =
        sycl::make_platform<sycl::backend::ext_oneapi_level_zero>(driver);
    *obj = new syclPlatform_st({sycl_platform});
    return 0;
}

extern "C" int syclPlatformDestroy(syclPlatform_t obj) {
    delete obj;
    return 0;
}

extern "C" int syclDeviceCreate(syclDevice_t *obj, syclPlatform_t platform,
                                ze_device_handle_t device) {
    auto sycl_device =
        sycl::make_device<sycl::backend::ext_oneapi_level_zero>(device);
    *obj = new syclDevice_st({sycl_device});
    return 0;
}

extern "C" int syclDeviceDestroy(syclDevice_t obj) {
    delete obj;
    return 0;
}

extern "C" int syclContextCreate(syclContext_t *obj, syclDevice_t *devices,
                                 size_t ndevices, ze_context_handle_t context,
                                 int keep_ownership) {
    std::vector<sycl::device> sycl_devices(ndevices);
    for (size_t i = 0; i < ndevices; i++)
        sycl_devices[i] = devices[i]->val;
    auto sycl_ownership =
        keep_ownership ? sycl::ext::oneapi::level_zero::ownership::keep
                       : sycl::ext::oneapi::level_zero::ownership::transfer;
    sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::context>
        sycl_context_input = {context, sycl_devices, sycl_ownership};

    auto sycl_context =
        sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
            sycl_context_input);
    *obj = new syclContext_st({sycl_context});
    return 0;
}

extern "C" int syclContextDestroy(syclContext_t obj) {
    delete obj;
    return 0;
}

extern "C" int syclQueueCreate(syclQueue_t *obj, syclContext_t context,
                               syclDevice_t device,
                               ze_command_list_handle_t list,
                               int keep_ownership) {
    auto sycl_ownership =
        keep_ownership ? sycl::ext::oneapi::level_zero::ownership::keep
                       : sycl::ext::oneapi::level_zero::ownership::transfer;
    // oneMKL calls are submitted without dependencies, so they must execute in order.
    // `list` must be an in-order immediate command list: SYCL's v2 Level Zero adapter,
    // the default on Xe2 and newer GPUs, can't wrap anything else
    auto sycl_queue_input =
        sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero,
                              sycl::queue>{list, device->val, sycl_ownership,
                                           {sycl::property::queue::in_order()}};

    // the wrappers don't wait for the queue, so record asynchronous errors for
    // syclQueueWait and syclQueueCheck to report, instead of having the default
    // handler terminate the process
    auto errors = std::make_shared<syclAsyncErrors>();
    auto handler = [errors](sycl::exception_list exceptions) {
        std::lock_guard<std::mutex> guard(errors->lock);
        for (auto &e : exceptions) {
            try {
                std::rethrow_exception(e);
            } catch (const std::exception &ex) {
                errors->messages.push_back(ex.what());
            } catch (...) {
                errors->messages.push_back("unknown exception");
            }
        }
    };

    auto sycl_queue = sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
        sycl_queue_input, context->val, handler);
    *obj = new syclQueue_st({sycl_queue, errors});
    return 0;
}

extern "C" int syclQueueDestroy(syclQueue_t obj) {
    delete obj;
    return 0;
}

static int pending_errors(syclQueue_t obj) {
    std::lock_guard<std::mutex> guard(obj->errors->lock);
    return obj->errors->messages.size();
}

// wait for all work on the queue, returning the number of asynchronous errors that
// have not been taken yet
extern "C" int syclQueueWait(syclQueue_t obj) {
    try {
        obj->val.wait();
        obj->val.throw_asynchronous();
    } catch (const std::exception &e) {
        std::lock_guard<std::mutex> guard(obj->errors->lock);
        obj->errors->messages.push_back(e.what());
    }
    return pending_errors(obj);
}

// like syclQueueWait, but without waiting
extern "C" int syclQueueCheck(syclQueue_t obj) {
    try {
        obj->val.throw_asynchronous();
    } catch (const std::exception &e) {
        std::lock_guard<std::mutex> guard(obj->errors->lock);
        obj->errors->messages.push_back(e.what());
    }
    return pending_errors(obj);
}

// take the oldest asynchronous error, copying its message into `buf` (truncated and
// NUL-terminated); returns the length of the full message, or -1 without errors
extern "C" int64_t syclQueueTakeError(syclQueue_t obj, char *buf, size_t len) {
    std::lock_guard<std::mutex> guard(obj->errors->lock);
    auto &messages = obj->errors->messages;
    if (messages.empty())
        return -1;
    std::string message = messages.front();
    messages.erase(messages.begin());
    if (len > 0) {
        size_t n = std::min(len - 1, message.size());
        message.copy(buf, n);
        buf[n] = '\0';
    }
    return message.size();
}

extern "C" int syclEventCreate(syclEvent_t *obj, syclContext_t context,
                               ze_event_handle_t event, int keep_ownership) {
    auto sycl_ownership =
        keep_ownership ? sycl::ext::oneapi::level_zero::ownership::keep
                       : sycl::ext::oneapi::level_zero::ownership::transfer;
    auto sycl_event_input =
        sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero,
                              sycl::event>{event, sycl_ownership};

    auto sycl_event = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
        sycl_event_input, context->val);
    *obj = new syclEvent_st({sycl_event});
    return 0;
}

extern "C" int syclEventDestroy(syclEvent_t obj) {
   delete obj;
   return 0;
}
