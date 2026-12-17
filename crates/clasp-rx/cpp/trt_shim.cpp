#include "trt_shim.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <memory>
#include <new>

namespace {

class BorrowPhyLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[BorrowPHY/TRT] %s\n", msg);
        }
    }
};

BorrowPhyLogger& global_logger() noexcept {
    static BorrowPhyLogger logger;
    return logger;
}

uint8_t map_dtype(nvinfer1::DataType dt) noexcept {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT: return TRT_DTYPE_F32;
        case nvinfer1::DataType::kHALF:  return TRT_DTYPE_F16;
        case nvinfer1::DataType::kINT8:  return TRT_DTYPE_INT8;
        default:                         return TRT_DTYPE_UNKNOWN;
    }
}

} // namespace

struct TrtEngineHandle {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
};

struct TrtContextHandle {
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};

extern "C" {

int32_t trt_engine_deserialize(
    const void* plan_data,
    size_t plan_size,
    TrtEngineHandle** out_engine
) {
    try {
        if (!plan_data || plan_size == 0 || !out_engine) {
            return -1;
        }
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(global_logger()));
        if (!runtime) {
            return -2;
        }
        std::unique_ptr<nvinfer1::ICudaEngine> engine(
            runtime->deserializeCudaEngine(plan_data, plan_size)
        );
        if (!engine) {
            return -3;
        }
        auto* handle = new (std::nothrow) TrtEngineHandle{
            std::move(runtime),
            std::move(engine),
        };
        if (!handle) {
            return -4;
        }
        *out_engine = handle;
        return 0;
    } catch (...) {
        return -99;
    }
}

void trt_engine_destroy(TrtEngineHandle* engine) {
    try {
        delete engine;
    } catch (...) {
        // Never allow C++ exceptions to unwind across extern "C".
    }
}

int32_t trt_engine_get_tensor_info(
    const TrtEngineHandle* engine,
    const char* tensor_name,
    TrtTensorInfo* out_info
) {
    try {
        if (!engine || !engine->engine || !tensor_name || !out_info) {
            return -1;
        }
        const auto mode = engine->engine->getTensorIOMode(tensor_name);
        if (mode == nvinfer1::TensorIOMode::kNONE) {
            return -2;
        }
        const auto dims = engine->engine->getTensorShape(tensor_name);
        if (dims.nbDims < 0 || dims.nbDims > 8) {
            return -3;
        }
        out_info->nb_dims = dims.nbDims;
        for (int32_t i = 0; i < dims.nbDims; ++i) {
            out_info->dims[i] = dims.d[i];
        }
        for (int32_t i = dims.nbDims; i < 8; ++i) {
            out_info->dims[i] = 0;
        }
        out_info->dtype = map_dtype(engine->engine->getTensorDataType(tensor_name));
        out_info->is_input = (mode == nvinfer1::TensorIOMode::kINPUT) ? 1 : 0;
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t trt_context_create(
    const TrtEngineHandle* engine,
    TrtContextHandle** out_ctx
) {
    try {
        if (!engine || !engine->engine || !out_ctx) {
            return -1;
        }
        std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->engine->createExecutionContext());
        if (!ctx) {
            return -2;
        }
        auto* handle = new (std::nothrow) TrtContextHandle{std::move(ctx)};
        if (!handle) {
            return -3;
        }
        *out_ctx = handle;
        return 0;
    } catch (...) {
        return -99;
    }
}

void trt_context_destroy(TrtContextHandle* ctx) {
    try {
        delete ctx;
    } catch (...) {
        // Never allow C++ exceptions to unwind across extern "C".
    }
}

int32_t trt_context_set_optimization_profile(
    TrtContextHandle* ctx,
    int32_t profile_index,
    void* cuda_stream
) {
    try {
        if (!ctx || !ctx->context || profile_index < 0) {
            return -1;
        }
        auto stream = static_cast<cudaStream_t>(cuda_stream);
        if (!ctx->context->setOptimizationProfileAsync(profile_index, stream)) {
            return -2;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t trt_context_set_input_shape(
    TrtContextHandle* ctx,
    const char* iq_tensor_name,
    int32_t nb_dims,
    const int64_t* dims
) {
    try {
        if (!ctx || !ctx->context || !iq_tensor_name || !dims || nb_dims <= 0 || nb_dims > 8) {
            return -1;
        }
        nvinfer1::Dims trt_dims{};
        trt_dims.nbDims = nb_dims;
        for (int32_t i = 0; i < nb_dims; ++i) {
            if (dims[i] <= 0) {
                return -2;
            }
            trt_dims.d[i] = dims[i];
        }
        if (!ctx->context->setInputShape(iq_tensor_name, trt_dims)) {
            return -3;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t trt_context_enqueue_v3(
    TrtContextHandle* ctx,
    const char* iq_tensor_name,
    const void* iq_device_ptr,
    const char* llr_tensor_name,
    void* llr_device_ptr,
    void* cuda_stream
) {
    try {
        if (!ctx || !ctx->context || !iq_tensor_name || !llr_tensor_name || !iq_device_ptr || !llr_device_ptr) {
            return -1;
        }
        if (!ctx->context->setTensorAddress(iq_tensor_name, const_cast<void*>(iq_device_ptr))) {
            return -2;
        }
        if (!ctx->context->setTensorAddress(llr_tensor_name, llr_device_ptr)) {
            return -3;
        }
        auto stream = static_cast<cudaStream_t>(cuda_stream);
        if (!ctx->context->enqueueV3(stream)) {
            return -4;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

} // extern "C"
