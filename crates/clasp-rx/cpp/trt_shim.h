#ifndef BORROWPHY_TRT_SHIM_H
#define BORROWPHY_TRT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TrtEngineHandle TrtEngineHandle;
typedef struct TrtContextHandle TrtContextHandle;

typedef enum TrtDtype {
    TRT_DTYPE_F32 = 0,
    TRT_DTYPE_F16 = 1,
    TRT_DTYPE_INT8 = 2,
    TRT_DTYPE_UNKNOWN = 255
} TrtDtype;

typedef struct TrtTensorInfo {
    int32_t nb_dims;
    int64_t dims[8];
    uint8_t dtype;
    uint8_t is_input;
} TrtTensorInfo;

// Deserialize a TensorRT 10/11 serialized plan buffer into an engine handle.
// Returns 0 on success, non-zero error code on failure. Never unwinds C++ exceptions.
int32_t trt_engine_deserialize(
    const void* plan_data,
    size_t plan_size,
    TrtEngineHandle** out_engine
);

void trt_engine_destroy(TrtEngineHandle* engine);

// Query shape, dtype, and I/O direction for a named tensor.
// Returns 0 on success, non-zero if tensor name does not exist.
int32_t trt_engine_get_tensor_info(
    const TrtEngineHandle* engine,
    const char* tensor_name,
    TrtTensorInfo* out_info
);

int32_t trt_context_create(
    const TrtEngineHandle* engine,
    TrtContextHandle** out_ctx
);

void trt_context_destroy(TrtContextHandle* ctx);

// Select an active TensorRT optimization profile asynchronously on `cuda_stream`
// (required for multi-UE dynamic batch / variable-PRB engines).
int32_t trt_context_set_optimization_profile(
    TrtContextHandle* ctx,
    int32_t profile_index,
    void* cuda_stream
);

// Bind explicit runtime tensor dimensions for dynamic-shape engines before enqueueV3.
int32_t trt_context_set_input_shape(
    TrtContextHandle* ctx,
    const char* iq_tensor_name,
    int32_t nb_dims,
    const int64_t* dims
);

// Bind zero-copy GPU device pointers and launch asynchronous TensorRT enqueueV3.
int32_t trt_context_enqueue_v3(
    TrtContextHandle* ctx,
    const char* iq_tensor_name,
    const void* iq_device_ptr,
    const char* llr_tensor_name,
    void* llr_device_ptr,
    void* cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif // BORROWPHY_TRT_SHIM_H
