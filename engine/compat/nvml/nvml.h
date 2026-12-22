// Stand-in for NVIDIA's nvml.h, for building ggml's CUDA backend where the CUDA packages have no NVML header
// (the redistributable packages have none; the full CUDA Toolkit has the real one, which is used instead).
//
// Only the declarations ggml-cuda.cu names, with the values NVML gives them. Nothing here is linked: ggml
// loads the NVML library when it runs and looks the four functions up by name, to ask for a card's brand.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nvmlDevice_st * nvmlDevice_t;

typedef enum nvmlReturn_enum { NVML_SUCCESS = 0 } nvmlReturn_t;

typedef enum nvmlBrandType_enum {
    NVML_BRAND_UNKNOWN    = 0,
    NVML_BRAND_QUADRO     = 1,
    NVML_BRAND_QUADRO_RTX = 12,
    NVML_BRAND_NVIDIA_RTX = 13
} nvmlBrandType_t;

nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char * pciBusId, nvmlDevice_t * device);
nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t * type);

#ifdef __cplusplus
}
#endif
