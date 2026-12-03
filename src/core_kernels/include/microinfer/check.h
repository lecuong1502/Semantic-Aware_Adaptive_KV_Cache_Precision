#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace microinfer
{

  // The device had no memory for an allocation (#52). Contention is what
  // this project measures, and running out is its outcome, not a fault: it
  // has a type of its own, so that a caller can record it and go on, and
  // every other failure still reads as one. The message names the
  // allocation that failed.
  class OutOfMemory : public std::runtime_error
  {
  public:
    using std::runtime_error::runtime_error;
  };

  inline void cuda_check(cudaError_t status, const char *what)
  {
    if (status == cudaErrorMemoryAllocation)
    {
      // Not sticky, but recorded as the last error, which the next launch's
      // check would read as its own (#218): an engine that goes on after
      // running out would see its next kernel fail. Cleared here, as it is
      // reported.
      cudaGetLastError();
      throw OutOfMemory(std::string(what) +
                        " failed: " + cudaGetErrorString(status));
    }
    if (status != cudaSuccess)
    {
      throw std::runtime_error(std::string(what) +
                               " failed: " + cudaGetErrorString(status));
    }
  }

  // The driver API reports CUresult, not cudaError_t. Separate on purpose: the
  // two error domains are not interchangeable and conflating them hides faults.
  inline void driver_check(CUresult status, const char *what)
  {
    if (status != CUDA_SUCCESS)
    {
      const char *name = nullptr;
      cuGetErrorName(status, &name);
      const char *desc = nullptr;
      cuGetErrorString(status, &desc);
      const std::string message = std::string(what) +
                                  " failed: " + (name ? name : "unknown") +
                                  " (" + (desc ? desc : "no description") + ")";
      if (status == CUDA_ERROR_OUT_OF_MEMORY)
      {
        throw OutOfMemory(message);
      }
      throw std::runtime_error(message);
    }
  }

  // cuBLAS has a third error domain of its own, cublasStatus_t. Same reasoning
  // as driver_check: reported under its own name, never cast into another.
  inline void cublas_check(cublasStatus_t status, const char *what)
  {
    if (status == CUBLAS_STATUS_ALLOC_FAILED)
    {
      throw OutOfMemory(std::string(what) +
                        " failed: " + cublasGetStatusString(status));
    }
    if (status != CUBLAS_STATUS_SUCCESS)
    {
      throw std::runtime_error(std::string(what) +
                               " failed: " + cublasGetStatusString(status));
    }
  }

  // cudaMalloc, naming what the memory was for if the device has none. The
  // name is built only on failure: the call sits on paths that allocate every
  // step.
  template <typename T>
  void cuda_malloc(T **ptr, std::size_t bytes, const char *purpose)
  {
    const cudaError_t status =
        cudaMalloc(reinterpret_cast<void **>(ptr), bytes);
    if (status != cudaSuccess)
    {
      cuda_check(status, ("cudaMalloc of " + std::to_string(bytes) +
                          " bytes for " + purpose)
                             .c_str());
    }
  }

} // namespace microinfer
