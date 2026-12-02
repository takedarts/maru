#pragma once

#include <ATen/ATen.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>

#ifdef USE_TORCH_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace deepgo {

/**
 * Class that runs inference with a PT2 package (AOTInductor or TensorRT) from compile.py.
 */
class InferenceModel {
 public:
  /**
   * Returns the available GPU indices.
   * @return -1 for the CPU followed by the available GPU indices
   */
  static std::vector<std::int32_t> getAvailableGPUs();

  /**
   * Returns the execution device.
   * @param gpu GPU index (negative for CPU)
   * @return Execution device
   * @throws std::runtime_error If the specified GPU is unavailable
   */
  static at::Device getDevice(int32_t gpu);

  /**
   * Returns a required metadata value, detecting missing entries and empty strings.
   * @param metadata Metadata read from the PT2 package
   * @param key Name of the required entry
   * @return Non-empty value of the specified entry
   * @throws std::invalid_argument If the specified entry is missing or empty
   */
  static std::string getMetadataValue(
      const std::unordered_map<std::string, std::string>& metadata, const std::string& key);

  /**
   * Validates the stored execution conditions and loads the PT2 package.
   * @param filename Path of the PT2 package created by compile.py
   * @param gpu GPU index (negative for CPU)
   * @param fp16 True if the model is FP16, false if FP32 (must match the metadata)
   * @param deterministic True to use reproducible computation in CuDNN
   * @param useCudaGraph True to use CUDA Graphs when running on CUDA
   * @throws std::invalid_argument If the execution conditions or metadata are invalid or mismatched
   * @throws c10::Error If the package or the runtime library cannot be loaded
   */
  InferenceModel(
      std::string filename, int32_t gpu, bool fp16, bool deterministic,
      bool useCudaGraph = true);

  /**
   * Destroys the inference model.
   */
  virtual ~InferenceModel();

  /**
   * Unpacks the packed inputs, splits/pads them into fixed batches and runs inference.
   * @param inputs Array containing packed inputs of size rows
   * @param outputs Array that receives FP32 outputs of size rows
   * @param size Number of evaluations (does nothing if 0 or less)
   * @throws std::runtime_error If the model returns no output
   */
  void forward(int32_t* inputs, float* outputs, int32_t size);

  /**
   * Returns the fixed batch size stored in the model.
   * @return Fixed batch size (1 or more)
   */
  inline int32_t getBatchSize() const {
    return _batchSize;
  }

  /**
   * Returns true if using CUDA.
   * @return true if using CUDA
   */
  inline bool isCuda() const {
    return _device.is_cuda();
  }

  /**
   * Returns true if using CPU.
   * @return true if using CPU
   */
  inline bool isCpu() const {
    return _device.is_cpu();
  }

  /**
   * Returns true if inference runs with CUDA Graphs.
   * @return True if inference runs with CUDA Graphs
   */
  inline bool usesCudaGraph() const {
    return _graphReady;
  }

 private:
  /**
   * Mutex that serializes input transfer through output retrieval for this model.
   */
  std::mutex _computeMutex;

  /**
   * Loader of the PT2 package.
   */
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> _model;

  /**
   * Device verified to match the metadata and the runtime environment.
   */
  at::Device _device;

  /**
   * Input precision stored in the metadata.
   */
  at::ScalarType _dtype;

  /**
   * Fixed batch size of the model inputs.
   */
  int32_t _batchSize;

  /**
   * Bit-shift tensor used to unpack packed inputs (on the execution device).
   */
  at::Tensor _bitShift;

  /**
   * True if CUDA Graphs have been captured and replayed successfully.
   */
  bool _graphReady;

#ifdef USE_TORCH_CUDA
  /**
   * Stream used to capture and replay CUDA Graphs.
   */
  std::optional<c10::cuda::CUDAStream> _stream;

  /**
   * Captured CUDA Graphs.
   */
  std::unique_ptr<at::cuda::CUDAGraph> _graph;

  /**
   * Fixed packed inputs referenced by CUDA Graphs (on the execution device).
   */
  at::Tensor _graphInputs;

  /**
   * Fixed FP32 outputs written by CUDA Graphs (on the execution device).
   */
  at::Tensor _graphOutputs;

  /**
   * Page-locked packed inputs used for asynchronous transfers (on the CPU).
   */
  at::Tensor _hostInputs;

  /**
   * Page-locked FP32 outputs used for asynchronous transfers (on the CPU).
   */
  at::Tensor _hostOutputs;
#endif

  /**
   * Unpacks the packed inputs into a tensor with the model's input precision.
   * @param packed Packed inputs of shape [batch, MODEL_INPUT_PACK_SIZE] on the device
   * @return Model inputs of shape [batch, MODEL_INPUT_SIZE]
   */
  at::Tensor _unpack(const at::Tensor& packed);

  /**
   * Unpacks the packed inputs, runs the model and returns FP32 outputs.
   * @param packed Packed inputs of shape [batch, MODEL_INPUT_PACK_SIZE] on the device
   * @param stream Handle of the stream to run on (nullptr for the current stream)
   * @return FP32 outputs of shape [batch, MODEL_OUTPUT_SIZE] on the device
   * @throws std::runtime_error If the model returns no output
   */
  at::Tensor _run(const at::Tensor& packed, void* stream);

  /**
   * Captures CUDA Graphs. On failure, inference runs without CUDA Graphs.
   */
  void _setupCudaGraph();

  /**
   * Runs inference on a fixed batch by replaying CUDA Graphs.
   * @param inputs Packed inputs of count rows (missing rows are padded with the last input)
   * @param outputs Array that receives FP32 outputs of count rows
   * @param count Number of rows (from 1 to the fixed batch size)
   */
  void _forwardWithGraph(const int32_t* inputs, float* outputs, int64_t count);
};

}  // namespace deepgo
