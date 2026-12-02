#include "InferenceModel.h"

#ifdef USE_TORCH_TENSORRT
#include <torch_tensorrt/logging.h>
#endif

#ifdef USE_TORCH_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#include <algorithm>
#include <charconv>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "Config.h"

namespace deepgo {

/**
 * Returns the available GPU indices.
 * @return -1 for the CPU followed by the available GPU indices
 */
std::vector<std::int32_t> InferenceModel::getAvailableGPUs() {
  // List of available GPU indices
  // By default, includes -1 which indicates CPU computation
  std::vector<std::int32_t> device_ids{-1};

  // Add all GPU indices if CUDA is available
  if (torch::cuda::is_available()) {
    int32_t gpu_count = torch::cuda::device_count();

    for (int32_t i = 0; i < gpu_count; ++i) {
      device_ids.push_back(i);
    }
  }
  // Add GPU index 0 if MPS is available
  else if (torch::mps::is_available()) {
    device_ids.push_back(0);
  }

  return device_ids;
}

/**
 * Returns the execution device.
 * @param gpu GPU index (negative for CPU)
 * @return Execution device
 * @throws std::runtime_error If the specified GPU is unavailable
 */
at::Device InferenceModel::getDevice(int32_t gpu) {
  // Uses CPU if the GPU number is negative
  if (gpu < 0) {
    return at::Device(at::kCPU);
  }

  // Uses CUDA if CUDA is available
  if (torch::cuda::is_available() && gpu < torch::cuda::device_count()) {
    return at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(gpu));
  }

  // Use MPS if MPS is available
  // Specify the MPS index explicitly so it compares equal to output tensor devices
  if (torch::mps::is_available() && gpu == 0) {
    return at::Device(at::kMPS, 0);
  }

  // Throws an exception otherwise
  throw std::runtime_error("Specified GPU device is not available.");
}

/**
 * Returns a required metadata value, detecting missing entries and empty strings.
 * @param metadata Metadata read from the PT2 package
 * @param key Name of the required entry
 * @return Non-empty value of the specified entry
 * @throws std::invalid_argument If the specified entry is missing or empty
 */
std::string InferenceModel::getMetadataValue(
    const std::unordered_map<std::string, std::string>& metadata, const std::string& key) {
  // Reject models with unknown compile conditions instead of filling in default values
  const auto item = metadata.find(key);

  if (item == metadata.end() || item->second.empty()) {
    throw std::invalid_argument("Missing PT2 metadata: " + key);
  }

  return item->second;
}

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
InferenceModel::InferenceModel(
    std::string filename, int32_t gpu, bool fp16, bool deterministic, bool useCudaGraph)
    : _computeMutex(),
      _model(nullptr),
      _device(getDevice(gpu)),
      _dtype(fp16 ? at::kHalf : at::kFloat),
      _batchSize(0),
      _bitShift(),
      _graphReady(false) {
  // Protect metadata loading and shared CuDNN settings from concurrent model creation
  static std::mutex initialization_mutex;
  std::lock_guard<std::mutex> initialization_lock(initialization_mutex);
  c10::InferenceMode inference_guard;

  // Switch to the execution device because TensorRT engines bind to the current device
  torch::DeviceGuard device_guard(_device);

  // Read the stored conditions and check the format and version before loading the model
  using Loader = torch::inductor::AOTIModelPackageLoader;
  const auto metadata = Loader::load_metadata_from_package(filename, "model");
  const auto backend = getMetadataValue(metadata, "backend");

  if (getMetadataValue(metadata, "schema_version") != "1" ||
      (backend != "aoti" && backend != "tensorrt")) {
    throw std::invalid_argument("Unsupported PT2 metadata schema or backend.");
  }

#ifndef USE_TORCH_TENSORRT
  // TensorRT packages cannot run when built without Torch-TensorRT
  if (backend == "tensorrt") {
    throw std::invalid_argument(
        "This engine was built without Torch-TensorRT. "
        "Recompile the model with 'compile.py --backend aoti'.");
  }
#endif

  // The CPU/GPU type is fixed in the model, so it is not moved after loading
  if (getMetadataValue(metadata, "device_type") != c10::DeviceTypeName(_device.type(), true)) {
    throw std::invalid_argument("PT2 device type does not match the requested device.");
  }

  // The fp16 argument is used to verify the stored precision, not to change it
  if (getMetadataValue(metadata, "precision") != (fp16 ? "fp16" : "fp32") ||
      getMetadataValue(metadata, "input_dtype") != (fp16 ? "float16" : "float32")) {
    throw std::invalid_argument("PT2 precision does not match the requested precision.");
  }

  // Check the runtime, distinguishing NVIDIA CUDA from AMD ROCm (both named cuda)
  std::string gpu_runtime;

  if (_device.is_cuda()) {
    gpu_runtime = at::hasHIP() ? "rocm" : "cuda";
  } else if (_device.is_mps()) {
    gpu_runtime = "metal";
  }

  if ((!gpu_runtime.empty() && getMetadataValue(metadata, "gpu_runtime") != gpu_runtime) ||
      (gpu_runtime.empty() && metadata.count("gpu_runtime") != 0)) {
    throw std::invalid_argument("PT2 GPU runtime does not match the execution environment.");
  }

#ifdef USE_TORCH_CUDA
  // Check the recorded compute capability because generated kernels depend on the GPU
  if (_device.is_cuda() && metadata.count("compute_capability") != 0) {
    const auto* properties = at::cuda::getDeviceProperties(_device.index());
    const auto capability =
        std::to_string(properties->major) + "." + std::to_string(properties->minor);

    if (metadata.at("compute_capability") != capability) {
      throw std::invalid_argument(
          "PT2 compute capability " + metadata.at("compute_capability") +
          " does not match the GPU (" + capability + "); recompile the model on this GPU.");
    }
  }
#endif

  // Parse the fixed batch strictly as an integer and bound it by the buffer size range
  const auto batch_text = getMetadataValue(metadata, "batch_size");
  const auto parsed = std::from_chars(
      batch_text.data(), batch_text.data() + batch_text.size(), _batchSize);
  const int32_t buffer_width = std::max(MODEL_INPUT_PACK_SIZE, MODEL_OUTPUT_SIZE);

  if (parsed.ec != std::errc() || parsed.ptr != batch_text.data() + batch_text.size() ||
      _batchSize < 1 || _batchSize > std::numeric_limits<int32_t>::max() / buffer_width) {
    throw std::invalid_argument("Invalid PT2 fixed batch size.");
  }

  // Configure CuDNN when using CUDA
  if (_device.is_cuda()) {
    torch::globalContext().setUserEnabledCuDNN(true);
    torch::globalContext().setBenchmarkCuDNN(!deterministic);
    torch::globalContext().setDeterministicCuDNN(deterministic);
  }

#ifdef USE_TORCH_TENSORRT
  // Set the TensorRT log level to error
  torch_tensorrt::logging::set_reportable_log_level(torch_tensorrt::logging::Level::kERROR);
#endif

  // Create the loader and place constants and runtime state on the specified GPU
  const c10::DeviceIndex device_index = _device.is_cuda() ? _device.index() : -1;
  _model = std::make_unique<Loader>(filename, "model", false, 1, device_index);

  // Create the bit-shift tensor used to unpack inputs on the execution device
  _bitShift = torch::arange(0, 32, torch::TensorOptions().dtype(torch::kInt32)).to(_device);

  // Capture CUDA Graphs when running on CUDA
  if (useCudaGraph && _device.is_cuda()) {
    _setupCudaGraph();
  }
}

/**
 * Destroys the inference model.
 */
InferenceModel::~InferenceModel() = default;

/**
 * Unpacks the packed inputs, splits/pads them into fixed batches and runs inference.
 * @param inputs Array containing packed inputs of size rows
 * @param outputs Array that receives FP32 outputs of size rows
 * @param size Number of evaluations (does nothing if 0 or less)
 * @throws std::runtime_error If the model returns no output
 */
void InferenceModel::forward(int32_t* inputs, float* outputs, int32_t size) {
  // Return without locking if there is nothing to evaluate
  if (size <= 0) {
    return;
  }

  // Prevent concurrent use of the loader until the outputs are copied to the CPU
  std::lock_guard<std::mutex> compute_lock(_computeMutex);
  c10::InferenceMode inference_guard;
  torch::DeviceGuard device_guard(_device);
  const auto packed_options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);

  // Split inputs larger than the fixed batch; use a wide integer type for pointer math
  for (int64_t offset = 0; offset < size; offset += _batchSize) {
    const int64_t count = std::min<int64_t>(_batchSize, static_cast<int64_t>(size) - offset);
    const int32_t* chunk_inputs = inputs + offset * MODEL_INPUT_PACK_SIZE;
    float* chunk_outputs = outputs + offset * MODEL_OUTPUT_SIZE;

#ifdef USE_TORCH_CUDA
    // If CUDA Graphs are captured, replay them using the fixed I/O buffers
    if (_graphReady) {
      _forwardWithGraph(chunk_inputs, chunk_outputs, count);
      continue;
    }
#endif

    // Copy the actual inputs into the fixed batch inputs
    const auto input_values = torch::from_blob(
        const_cast<int32_t*>(chunk_inputs), {count, MODEL_INPUT_PACK_SIZE}, packed_options);
    auto in_values = torch::empty({_batchSize, MODEL_INPUT_PACK_SIZE}, packed_options);

    in_values.narrow(0, 0, count).copy_(input_values);

    // Pad missing rows with the last input so uninitialized data is never passed to the model
    if (count < _batchSize) {
      in_values.narrow(0, count, _batchSize - count)
          .copy_(input_values.narrow(0, count - 1, 1)
                     .expand({_batchSize - count, MODEL_INPUT_PACK_SIZE}));
    }

    // Transfer inputs to the device, run inference and copy back only the actual outputs
    auto out_data = _run(in_values.to(_device), nullptr);
    out_data = out_data.narrow(0, 0, count).to(torch::kCPU).contiguous();

    // Write the FP32 outputs to the caller's array
    auto out_values = torch::from_blob(
        chunk_outputs, {count, MODEL_OUTPUT_SIZE},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    out_values.copy_(out_data);
  }
}

/**
 * Unpacks the packed inputs into a tensor with the model's input precision.
 * @param packed Packed inputs of shape [batch, MODEL_INPUT_PACK_SIZE] on the device
 * @return Model inputs of shape [batch, MODEL_INPUT_SIZE]
 */
at::Tensor InferenceModel::_unpack(const at::Tensor& packed) {
  const int64_t batch_size = packed.size(0);

  // Elements except the trailing real values store input values as bits
  // Convert to 0 or 1 by bit shifting
  auto unpacked = torch::bitwise_right_shift(
      packed.narrow(1, 0, MODEL_INPUT_PACK_SIZE - 2).unsqueeze(2), _bitShift);
  unpacked = torch::bitwise_and(unpacked, 1).reshape({batch_size, -1});

  // Copy into a new tensor to get the same contiguous layout as the exported model
  auto in_data = torch::empty(
      {batch_size, MODEL_INPUT_SIZE}, torch::TensorOptions().dtype(_dtype).device(_device));
  in_data.copy_(unpacked.narrow(1, 0, MODEL_INPUT_SIZE));

  // Board size and komi are stored multiplied by MODEL_VALUE_SCALE
  // Normalize in FP32, convert to the input precision and store at the given position
  auto info_values = packed.narrow(1, MODEL_INPUT_PACK_SIZE - 2, 2);
  info_values = (info_values.to(torch::kFloat32) / MODEL_VALUE_SCALE).to(_dtype);
  in_data.slice(1, MODEL_INFO_OFFSET + 4, MODEL_INFO_OFFSET + 6).copy_(info_values);

  return in_data;
}

/**
 * Unpacks the packed inputs, runs the model and returns FP32 outputs.
 * @param packed Packed inputs of shape [batch, MODEL_INPUT_PACK_SIZE] on the device
 * @param stream Handle of the stream to run on (nullptr for the current stream)
 * @return FP32 outputs of shape [batch, MODEL_OUTPUT_SIZE] on the device
 * @throws std::runtime_error If the model returns no output
 */
at::Tensor InferenceModel::_run(const at::Tensor& packed, void* stream) {
  // Unpack the packed inputs and run the model
  const auto result = _model->run({_unpack(packed)}, stream);

  // Shape and device are guaranteed by the metadata checks, so only check for output
  if (result.empty()) {
    throw std::runtime_error("PT2 model returned no output.");
  }

  return result[0].to(torch::kFloat32);
}

/**
 * Captures CUDA Graphs. On failure, inference runs without CUDA Graphs.
 */
void InferenceModel::_setupCudaGraph() {
#ifdef USE_TORCH_CUDA
  bool capturing = false;

  try {
    // Get a dedicated stream on the execution device for capture and replay
    _stream = c10::cuda::getStreamFromPool(false, _device.index());

    // Allocate page-locked CPU I/O buffers for asynchronous transfers
    const auto int_host = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    const auto float_host = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true);
    _hostInputs = torch::zeros({_batchSize, MODEL_INPUT_PACK_SIZE}, int_host);
    _hostOutputs = torch::zeros({_batchSize, MODEL_OUTPUT_SIZE}, float_host);

    // Allocate fixed I/O buffers referenced by CUDA Graphs on the execution device
    const auto int_device = torch::TensorOptions().dtype(torch::kInt32).device(_device);
    const auto float_device = torch::TensorOptions().dtype(torch::kFloat32).device(_device);
    _graphInputs = torch::zeros({_batchSize, MODEL_INPUT_PACK_SIZE}, int_device);
    _graphOutputs = torch::zeros({_batchSize, MODEL_OUTPUT_SIZE}, float_device);

    // Warm up on the dedicated stream so lazily allocated resources exist before capture
    c10::cuda::CUDAStreamGuard stream_guard(*_stream);
    void* stream_handle = _stream->stream();

    for (int32_t i = 0; i < 3; i++) {
      _graphOutputs.copy_(_run(_graphInputs, stream_handle));
    }

    _stream->synchronize();

    // Capture input unpacking, model execution and the output copy
    // Capture in relaxed mode since the AOTInductor runtime calls CUDA APIs not allowed otherwise
    _graph = std::make_unique<at::cuda::CUDAGraph>();
    _graph->capture_begin({0, 0}, cudaStreamCaptureModeRelaxed);
    capturing = true;
    _graphOutputs.copy_(_run(_graphInputs, stream_handle));
    _graph->capture_end();
    capturing = false;

    // Replay the captured graph once to verify that it runs
    _graph->replay();
    _stream->synchronize();
    _graphReady = true;
  } catch (const std::exception& error) {
    // If capture failed midway, end the capture state of the stream
    if (capturing && _graph) {
      try {
        _graph->capture_end();
      } catch (...) {
      }
    }

    // Release allocated resources so inference can run without CUDA Graphs
    std::cerr << "CUDA Graphs is disabled: " << error.what() << std::endl;
    _graph.reset();
    _graphInputs = at::Tensor();
    _graphOutputs = at::Tensor();
    _hostInputs = at::Tensor();
    _hostOutputs = at::Tensor();
    _stream.reset();
    _graphReady = false;
  }
#endif
}

/**
 * Runs inference on a fixed batch by replaying CUDA Graphs.
 * @param inputs Packed inputs of count rows
 * @param outputs Array that receives FP32 outputs of count rows
 * @param count Number of rows (from 1 to the fixed batch size)
 */
void InferenceModel::_forwardWithGraph(const int32_t* inputs, float* outputs, int64_t count) {
#ifdef USE_TORCH_CUDA
  // Copy actual inputs to the page-locked buffer and pad missing rows with the last input
  int32_t* host_inputs = _hostInputs.data_ptr<int32_t>();
  const int32_t* last_input = inputs + (count - 1) * MODEL_INPUT_PACK_SIZE;

  std::copy(inputs, inputs + count * MODEL_INPUT_PACK_SIZE, host_inputs);

  for (int64_t i = count; i < _batchSize; i++) {
    std::copy(
        last_input, last_input + MODEL_INPUT_PACK_SIZE,
        host_inputs + i * MODEL_INPUT_PACK_SIZE);
  }

  // On the dedicated stream, transfer inputs, replay the graph and transfer outputs
  c10::cuda::CUDAStreamGuard stream_guard(*_stream);
  _graphInputs.copy_(_hostInputs, true);
  _graph->replay();
  _hostOutputs.copy_(_graphOutputs, true);
  _stream->synchronize();

  // Write the actual outputs to the caller's array
  const float* host_outputs = _hostOutputs.data_ptr<float>();
  std::copy(host_outputs, host_outputs + count * MODEL_OUTPUT_SIZE, outputs);
#else
  // Never called in builds without CUDA support
  (void)inputs;
  (void)outputs;
  (void)count;
  throw std::logic_error("CUDA Graphs is not supported in this build.");
#endif
}

}  // namespace deepgo
