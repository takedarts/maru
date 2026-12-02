#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "Config.h"
#include "InferenceModel.h"
#include "InferenceResult.h"

namespace deepgo {

class MctsNode;
class InferenceProcessor;

using InferenceExecutorCallback =
    std::function<void(MctsNode*, const InferenceResult&)>;

/**
 * Inference request registered in the inference queue.
 * Model inputs are created at registration so inference threads only need to copy them.
 */
struct InferenceRequest {
  /**
   * Node to be evaluated.
   */
  MctsNode* node;

  /**
   * Model inputs created from the position of the node to be evaluated.
   */
  std::array<int32_t, MODEL_INPUT_PACK_SIZE> inputs;

  /**
   * Callback invoked when the inference completes.
   */
  InferenceExecutorCallback callback;
};

/**
 * A class that asynchronously processes inference execution.
 */
class InferenceExecutor {
 public:
  /**
   * Creates an inference executor object.
   * @param processor Inference management object
   * @param file Model file
   * @param gpu GPU number
   * @param fp16 true to use half precision
   * @param deterministic true to run deterministically
   * @param batchSize Batch size
   * @param threads Number of execution threads
   */
  InferenceExecutor(
      InferenceProcessor* processor, std::string file, int32_t gpu, bool fp16,
      bool deterministic, int32_t batchSize, int32_t threads);

  /**
   * Destroys the inference executor object.
   */
  virtual ~InferenceExecutor();

  /**
   * Run inference synchronously.
   * @param inputs Input data
   * @param outputs Output data
   * @param size Number of data samples to evaluate
   */
  void execute(int32_t* inputs, float* outputs, int32_t size);

  /**
   * Get the ratio of inference requests included in the batch.
   * @return Batch fill rate
   */
  inline float getBatchFillRate() const {
    float total_fill_rate = 0.0f;

    for (const auto& fill_rate : _batchFillRates) {
      total_fill_rate += fill_rate.load(std::memory_order_relaxed);
    }

    return total_fill_rate / static_cast<float>(_batchFillRates.size());
  }

 private:
  /**
   * Inference management object.
   */
  InferenceProcessor* _processor;

  /**
   * Inference model loaded at construction.
   */
  std::unique_ptr<InferenceModel> _model;

  /**
   * Execution device validated at construction.
   */
  at::Device _device;

  /**
   * Termination request of this executor (protected by the queue mutex).
   */
  bool _terminated;

  /**
   * Batch size.
   */
  int32_t _batchSize;

  /**
   * Mutex that manages the right to run the next inference on this device.
   * Only the thread holding the right takes requests from the queue and keeps it until done.
   * Not holding requests while waiting for the GPU prevents batches from being split up.
   */
  std::mutex _turnMutex;

  /**
   * Inference threads.
   */
  std::vector<std::thread> _threads;

  /**
   * Variable storing the ratio of inference requests included in the batch.
   */
  std::vector<std::atomic<float>> _batchFillRates;

  /**
   * Input buffers allocated per worker at construction.
   */
  std::vector<std::vector<int32_t>> _inputBuffers;

  /**
   * Output buffers allocated per worker at construction.
   */
  std::vector<std::vector<float>> _outputBuffers;

  /**
   * Processing executed in the inference thread.
   * @param threadIndex Thread index
   */
  void _run(int32_t threadIndex);
};

}  // namespace deepgo
