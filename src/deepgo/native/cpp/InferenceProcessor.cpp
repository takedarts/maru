#include "InferenceProcessor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "MctsManager.h"
#include "MctsNode.h"
#include "MctsParameter.h"

namespace deepgo {

/**
 * Creates an inference processor object.
 * @param model Model file
 * @param gpus List of execution devices (must not be empty; -1 for the CPU)
 * @param fp16 True to use half precision
 * @param deterministic True to run deterministically
 * @param batchSize Batch size (less than 1 becomes 1)
 * @param threadsPerGpu Number of threads per GPU (less than 1 becomes 1)
 * @param cacheSize Cache size of inference results
 * @throws std::invalid_argument If the device list or the size calculation is invalid
 */
InferenceProcessor::InferenceProcessor(
    std::string model, std::vector<int32_t> gpus, bool fp16, bool deterministic,
    int32_t batchSize, int32_t threadsPerGpu, int32_t cacheSize)
    : _queueMutex(),
      _queueCondition(),
      _queue(),
      _cache(cacheSize),
      _executors(),
      _terminated(false),
      _threadSize(0),
      _batchSize(std::max(batchSize, 1)) {
  // Get the upper limit of the 32-bit integers storing device and thread counts
  const int32_t max_value = std::numeric_limits<int32_t>::max();

  // Ensure devices exist and their count can be represented by a 32-bit integer
  if (gpus.empty() || gpus.size() > static_cast<size_t>(max_value)) {
    throw std::invalid_argument("At least one inference device is required.");
  }

  // Adjust the number of inference threads per device to at least 1
  const int32_t threads_per_gpu = std::max(threadsPerGpu, 1);

  // Compute the total thread count with a wider type to avoid overflow
  const int64_t thread_size = static_cast<int64_t>(gpus.size()) * threads_per_gpu;

  // Ensure the total thread count fits in the 32-bit integer storage
  if (thread_size > max_value) {
    throw std::invalid_argument("Inference thread count exceeds int32 range.");
  }

  // Ensure 5x (batch size * total threads), the pending evaluation limit, fits in int32
  if (static_cast<int64_t>(_batchSize) * thread_size > max_value / 5) {
    throw std::invalid_argument("Evaluation queue size exceeds int32 range.");
  }

  // Store the validated total thread count for use during search
  _threadSize = static_cast<int32_t>(thread_size);

  try {
    // Create an inference executor per device with the validated settings
    for (int32_t gpu : gpus) {
      _executors.emplace_back(std::make_unique<InferenceExecutor>(
          this, model, gpu, fp16, deterministic, _batchSize, threads_per_gpu));
    }
  } catch (...) {
    // If creating a later executor fails, request termination of started workers
    {
      std::lock_guard<std::mutex> lock(_queueMutex);
      _terminated = true;
    }

    // Wake waiting workers, destroy the executors and wait for the threads to finish
    _queueCondition.notify_all();
    _executors.clear();

    // Propagate the cause of the executor creation failure to the caller
    throw;
  }
}

/**
 * Destroys the inference processor object.
 */
InferenceProcessor::~InferenceProcessor() {
  // Sends a termination request to the inference threads
  {
    std::lock_guard<std::mutex> lock(_queueMutex);
    _terminated = true;
    _queueCondition.notify_all();
  }

  // Waits for the inference threads to finish
  _executors.clear();
}

/**
 * Submits an inference execution request.
 * @param node Node to perform inference on
 * @param callback Callback invoked when inference completes
 */
void InferenceProcessor::submit(MctsNode* node, std::function<void(MctsNode*)> callback) {
  // Create the cache key for the board in the inference request
  InferenceHash inference_hash(
      &node->getBoard(), node->getNextColor(), node->getKomi(),
      node->getRule(), node->getSuperko());

  // Variable holding the cached inference result
  InferenceResult cached_result;

  // Use the cached inference result when available
  if (_cache.get(inference_hash, cached_result)) {
    node->applyInferenceResult(cached_result);
    callback(node);
    return;
  }

  // Defines the callback function to invoke when inference completes
  auto exec_callback =
      [this, node, callback, inference_hash](
          MctsNode*, const InferenceResult& result) {
    // Insert an inference result that is not already cached
    _cache.put(inference_hash, result);

    // Applies the inference result to the node
    node->applyInferenceResult(result);

    // Calls the callback function
    callback(node);
  };

  // Create the inference request and build the model inputs outside the lock
  // Leave only an input copy for inference threads after they acquire the GPU
  // Reference the node's board without copying since it does not change after creation
  InferenceRequest request{node, {}, exec_callback};
  const Board& board = node->getBoard();

  board.getInputs(
      request.inputs.data(), node->getNextColor(), node->getKomi(),
      node->getRule(), node->getSuperko());

  // Adds an inference request to the waiting queue
  {
    std::lock_guard<std::mutex> lock(_queueMutex);
    _queue.push(std::move(request));
  }

  // Notify after releasing the lock so the woken thread can acquire it immediately
  _queueCondition.notify_one();
}

/**
 * Gets the evaluation value for the specified board.
 * @param board Board state
 * @param color Color of the stone to play next
 * @param komi Komi
 * @param rule Rule
 * @param superko true to use the super ko rule
 * @return Evaluation value
 */
float InferenceProcessor::predict(
    Board* board, int32_t color, float komi, int32_t rule, bool superko) {
  // For external synchronous evaluation, check the board and color before creating a node
  if (board == nullptr || (color != COLOR_BLACK && color != COLOR_WHITE)) {
    throw std::invalid_argument("A board and a valid color are required.");
  }

  // Creates a temporary MCTS node for synchronous evaluation, reusing the standard inference path
  MctsParameter parameter(
      board->getWidth(), board->getHeight(), komi, rule, superko,
      1.0f, 18200.0f, 0.0f);
  MctsManager manager(parameter);
  MctsNode* node = manager.createNode();

  // Sets the board state in the node object
  node->initialize(board, -1, -1, OPPOSITE(color), 0);

  // Protect the completion flag update and the wait condition with the same lock
  std::mutex mutex;
  std::condition_variable cv;
  bool completed = false;

  // Submit outside the lock because a cache hit invokes the callback synchronously
  submit(node, [&mutex, &cv, &completed](MctsNode*) {
    std::lock_guard<std::mutex> lock(mutex);
    completed = true;
    // Complete the notification before the waiter destroys the sync objects
    cv.notify_one();
  });

  // Detect completion before waiting via a flag to avoid missed notifications
  std::unique_lock<std::mutex> lock(mutex);
  cv.wait(lock, [&completed] { return completed; });

  return node->getNodeValue();
}

/**
 * Run inference synchronously.
 * @param inputs Input data
 * @param outputs Output data
 * @param size Number of data samples to evaluate
 */
void InferenceProcessor::execute(int32_t* inputs, float* outputs, int32_t size) {
  _executors[0]->execute(inputs, outputs, size);
}

}  // namespace deepgo
