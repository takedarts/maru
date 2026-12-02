#include "InferenceExecutor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "Config.h"
#include "InferenceProcessor.h"
#include "MctsNode.h"
#include "Move.h"

namespace deepgo {

/**
 * Gets the policy index for the specified coordinates.
 * @param board Board state
 * @param x X coordinate
 * @param y Y coordinate
 * @return Policy index
 */
static int32_t getPolicyIndex(const Board* board, int32_t x, int32_t y) {
  // Calculates the index when placing a variable-size board at the center of the model input
  const int32_t offset_x = (MODEL_BOARD_SIZE - board->getWidth()) / 2;
  const int32_t offset_y = (MODEL_BOARD_SIZE - board->getHeight()) / 2;

  return (offset_y + y) * MODEL_BOARD_SIZE + (offset_x + x);
}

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
InferenceExecutor::InferenceExecutor(
    InferenceProcessor* processor, std::string file, int32_t gpu, bool fp16,
    bool deterministic, int32_t batchSize, int32_t threads)
    : _processor(processor),
      _model(nullptr),
      _device(at::kCPU),
      _terminated(false),
      _batchSize(std::max(batchSize, 1)),
      _turnMutex(),
      _threads(),
      _batchFillRates(std::max(threads, 1)),
      _inputBuffers(),
      _outputBuffers() {
  // Ensure the processor that shares the inference queue is specified
  if (processor == nullptr) {
    throw std::invalid_argument("processor must not be null.");
  }

  // Use the larger of the input and output sizes to check the buffer size range
  const int32_t buffer_width = std::max(MODEL_INPUT_PACK_SIZE, MODEL_OUTPUT_SIZE);

  // Ensure the buffer size multiplied by the batch size fits in a 32-bit integer
  if (_batchSize > std::numeric_limits<int32_t>::max() / buffer_width) {
    throw std::invalid_argument("batch_size is too large for inference buffers.");
  }

  // Validate the specified device and determine the execution target
  _device = InferenceModel::getDevice(gpu);

  // Set the device for this scope and restore the original one on exit
  torch::DeviceGuard device_guard(_device);

  // Load the model before starting workers and propagate exceptions on failure
  _model = std::make_unique<InferenceModel>(file, gpu, fp16, deterministic);

  // Ensure the worker buffers match the fixed batch size of the model
  if (_model->getBatchSize() != _batchSize) {
    throw std::invalid_argument(
        "batch_size does not match the fixed batch size of the model (" +
        std::to_string(_model->getBatchSize()) + ").");
  }

  // Adjust the thread count so that at least one inference worker exists
  const int32_t thread_size = std::max(threads, 1);

  // Reserve storage for the threads and the per-worker buffers
  _threads.reserve(thread_size);
  _inputBuffers.resize(thread_size);
  _outputBuffers.resize(thread_size);

  // Initialize all I/O buffers and fill rates used by workers before starting them
  for (int32_t i = 0; i < thread_size; i++) {
    _inputBuffers[i].resize(_batchSize * MODEL_INPUT_PACK_SIZE);
    _outputBuffers[i].resize(_batchSize * MODEL_OUTPUT_SIZE);
    _batchFillRates[i].store(0.0f, std::memory_order_relaxed);
  }

  // Run an initial inference on a small valid board to detect model issues before searching
  Board initial_board(2, 2);

  // Create inputs for an empty board, black to play, komi 0 for the initial inference
  initial_board.getInputs(_inputBuffers[0].data(), COLOR_BLACK, 0.0f, RULE_CH, false);

  // Run the initial inference on one input (the model pads the fixed batch with it)
  _model->forward(_inputBuffers[0].data(), _outputBuffers[0].data(), 1);

  // Reject models whose initial output contains NaN or infinity before searching
  for (int32_t i = 0; i < MODEL_OUTPUT_SIZE; i++) {
    if (!std::isfinite(_outputBuffers[0][i])) {
      throw std::invalid_argument("Initial model output must be finite.");
    }
  }

  try {
    // Start the workers after the model and the shared state are ready
    for (int32_t i = 0; i < thread_size; i++) {
      _threads.emplace_back(&InferenceExecutor::_run, this, i);
    }
  } catch (...) {
    // Set the termination request of this executor in sync with the started workers
    {
      std::lock_guard<std::mutex> lock(_processor->_queueMutex);
      _terminated = true;
    }

    // Wake workers waiting on the inference queue so they see the termination request
    _processor->_queueCondition.notify_all();

    // Join all started workers before reporting the construction failure
    for (auto& thread : _threads) {
      thread.join();
    }

    // Rethrow the cause of the thread start failure as is
    throw;
  }
}

/**
 * Destroys the inference executor.
 */
InferenceExecutor::~InferenceExecutor() {
  // Stop this executor's workers before destroying the model and the buffers
  {
    std::lock_guard<std::mutex> lock(_processor->_queueMutex);
    _terminated = true;
  }
  _processor->_queueCondition.notify_all();
  for (auto& thread : _threads) {
    thread.join();
  }
}

/**
 * Run inference synchronously.
 * @param inputs Input data
 * @param outputs Output data
 * @param size Number of data samples to evaluate
 */
void InferenceExecutor::execute(int32_t* inputs, float* outputs, int32_t size) {
  // Use the device and model validated at construction
  // The model splits inputs into fixed batches and pads missing rows
  torch::DeviceGuard device_guard(_device);
  _model->forward(inputs, outputs, size);
}

/**
 * Processing executed in the inference thread.
 * @param threadIndex Thread index
 */
void InferenceExecutor::_run(int32_t threadIndex) {
  // Use the device and per-worker buffers validated and allocated at construction
  torch::DeviceGuard device_guard(_device);
  auto& input_buffer = _inputBuffers[threadIndex];
  auto& output_buffer = _outputBuffers[threadIndex];

  // Allocate the batch storage once per thread and reuse it
  std::vector<InferenceRequest> batch;

  batch.reserve(_batchSize);

  // After acquiring the right to run on this device, build a batch from the queue,
  // run inference and apply the results to the nodes, repeatedly
  while (true) {
    // Discard the previous batch
    batch.clear();

    // Actual number of inputs (the model pads the remaining rows of the fixed batch)
    int32_t input_size = 0;

    {
      // Acquire the right to run the next inference on this device
      // Requests stay in the queue while waiting for the right to run
      std::unique_lock<std::mutex> turn_lock(_turnMutex);

      {
      // Acquires a lock for synchronization
        std::unique_lock<std::mutex> lock(_processor->_queueMutex);

      // Waits if there are no pending inference requests
      // [Stop] Ends waiting if a stop request exists and the queue is empty
      // [Inference] Ends waiting if there are pending inference requests
        _processor->_queueCondition.wait(lock, [this] {
          if (_terminated || (_processor->_terminated && _processor->_queue.empty())) {
            return true;
          } else if (!_processor->_queue.empty()) {
            return true;
          } else {
            return false;
          }
        });

      // Breaks out of the loop if inference should be terminated
        if (_terminated || (_processor->_terminated && _processor->_queue.empty())) {
          break;
        }

        // Take up to the batch size of requests from the queue to build a batch
        while (!_processor->_queue.empty() &&
               batch.size() < static_cast<size_t>(_batchSize)) {
          batch.push_back(std::move(_processor->_queue.front()));
          _processor->_queue.pop();
        }

        // Wake one thread holding the right on another device only if requests remain
        // Do not notify when the queue is empty because there is nothing to process
        if (!_processor->_queue.empty()) {
          _processor->_queueCondition.notify_one();
        }
      }

      // Copy the model inputs created at registration into the input buffer
      for (size_t i = 0; i < batch.size(); i++) {
        std::copy(
            batch[i].inputs.begin(), batch[i].inputs.end(),
            input_buffer.data() + (i * MODEL_INPUT_PACK_SIZE));
      }

      // Run inference and release the right only after the outputs are retrieved
      input_size = static_cast<int32_t>(batch.size());
      _model->forward(input_buffer.data(), output_buffer.data(), input_size);
    }

    // Calculates and stores the ratio of inference requests in the batch
    float fill_rate = static_cast<float>(input_size) / static_cast<float>(_batchSize);
    float old_fill_rate = _batchFillRates[threadIndex].load(std::memory_order_relaxed);
    float new_fill_rate = old_fill_rate * 0.99f + fill_rate * 0.01f;

    _batchFillRates[threadIndex].store(new_fill_rate, std::memory_order_relaxed);

    // Applies inference results to nodes and invokes the callback functions
    for (size_t i = 0; i < batch.size(); i++) {
      float* outputs = output_buffer.data() + (i * MODEL_OUTPUT_SIZE);
      MctsNode* node = batch[i].node;
      const InferenceExecutorCallback& callback = batch[i].callback;

      // Reference the node's board without copying since it does not change after creation
      const Board& board = node->getBoard();
      int32_t color = node->getNextColor();
      int32_t width = board.getWidth();
      int32_t height = board.getHeight();

      // Creates the Value inference result
      float value = outputs[MODEL_VALUE_OFFSET] * 2.0f - 1.0f;

      if (color == COLOR_WHITE) {
        value = -value;
      }

      // Convert the predicted score to Black's perspective
      float score = outputs[MODEL_VALUE_OFFSET + 2] * 20.0f;

      if (color == COLOR_WHITE) {
        score = -score;
      }

      // Gets the coordinates eligible for moves
      std::vector<int32_t> enableds(width * height);
      std::vector<int32_t> territories(width * height);

      board.getEnableds(enableds.data(), color, true);
      board.getFixedTerritories(territories.data());

      // Create policy inference results
      std::vector<std::pair<Move, float>> policies;

      for (int32_t y = 0; y < height; y++) {
        for (int32_t x = 0; x < width; x++) {
          int32_t board_index = y * width + x;

          if (enableds[board_index] == 1 && territories[board_index] == COLOR_EMPTY) {
            float probability = outputs[getPolicyIndex(&board, x, y)];

            policies.emplace_back(Move(x, y, color), probability);
          }
        }
      }

      // Read the pass probability from the end of the first policy plane
      const int32_t pass_policy_index = MODEL_BOARD_SIZE * MODEL_BOARD_SIZE;
      float pass_probability = outputs[pass_policy_index];

      policies.emplace_back(Move::createPassMove(color), pass_probability);

      // Creates the Territory inference result
      // Swaps the 0th and 2nd inference results when it is White's turn
      std::array<float, MODEL_TERRITORY_SIZE> territory_probs;
      const float* territory_outputs = outputs + MODEL_TERRITORY_OFFSET;
      const int8_t black_index = (color == COLOR_BLACK) ? 0 : 2;
      const int8_t seki_index = 1;
      const int8_t white_index = (color == COLOR_BLACK) ? 2 : 0;

      std::copy(
          territory_outputs + black_index * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_outputs + (black_index + 1) * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_probs.begin() + 0 * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE);

      std::copy(
          territory_outputs + seki_index * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_outputs + (seki_index + 1) * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_probs.begin() + 1 * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE);

      std::copy(
          territory_outputs + white_index * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_outputs + (white_index + 1) * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,
          territory_probs.begin() + 2 * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE);

      // Calls the callback function
      callback(node, InferenceResult(value, score, policies, territory_probs));
    }
  }
}

}  // namespace deepgo
