#include "MctsValue.h"

#include <bit>
#include <cmath>

#include "Config.h"

namespace deepgo {

// Abort compilation where atomics are not lock-free, since performance would degrade
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<float>::is_always_lock_free);

/**
 * Packs the sum of values and the evaluation count into a single value.
 * @param value Sum of values
 * @param count Evaluation count
 * @return Value with the count in the upper 32 bits and the value sum in the lower 32 bits
 */
static inline uint64_t packState(float value, int32_t count) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(count)) << 32) |
         std::bit_cast<uint32_t>(value);
}

/**
 * Extracts the sum of values from a packed value.
 * @param state Value packed by packState()
 * @return Sum of values
 */
static inline float getStateValue(uint64_t state) {
  return std::bit_cast<float>(static_cast<uint32_t>(state));
}

/**
 * Extracts the evaluation count from a packed value.
 * @param state Value packed by packState()
 * @return Evaluation count
 */
static inline int32_t getStateCount(uint64_t state) {
  return static_cast<int32_t>(static_cast<uint32_t>(state >> 32));
}

/**
 * Creates an evaluation value object.
 */
MctsValue::MctsValue()
    : _state(packState(0.0f, 0)),
      _score(0.0f) {
}

/**
 * Copies an evaluation value object.
 * @param other Source object to copy from
 */
MctsValue::MctsValue(const MctsValue& other)
    : _state(other._state.load(std::memory_order_relaxed)),
      _score(other._score.load(std::memory_order_relaxed)) {
}

/**
 * Reset the evaluation and predicted score difference.
 */
void MctsValue::reset() {
  _state.store(packState(0.0f, 0), std::memory_order_relaxed);
  _score.store(0.0f, std::memory_order_relaxed);
}

/**
 * Update the evaluation and predicted score difference.
 * @param value Evaluation value
 * @param score Predicted score difference
 */
void MctsValue::update(float value, float score) {
  // Update the sum of predicted score differences
  float old_score = _score.load(std::memory_order_relaxed);

  while (!_score.compare_exchange_weak(
      old_score, old_score + score, std::memory_order_relaxed, std::memory_order_relaxed)) {
  }

  // Update the sum of values and the count together as a pair
  uint64_t old_state = _state.load(std::memory_order_relaxed);

  while (!_state.compare_exchange_weak(
      old_state,
      packState(getStateValue(old_state) + value, getStateCount(old_state) + 1),
      std::memory_order_relaxed, std::memory_order_relaxed)) {
  }
}

/**
 * Returns the average evaluation value.
 * @param defaultValue Value to return when the evaluation count is 0
 * @return Average evaluation value
 */
float MctsValue::getValue(float defaultValue) {
  const uint64_t state = _state.load(std::memory_order_relaxed);
  const int32_t count = getStateCount(state);

  return (count != 0) ? getStateValue(state) / count : defaultValue;
}

/**
 * Get the mean predicted score difference.
 * @param defaultScore Predicted score to return when no evaluations exist
 * @return Mean predicted score difference
 */
float MctsValue::getScore(float defaultScore) {
  const int32_t count = getStateCount(_state.load(std::memory_order_relaxed));

  return (count != 0) ? _score.load(std::memory_order_relaxed) / count : defaultScore;
}

/**
 * Returns the lower confidence bound of the evaluation value.
 * @param color Color of the played stone
 * @param defaultValue Value to return when the evaluation count is 0
 * @return Lower confidence bound of the evaluation value
 */
float MctsValue::getValueLCB(int32_t color, float defaultValue) {
  const uint64_t state = _state.load(std::memory_order_relaxed);
  const int32_t count = getStateCount(state);
  float value = (count != 0) ? getStateValue(state) / count : defaultValue;
  float lower = 1.96f * 0.5f / std::sqrt(static_cast<float>(count + 1));

  return value - (lower * color);
}

}  // namespace deepgo
