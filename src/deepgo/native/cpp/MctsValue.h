#pragma once

#include <atomic>
#include <cstdint>

namespace deepgo {

/**
 * Class managing MCTS evaluations and predicted score differences.
 * Accessed by many threads during search, so it is updated and read without locks.
 */
class MctsValue {
 public:
  /**
   * Creates an evaluation value object.
   */
  MctsValue();

  /**
   * Copies an evaluation value object.
   * @param other Source object to copy from
   */
  MctsValue(const MctsValue& other);

  /**
   * Reset the evaluation and predicted score difference.
   */
  void reset();

  /**
   * Update the evaluation and predicted score difference.
   * @param value Evaluation value
   * @param score Predicted score difference
   */
  void update(float value, float score);

  /**
   * Returns the average evaluation value.
   * @param defaultValue Value to return when the evaluation count is 0
   * @return Average evaluation value
   */
  float getValue(float defaultValue);

  /**
   * Get the mean predicted score difference.
   * @param defaultScore Predicted score to return when no evaluations exist
   * @return Mean predicted score difference
   */
  float getScore(float defaultScore);

  /**
   * Returns the lower confidence bound of the evaluation value.
   * @param color Color of the played stone
   * @param defaultValue Value to return when the evaluation count is 0
   * @return Lower confidence bound of the evaluation value
   */
  float getValueLCB(int32_t color, float defaultValue);

 private:
  /**
   * Packed value of the evaluation count (upper 32 bits) and the value sum (lower 32 bits).
   * Kept in one variable so the two values used for the average are updated together.
   */
  std::atomic<uint64_t> _state;

  /**
   * Sum of predicted score differences.
   * Updated separately from the count, so averages during search may be off by one update.
   */
  std::atomic<float> _score;
};

}  // namespace deepgo
