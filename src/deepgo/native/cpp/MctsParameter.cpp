#include "MctsParameter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "Config.h"

namespace deepgo {

/**
 * Creates a parameter object.
 * @param width Board width (from 2 to the model board size)
 * @param height Board height (from 2 to the model board size)
 * @param komi Initial komi (finite and within the fixed-point range)
 * @param rule Win/loss determination rule
 * @param superko True if the superko rule is applied
 * @param pucbConstantInit Initial PUCB constant (negative becomes 0; non-finite rejected)
 * @param pucbConstantBase PUCB constant base (0 or less becomes 1; non-finite rejected)
 * @param pucbMinVisitsRate Minimum visits rate (negative becomes 0; non-finite rejected)
 * @throws std::invalid_argument If a value is non-finite or the game settings are invalid
 */
MctsParameter::MctsParameter(
    int32_t width, int32_t height, float komi, int32_t rule, bool superko,
    float pucbConstantInit, float pucbConstantBase, float pucbMinVisitsRate)
    : _width(width),
      _height(height),
      _komi(komi),
      _rule(rule),
      _superko(superko),
      _pucbConstantInit(std::max(pucbConstantInit, 0.0f)),
      _pucbConstantBase(pucbConstantBase > 0.0f ? pucbConstantBase : 1.0f),
      _pucbMinVisitsRate(std::max(pucbMinVisitsRate, 0.0f)) {
  // Validate finiteness of the original arguments so clamping does not hide bad values
  if (!std::isfinite(pucbConstantInit) || !std::isfinite(pucbConstantBase) ||
      !std::isfinite(pucbMinVisitsRate)) {
    throw std::invalid_argument("PUCB parameters must be finite.");
  }

  // Fix the dimensions here so search nodes do not have to revalidate them
  if (width < 2 || width > MODEL_BOARD_SIZE || height < 2 || height > MODEL_BOARD_SIZE) {
    throw std::invalid_argument("Board dimensions are outside the supported range.");
  }

  // Leave room for on-board moves under Japanese rules in the fixed-point range
  constexpr float MAX_INITIAL_KOMI =
      (std::numeric_limits<int32_t>::max() / MODEL_VALUE_SCALE - 1) * 10.0f -
      MODEL_BOARD_SIZE * MODEL_BOARD_SIZE;

  // Prevent non-finite and out-of-range values when converting komi to an integer
  if (!std::isfinite(komi) || std::abs(komi) > MAX_INITIAL_KOMI) {
    throw std::invalid_argument("komi is outside the supported finite range.");
  }

  // Do not interpret an undefined rule as another rule
  if (rule != RULE_CH && rule != RULE_JP && rule != RULE_COM) {
    throw std::invalid_argument("Unknown game rule.");
  }
}

/**
 * Returns the board width.
 * @return Board width
 */
int32_t MctsParameter::getWidth() const {
  return _width;
}

/**
 * Returns the board height.
 * @return Board height
 */
int32_t MctsParameter::getHeight() const {
  return _height;
}

/**
 * Returns the komi value.
 * @return Komi value
 */
float MctsParameter::getKomi() const {
  return _komi;
}

/**
 * Returns the win/loss determination rule.
 * @return Win/loss determination rule
 */
int32_t MctsParameter::getRule() const {
  return _rule;
}

/**
 * Returns true if the superko rule is applied.
 * @return True if the superko rule is applied
 */
bool MctsParameter::getSuperko() const {
  return _superko;
}

/**
 * Returns the initial value of the constant multiplied by the PUCB confidence bound.
 * @return Initial value of the constant multiplied by the PUCB confidence bound
 */
float MctsParameter::getPucbConstantInit() const {
  return _pucbConstantInit;
}

/**
 * Returns the incremental value of the constant multiplied by the PUCB confidence bound.
 * @return Incremental value of the constant multiplied by the PUCB confidence bound
 */
float MctsParameter::getPucbConstantBase() const {
  return _pucbConstantBase;
}

/**
 * Return the minimum child visit ratio prioritized by PUCB.
 * @return Minimum child visit ratio prioritized by PUCB
 */
float MctsParameter::getPucbMinVisitsRate() const {
  return _pucbMinVisitsRate;
}

}  // namespace deepgo
