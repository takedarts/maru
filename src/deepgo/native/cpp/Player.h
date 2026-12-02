#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "Board.h"
#include "Candidate.h"
#include "Config.h"
#include "InferenceProcessor.h"
#include "MctsManager.h"
#include "MctsNode.h"
#include "ThreadPool.h"

namespace deepgo {

/**
 * A class representing a player that manages game progression.
 */
class Player {
 public:
  /**
   * Creates a player object.
   * @param processor Object that executes inference
   * @param threads Number of threads (less than 1 becomes 1)
   * @param maxVisits Maximum number of visits (less than 1 becomes 1)
   * @param width Board width
   * @param height Board height
   * @param komi Komi value
   * @param rule Win/loss determination rule
   * @param superko True if the superko rule is applied
   * @param pucbConstantInit Initial PUCB constant (negative becomes 0; non-finite rejected)
   * @param pucbConstantBase PUCB constant base (0 or less becomes 1; non-finite rejected)
   * @param pucbMinVisitsRate Minimum visits rate (negative becomes 0; non-finite rejected)
   * @throws std::invalid_argument If settings, the processor or the pending limit is invalid
   */
  Player(
      InferenceProcessor* processor, int32_t threads, int32_t maxVisits,
      int32_t width, int32_t height, float komi, int32_t rule, bool superko,
      float pucbConstantInit, float pucbConstantBase, float pucbMinVisitsRate);

  /**
   * Destroys the player object.
   */
  virtual ~Player();

  /**
   * Initializes the state of the player object.
   * @param board Initial board to copy from; an empty board if nullptr
   * @param color Color of the initial turn
   * @throws std::invalid_argument If the board size or the turn color is invalid
   */
  void initialize(const Board* board = nullptr, int32_t color = COLOR_BLACK);

  /**
   * Places a stone on the board.
   * @param move Move
   */
  void play(Move move);

  /**
   * Get the number of captured stones of the specified color.
   * @param color Stone color
   * @return Number of captured stones
   */
  int32_t getCaptured(int32_t color);

  /**
   * Get the pass candidate move.
   * @return Pass candidate move
   */
  Candidate getPassCandidate();

  /**
   * Get the root node's predicted territories.
   * @param territories Array receiving predicted territories
   */
  void getPredictedTerritories(float* territories);

  /**
   * Get the root node's predicted score difference.
   * @return Predicted score difference from Black's perspective
   */
  float getPredictedScore();

  /**
   * Starts the board evaluation.
   * @param color Turn to search (the current turn if COLOR_EMPTY)
   * @param equally True to distribute visits equally
   * @param width Search width of candidate moves
   * @param temperature Temperature parameter of the search
   * @param noise Strength of the Gumbel noise
   * @throws std::invalid_argument If the color is invalid or temperature/noise is non-finite
   */
  void startEvaluation(
      int32_t color, bool equally, int32_t width, float temperature, float noise);

  /**
   * Waits until the specified search conditions are satisfied.
   * @param visits Number of visits
   * @param timelimit Time limit
   * @param stop True to stop the search
   * @throws std::invalid_argument If the time limit is non-finite
   */
  void waitEvaluation(int32_t visits, float timelimit, bool stop);

  /**
   * Get the list of candidate moves.
   * @return List of candidate moves
   */
  std::vector<Candidate> getCandidates();

  /**
   * Gets the color of the next stone.
   * @return Stone color
   */
  int32_t getColor();

  /**
   * Checks whether the arrangement appears in the current position or the game history.
   * @param board const Board*: Board to compare (turn and superko setting are not compared)
   * @return bool: True if a position with the same arrangement exists
   * @throws std::invalid_argument If the board is nullptr
   */
  bool isRepeatedBoard(const Board* board);

  /**
   * Copy the board state to the specified board object.
   * @param board Destination board object
   */
  void copyBoardTo(Board* board);

  /**
   * Gets the string representation of the player object.
   * @return String representation of the player object
   */
  std::string toString();

 private:
  /**
   * Synchronization object.
   */
  std::mutex _mutex;

  /**
   * Condition variable to trigger search.
   */
  std::condition_variable _searchCondition;

  /**
   * Condition variable to trigger node update processing.
   */
  std::condition_variable _updateCondition;

  /**
   * Condition variable to wait for search termination.
   */
  std::condition_variable _stopCondition;

  /**
   * Condition variable for waiting until the requested visit count is reached.
   */
  std::condition_variable _waitCondition;

  /**
   * Object that executes inference.
   */
  InferenceProcessor* _processor;

  /**
   * Thread management object.
   */
  ThreadPool _threadPool;

  /**
   * Search management thread.
   */
  std::thread _searchThread;

  /**
   * Update management thread.
   */
  std::thread _updateThread;

  /**
   * Object that manages search nodes.
   */
  MctsManager _nodeManager;

  /**
   * Root node.
   */
  MctsNode* _root;

  /**
   * Captured stone counts by color (Black, White).
   */
  std::array<int32_t, 2> _captureds;

  /**
   * Maximum number of visits.
   */
  int32_t _searchMaxVisits;

  /**
   * Upper limit of pending evaluation nodes, validated at construction.
   */
  int32_t _maxEvaluatingSize;

  /**
   * true to distribute search counts equally.
   */
  bool _searchEqually;

  /**
   * Search width for candidate moves.
   */
  int32_t _searchCandidateWidth;

  /**
   * Temperature parameter for search.
   */
  float _searchTemperature;

  /**
   * Strength of Gumbel noise for search.
   */
  float _searchNoise;

  /**
   * Number of running threads.
   */
  int32_t _runnings;

  /**
   * true if search is paused.
   */
  bool _paused;

  /**
   * true if search is stopped.
   */
  bool _stopped;

  /**
   * true if search has terminated.
   */
  bool _terminated;

  /**
   * true if search is canceled.
   */
  std::atomic<bool> _canceled;

  /**
   * Nodes awaiting evaluation.
   */
  std::queue<MctsNode*> _evaluatingNodes;

  /**
   * Number of nodes whose statistics are being updated after removal from the evaluation queue.
   */
  int32_t _updatingNodes;

  /**
   * Number of inference requests submitted by the search whose callbacks are not done.
   * Incremented before submission and decremented while holding _mutex.
   */
  std::atomic<int32_t> _pendingCallbacks;

  /**
   * Returns true when both searching and node updates are idle.
   * all inference request callbacks must also have completed.
   * The caller must hold _mutex.
   * @return True when both searching and node updates are idle
   */
  bool _isSearchIdle() const;

  /**
   * Evaluate the specified node synchronously if it has not been evaluated.
   * @param node Node to evaluate
   */
  void _evaluateNode(MctsNode* node);

  /**
   * Launches the search process.
   */
  void _runSearch();

  /**
   * Expands the search tree.
   */
  void _runExpand();

  /**
   * Updates node states.
   */
  void _runUpdate();
};

}  // namespace deepgo
