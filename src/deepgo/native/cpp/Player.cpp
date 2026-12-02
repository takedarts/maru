#include "Player.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace deepgo {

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
Player::Player(
    InferenceProcessor* processor, int32_t threads, int32_t maxVisits,
    int32_t width, int32_t height, float komi, int32_t rule, bool superko,
    float pucbConstantInit, float pucbConstantBase, float pucbMinVisitsRate)
    : _mutex(),
      _searchCondition(),
      _updateCondition(),
      _stopCondition(),
      _waitCondition(),
      _processor(processor),
      _threadPool(threads),
      _searchThread(),
      _updateThread(),
      _nodeManager(MctsParameter(
          width, height, komi, rule, superko, pucbConstantInit, pucbConstantBase,
          pucbMinVisitsRate)),
      _root(nullptr),
      _captureds({0, 0}),
      _searchMaxVisits(std::max(maxVisits, 1)),
      _maxEvaluatingSize(0),
      _searchEqually(false),
      _searchCandidateWidth(0),
      _searchTemperature(1.0f),
      _searchNoise(0.0f),
      _runnings(0),
      _paused(false),
      _stopped(true),
      _terminated(false),
      _canceled(false),
      _evaluatingNodes(),
      _updatingNodes(0),
      _pendingCallbacks(0) {
  // Ensure the inference processor is specified before creating the root and searching
  if (processor == nullptr) {
    throw std::invalid_argument("processor must not be null.");
  }

  // Compute batch size * inference threads with a wider type to avoid overflow
  const int64_t evaluating_size =
      static_cast<int64_t>(processor->getBatchSize()) * processor->getThreadSize();

  // Ensure 5x the pending evaluation limit fits in the 32-bit integer storage
  if (evaluating_size > std::numeric_limits<int32_t>::max() / 5) {
    throw std::invalid_argument("Evaluation queue size exceeds int32 range.");
  }

  // Store the validated pending evaluation limit so the search need not recheck it
  _maxEvaluatingSize = static_cast<int32_t>(evaluating_size * 5);

  // Create the root node for the initial position and initialize it as an empty board
  _root = _nodeManager.createNode();
  _root->initialize();

  // Start the search thread after the root and search conditions are ready
  _searchThread = std::thread(&Player::_runSearch, this);

  try {
    // Start the thread that updates statistics of evaluated nodes
    _updateThread = std::thread(&Player::_runUpdate, this);
  } catch (...) {
    // If the update thread fails to start, join the already started search thread
    {
      // Set the termination request in sync with the search thread
      std::lock_guard<std::mutex> lock(_mutex);
      _terminated = true;
    }

    // Wake the waiting search thread and wait until it finishes
    _searchCondition.notify_one();
    _searchThread.join();

    // Propagate the cause of the thread start failure to the caller
    throw;
  }
}

/**
 * Destroys the player object.
 */
Player::~Player() {
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _canceled.store(true, std::memory_order_release);
    _terminated = true;
  }

  _searchCondition.notify_one();
  _updateCondition.notify_one();
  _searchThread.join();
  _updateThread.join();
}

/**
 * Initializes the state of the player object.
 * @param board Initial board to copy from; an empty board if nullptr
 * @param color Color of the initial turn
 * @throws std::invalid_argument If the board size or the turn color is invalid
 */
void Player::initialize(const Board* board, int32_t color) {
  // Invalid input must not change the ongoing search or the current game state
  const auto& parameter = _nodeManager.getParameter();

  // Only black or white is allowed as the initial turn
  if (color != COLOR_BLACK && color != COLOR_WHITE) {
    throw std::invalid_argument("Invalid initial color.");
  }

  // If an initial board is given, ensure it matches the player's board size
  if (board != nullptr &&
      (board->getWidth() != parameter.getWidth() ||
       board->getHeight() != parameter.getHeight())) {
    throw std::invalid_argument("Initial board size does not match player size.");
  }

  // Process exclusively from other game operations since the root and search state change
  std::unique_lock<std::mutex> lock(_mutex);

  // Pause the search thread
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Keep the old root until initialization completes; do not leave search paused on failure
  MctsNode* new_root = nullptr;

  try {
    // Allocate a node for the new initial position before replacing the old root
    new_root = _nodeManager.createNode();

    if (board != nullptr) {
      // Copy the board and set the previous color opposite to the turn for a history-free root
      new_root->initialize(board, -1, -1, OPPOSITE(color), 0);
    } else {
      // Without a board, first create an empty initial position with black to play
      new_root->initialize();

      // Only if white is specified, switch the turn without playing a move
      if (color != COLOR_BLACK) {
        new_root->setPreviousColor(OPPOSITE(color));
      }
    }
  } catch (...) {
    // Release the allocated new root and keep the existing root and game state
    if (new_root != nullptr) {
      _nodeManager.releaseTree(new_root);
    }

    // Clear the pause and cancel flags and notify the search thread
    _paused = false;
    _canceled.store(false, std::memory_order_release);
    _searchCondition.notify_one();

    // Propagate the cause of the initialization failure to the caller
    throw;
  }

  // Return the old search tree to the node pool so it can be reused
  MctsNode* old_root = _root;
  _root = new_root;
  _nodeManager.releaseTree(old_root);

  // Reset the captured stone counts
  _captureds = {0, 0};

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();
}

/**
 * Places a stone on the board.
 * @param move Move
 */
void Player::play(Move move) {
  std::unique_lock<std::mutex> lock(_mutex);

  // Pause the search thread
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Make the node corresponding to the played move the new root
  MctsNode* old_root = _root;

  _root = old_root->getChild(move);
  _root->copyAppearedBoardHashes(old_root);
  _root->setAsRootNode();

  // Accumulate the opponent's stones captured by this move
  if (move.getColor() == COLOR_BLACK) {
    _captureds[1] += _root->getCaptured();
  } else if (move.getColor() == COLOR_WHITE) {
    _captureds[0] += _root->getCaptured();
  }

  // Detach the new root from the old search tree and release the rest
  old_root->removeChild(move);
  _nodeManager.releaseTree(old_root);

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();
}

/**
 * Get the number of captured stones of the specified color.
 * @param color Stone color
 * @return Number of captured stones
 */
int32_t Player::getCaptured(int32_t color) {
  std::lock_guard<std::mutex> lock(_mutex);

  if (color == COLOR_BLACK) {
    return _captureds[0];
  } else if (color == COLOR_WHITE) {
    return _captureds[1];
  } else {
    return 0;
  }
}

/**
 * Get the pass candidate move.
 * @return Pass candidate move
 */
Candidate Player::getPassCandidate() {
  // Create a pass node
  // Create an unevaluated node that is not associated with the root node
  // No need to pause the search thread as it does not affect other searches
  Move pass_move;
  MctsNode* pass_node;

  {
    std::unique_lock<std::mutex> lock(_mutex);

    pass_move = Move::createPassMove(_root->getNextColor());
    pass_node = _root->getChild(pass_move);
  }

  // Evaluate the pass node synchronously if it has not been evaluated
  _evaluateNode(pass_node);

  // Get the node value and create a candidate move object
  Candidate candidate(
      pass_move, 1, 0.0, pass_node->getNodeValue(), pass_node->getNodeScore(),
      std::vector<Move>(), pass_node->getTerritories());

  return candidate;
}

/**
 * Get the root node's predicted territories.
 * @param territories Array receiving predicted territories
 */
void Player::getPredictedTerritories(float* territories) {
  std::unique_lock<std::mutex> lock(_mutex);

  // To avoid races with root replacement and evaluation,
  // pause the search
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Evaluate the root synchronously if it has not been evaluated
  _evaluateNode(_root);

  // Copy the root's predicted territories with settled territories applied
  const std::array<float, MODEL_TERRITORY_SIZE> predicted_territories = _root->getTerritories();
  std::copy(predicted_territories.begin(), predicted_territories.end(), territories);

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();
}

/**
 * Get the root node's predicted score difference.
 * @return Predicted score difference from Black's perspective
 */
float Player::getPredictedScore() {
  std::unique_lock<std::mutex> lock(_mutex);

  // To avoid races with root replacement and evaluation,
  // pause the search
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Evaluate the root synchronously if it has not been evaluated
  _evaluateNode(_root);

  // Get the root node's predicted score difference
  float score = _root->getNodeScore();

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();

  return score;
}

/**
 * Starts the board evaluation.
 * @param color Turn to search (the current turn if COLOR_EMPTY)
 * @param equally True to distribute visits equally
 * @param width Search width of candidate moves
 * @param temperature Temperature parameter of the search
 * @param noise Strength of the Gumbel noise
 * @throws std::invalid_argument If the color is invalid or temperature/noise is non-finite
 */
void Player::startEvaluation(
    int32_t color, bool equally, int32_t width, float temperature, float noise) {
  // An invalid color must not touch the ongoing search or the game state
  if (color != COLOR_EMPTY && color != COLOR_BLACK && color != COLOR_WHITE) {
    throw std::invalid_argument("Invalid search color.");
  }

  // Validate and adjust the search conditions once on entry
  if (!std::isfinite(temperature) || !std::isfinite(noise)) {
    throw std::invalid_argument("Search temperature and noise must be finite.");
  }
  temperature = std::max(temperature, 1e-3f);
  noise = std::max(noise, 0.0f);
  width = std::max(width, 0);

  // Acquire the lock for synchronization
  std::unique_lock<std::mutex> lock(_mutex);

  // Pause the running search to update all search conditions at once
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  try {
    // Keep the accumulated information for re-search if the turn is the same or unspecified
    if (color != COLOR_EMPTY && color != _root->getNextColor()) {
      _root->setPreviousColor(OPPOSITE(color));
    }

  // Update the conditions to be used in subsequent searches
    _searchEqually = equally;
    _searchCandidateWidth = width;
    _searchTemperature = temperature;
    _searchNoise = noise;
    _stopped = false;
  } catch (...) {
    // Stop instead of resuming the search after a failed reset and propagate the exception
    _stopped = true;
    _paused = false;
    _canceled.store(false, std::memory_order_release);
    _searchCondition.notify_one();
    throw;
  }

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();
}

/**
 * Waits until the specified search conditions are satisfied.
 * @param visits Number of visits
 * @param timelimit Time limit
 * @param stop True to stop the search
 * @throws std::invalid_argument If the time limit is non-finite
 */
void Player::waitEvaluation(int32_t visits, float timelimit, bool stop) {
  // Clamp the external wait time to a range that converts safely to milliseconds
  if (!std::isfinite(timelimit)) {
    throw std::invalid_argument("timelimit must be finite.");
  }
  timelimit = std::clamp(timelimit, 0.0f, 2147482.0f);
  visits = std::max(visits, 0);
  std::unique_lock<std::mutex> lock(_mutex);

  // Wait for the first evaluation
  if (visits > 0) {
    _waitCondition.wait(lock, [this]() {
      return _root->getVisits() > 0;
    });
  }

  // Wait until one of the following conditions is satisfied
  // [Condition 1] The requested number of visits is reached
  // [Condition 2] A candidate exceeds 60% of the requested visits
  // [Condition 3] The specified time has elapsed
  // [Condition 4] The maximum visit count is reached
  std::chrono::milliseconds timeout(static_cast<int32_t>(timelimit * 1000.0f));

  _waitCondition.wait_for(lock, timeout, [this, visits]() {
    if (_root->getVisits() >= _searchMaxVisits) {
      return true;
    } else if (_root->getVisits() >= visits) {
      return true;
    } else if (_root->getPvVisits() > static_cast<float>(visits) * 0.6f) {
      return true;
    } else {
      return false;
    }
  });

  // Set the stop flag if a stop state has been requested
  _stopped = _stopped || stop;
}

/**
 * Get the list of candidate moves.
 * @return List of candidate moves
 */
std::vector<Candidate> Player::getCandidates() {
  std::unique_lock<std::mutex> lock(_mutex);

  // Pause the thread
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Create a list of candidate moves
  std::vector<Candidate> candidates;

  for (MctsNode* node : _root->getChildren()) {
    candidates.emplace_back(node);
  }

  // If there are no candidates, add a move from the Policy Network
  if (candidates.empty()) {
    Move move = _root->getPolicyMove();

    if (!move.isPass()) {
      candidates.emplace_back(
          move, 0, 1.0f, _root->getMctsValue(), _root->getMctsScore(),
          std::vector<Move>(), _root->getTerritories());
    }
  }

  // Resume the search thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();

  return candidates;
}

/**
 * Gets the color of the next stone.
 * @return Stone color
 */
int32_t Player::getColor() {
  std::lock_guard<std::mutex> lock(_mutex);
  return _root->getNextColor();
}

/**
 * Checks whether the arrangement appears in the current position or the game history.
 * @param board const Board*: Board to compare (turn and superko setting are not compared)
 * @return bool: True if a position with the same arrangement exists
 * @throws std::invalid_argument If the board is nullptr
 */
bool Player::isRepeatedBoard(const Board* board) {
  // Prevent root replacement and history updates, and query without changing the search
  std::lock_guard<std::mutex> lock(_mutex);
  return _root->isRepeatedBoard(board);
}

/**
 * Copy the board state to the specified board object.
 * @param board Destination board object
 */
void Player::copyBoardTo(Board* board) {
  std::lock_guard<std::mutex> lock(_mutex);

  // Copy the board without racing with root replacement
  board->copyFrom(&_root->getBoard());
}

/**
 * Gets the string representation of the player object.
 * @return String representation of the player object
 */
std::string Player::toString() {
  std::unique_lock<std::mutex> lock(_mutex);
  std::stringstream ss;

  // Pause the thread
  _paused = true;
  _canceled.store(true, std::memory_order_release);
  _stopCondition.wait(lock, [this]() {
    return _isSearchIdle();
  });

  // Convert the board state to a string
  ss << "--- Board ---" << std::endl
     << _root->getBoard() << std::endl;

  // Convert the current state to a string by traversing the search tree depth-first
  std::vector<std::pair<MctsNode*, std::string>> stack = {{_root, ""}};

  while (!stack.empty()) {
    MctsNode* current = stack.back().first;
    std::string prefix = stack.back().second;
    stack.pop_back();

    // Get the parent's child count for PUCB minimum-visit checks
    MctsNode* parent = current->getParent();
    int32_t children_size = (parent == nullptr)
                                ? 1
                                : static_cast<int32_t>(parent->getChildren().size());
    std::pair<bool, float> pucb_priority = current->getPriorityByPUCB(
        _root->getVisits(), children_size);

    ss << prefix
       << "Move=(" << current->getMove() << ")"
       << ", Visits=" << current->getVisits()
       << ", Value=" << std::setprecision(4) << current->getMctsValue()
       << ", Score=" << std::setprecision(4) << current->getMctsScore()
       << ", Policy=" << std::setprecision(4) << current->getProbability()
       << ", PUCB=" << std::setprecision(4) << pucb_priority.second
       << std::endl;

    std::vector<MctsNode*> children = current->getChildren();

    // Output in depth-first order, representing parent-child relationships with indentation
    for (auto it = children.rbegin(); it != children.rend(); ++it) {
      stack.emplace_back(*it, prefix + "  ");
    }
  }

  // Resume the thread
  _paused = false;
  _canceled.store(false, std::memory_order_release);
  _searchCondition.notify_one();

  return ss.str();
}

/**
 * Returns true when both searching and node updates are idle.
 * Nodes are still referenced by inference threads after being evaluated, so
 * all inference request callbacks must also have completed.
 * The caller must hold _mutex.
 * @return True when both searching and node updates are idle
 */
bool Player::_isSearchIdle() const {
  return _runnings == 0 && _evaluatingNodes.empty() && _updatingNodes == 0 &&
         _pendingCallbacks.load(std::memory_order_relaxed) == 0;
}

/**
 * Evaluate the specified node synchronously if it has not been evaluated.
 * @param node Node to evaluate
 */
void Player::_evaluateNode(MctsNode* node) {
  // Skip inference if the node has already been evaluated
  if (node->isEvaluated()) {
    return;
  }

  // Protect the completion flag update and the wait condition with the same lock
  std::mutex mutex;
  std::condition_variable cv;
  bool completed = false;

  // Submit outside the lock because a cache hit invokes the callback synchronously
  _processor->submit(node, [&mutex, &cv, &completed](MctsNode*) {
    std::lock_guard<std::mutex> lock(mutex);
    completed = true;
    // Complete the notification before the waiter destroys the sync objects
    cv.notify_one();
  });

  // Detect completion before waiting via a flag to avoid missed notifications
  std::unique_lock<std::mutex> lock(mutex);
  cv.wait(lock, [&completed] {
    return completed;
  });
}

/**
 * Launches the search process.
 */
void Player::_runSearch() {
  while (true) {
    {
      std::unique_lock<std::mutex> lock(_mutex);

      // Wait until the search process becomes executable
      // Conditions for the search process to become executable are one of the following:
      // - [Stop] Termination is requested, no running threads, and no nodes being evaluated
      // - [Search] Neither termination, stop request, nor pause request is active,
      //   the number of running threads is less than the thread pool size,
      //   the number of evaluating nodes is less than the maximum, and visits are below the maximum
      _searchCondition.wait(lock, [this]() {
        if (_terminated && _isSearchIdle()) {
          return true;
        } else if (
            !_terminated && !_stopped && !_paused &&
            _runnings < _threadPool.getSize() &&
            _evaluatingNodes.size() < static_cast<size_t>(_maxEvaluatingSize) &&
            _root->getVisits() < _searchMaxVisits) {
          return true;
        } else {
          return false;
        }
      });

      // If the stop condition is met, exit the loop
      if (_terminated && _isSearchIdle()) {
        break;
      }

      // Otherwise, execute the search process
      _runnings += 1;
    }

    // Submit the search tree expansion process to the thread pool
    _threadPool.submit([this]() {
      _runExpand();

      {
        std::unique_lock<std::mutex> lock(_mutex);
        _runnings -= 1;
      }

      _searchCondition.notify_one();
      _updateCondition.notify_one();
      _stopCondition.notify_all();
    });
  }
}

/**
 * Expands the search tree.
 */
void Player::_runExpand() {
  // Copy the search settings to local variables
  bool search_equally = _searchEqually;
  int32_t search_width = _searchCandidateWidth;
  float search_temperature = _searchTemperature;
  float search_noise = _searchNoise;

  // Start the search from the root node
  // Traverse the search tree while getting the next node to evaluate
  MctsNode* node = nullptr;
  MctsNode* next_node = _root;

  while (true) {
    // Get the next node to evaluate
    node = next_node;
    next_node = node->pickupNextNode(
        search_equally, search_width, search_temperature, search_noise,
        [this]() { return _canceled.load(std::memory_order_acquire); });

    // If the search is canceled, end the search
    if (next_node == nullptr) {
      return;
    }

    // If there is no next node to evaluate, proceed to node evaluation
    if (next_node == node) {
      break;
    }

    // Update the search settings
    search_equally = false;
    search_width = 0;
    search_temperature = 1.0f;
    search_noise = 0.0f;
  }

  // If not yet evaluated
  if (!node->isEvaluated()) {
    // Submit the node to the inference model for board evaluation
    // Increment the pending count before submission so nothing is freed before the callback
    _pendingCallbacks.fetch_add(1, std::memory_order_relaxed);

    _processor->submit(node, [this](MctsNode*) {
      // Do everything under the lock since the player may be destroyed after it is released
      std::unique_lock<std::mutex> lock(_mutex);

      _pendingCallbacks.fetch_sub(1, std::memory_order_relaxed);
      _updateCondition.notify_one();

      // If the last callback satisfies the stop condition, also notify the stop waiters
      if (_isSearchIdle()) {
        _searchCondition.notify_one();
        _stopCondition.notify_all();
      }
    });
  }

  // Add the node to the list of nodes being evaluated
  {
    std::unique_lock<std::mutex> lock(_mutex);
    _evaluatingNodes.push(node);
    _updateCondition.notify_one();

    // Notify visit updates by pickupNextNode() under the same lock as the waiters
    // Prevent notifications from being lost between the check and the wait
    _waitCondition.notify_all();
  }
}

/**
 * Updates node states.
 */
void Player::_runUpdate() {
  while (true) {
    std::vector<MctsNode*> finished_nodes;

    {
      std::unique_lock<std::mutex> lock(_mutex);

      // Wait until the update process becomes executable
      // Conditions for the update process to become executable are one of the following:
      // - [Stop] Termination is requested, no running threads, and no nodes being evaluated.
      // - [Evaluate] There are nodes being evaluated and the evaluation of the front node is
      // complete
      _updateCondition.wait(lock, [this]() {
        if (_terminated && _isSearchIdle()) {
          return true;
        } else if (!_evaluatingNodes.empty() && _evaluatingNodes.front()->isEvaluated()) {
          return true;
        } else {
          return false;
        }
      });

      // If the stop condition is met, exit the loop
      if (_terminated && _isSearchIdle()) {
        break;
      }

      // Retrieve evaluated nodes
      while (!_evaluatingNodes.empty() && _evaluatingNodes.front()->isEvaluated()) {
        finished_nodes.push_back(_evaluatingNodes.front());
        _evaluatingNodes.pop();
      }

      // Allow shutdown to observe ongoing updates even when the queue is empty
      _updatingNodes += static_cast<int32_t>(finished_nodes.size());
    }

    // Propagate evaluated nodes' values and predicted scores to their ancestors
    for (MctsNode* node : finished_nodes) {
      float mcts_value = node->getNodeValue();
      float mcts_score = node->getNodeScore();
      MctsNode* current_node = node;

      while (current_node != nullptr) {
        current_node->updateMctsValue(mcts_value, mcts_score);
        current_node = current_node->getParent();
      }
    }

    {
      std::unique_lock<std::mutex> lock(_mutex);

      // Record completion of all statistics updates for the retrieved nodes
      _updatingNodes -= static_cast<int32_t>(finished_nodes.size());
    }

    // Notify the search process
    _searchCondition.notify_one();
    _stopCondition.notify_all();
  }
}

}  // namespace deepgo
