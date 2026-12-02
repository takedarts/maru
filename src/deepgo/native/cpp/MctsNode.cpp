#include "MctsNode.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>

#include "MctsManager.h"

namespace deepgo {

// Thread-local random number generators used for
// policy sampling and Gumbel noise during search
thread_local static std::random_device random_seed_gen;
thread_local static std::default_random_engine random_engine(random_seed_gen());

/**
 * Terms of the PUCB calculation shared among child nodes.
 */
struct PucbTerms {
  /**
   * Coefficient of the PUCB exploration term.
   */
  float cPucb;

  /**
   * Square root of the parent node's total visits.
   */
  float sqrtTotalVisits;

  /**
   * Minimum visits (the condition holds if visits are below this value).
   */
  float minVisits;
};

/**
 * Computes the PUCB terms shared among child nodes from the parent node's information.
 * @param parameter Search parameters
 * @param totalVisits Total visits of the parent node
 * @param childrenSize Number of child nodes of the parent (1 or more)
 * @return Terms shared among the child nodes
 */
static PucbTerms calculatePucbTerms(
    const MctsParameter& parameter, int32_t totalVisits, int32_t childrenSize) {
  float pucb_constant_base = parameter.getPucbConstantBase();
  float pucb_constant_init = parameter.getPucbConstantInit();
  float pucb_min_visits_rate = parameter.getPucbMinVisitsRate();

  // Compute the PUCB coefficient that grows with the number of visits
  float c_pucb_inc = std::log((1 + totalVisits + pucb_constant_base) / pucb_constant_base);
  float c_pucb = pucb_constant_init * (1.0f + c_pucb_inc);

  // Compute the square root of visits and the minimum visits from the average
  float sqrt_total_visits = std::sqrt(static_cast<float>(totalVisits));
  float avg_visits = static_cast<float>(totalVisits) / static_cast<float>(childrenSize);
  float min_visits = avg_visits * pucb_min_visits_rate;

  return PucbTerms{c_pucb, sqrt_total_visits, min_visits};
}

/**
 * Creates a search node object.
 * @param manager Node management object
 */
MctsNode::MctsNode(MctsManager* manager)
    : _mutex(),
      _condition(),
      _manager(manager),
      _board(
          manager->getParameter().getWidth(),
          manager->getParameter().getHeight()),
      _move(Move::createPassMove(COLOR_WHITE)),
      _komi(manager->getParameter().getKomi()),
      _captured(0),
      _passed(0),
      _probability(0.0f),
      _evaluating(false),
      _evaluated(false),
      _nodeValue(0.0f),
      _nodeScore(0.0f),
      _policies(),
      _parent(nullptr),
      _children(),
      _appearedBoardHashes(),
      _visits(0),
      _pvVisits(0),
      _mctsValue(),
      _mctsSelects(0),
      _mctsProceeds(0),
      _waitingPolicies(),
      _waitingMoves(),
      _used(false) {
}

/**
 * Initializes this as an initial board node.
 */
void MctsNode::initialize() {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  _resetNode();
  _board.clear();
  _move = Move::createPassMove(COLOR_WHITE);
  _komi = _manager->getParameter().getKomi();
  _captured = 0;
  _passed = 0;

  // Precompute area and ladder information so inference can use the board without copying
  _board.updateStatus();
}

/**
 * Initializes this as an initial board node.
 * @param board Board state
 * @param x X coordinate of the move
 * @param y Y coordinate of the move
 * @param previousColor Color of the last played stone
 * @param captured Number of captured stones
 */
void MctsNode::initialize(
    const Board* board, int x, int y, int32_t previousColor, int32_t captured) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  _resetNode();
  _board.copyFrom(board);
  _move = Move(x, y, previousColor);
  _komi = _manager->getParameter().getKomi();
  _captured = captured;
  _passed = 0;

  // Precompute area and ladder information so inference can use the board without copying
  _board.updateStatus();
}

/**
 * Applies an inference result.
 * Without superko, a repeated arrangement and turn is a drawn leaf, except for root and passes.
 * @param result Inference result
 */
void MctsNode::applyInferenceResult(const InferenceResult& result) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // Starting from the parent, look for past positions with the same arrangement and turn
  // The root and passes are not treated as terminal by repetition
  bool is_repeated =
      !getSuperko() && _parent != nullptr && !_move.isPass() &&
      _parent->_isRepeatedBoard(BoardHash(&_board, getNextColor()));

  // Treat a repeated position as a draw; otherwise use the inference result
  _nodeValue = is_repeated ? 0.0f : result.getValue();

  // Update predicted territory probabilities
  _territories = result.getTerritories();

  // For pass positions, set the predicted score from predicted territories
  // Otherwise, use the model output for the predicted score difference
  _nodeScore = (_passed > 0) ? _calculateScoreFromTerritories() : result.getScore();

  // Update the list of predicted move probabilities
  _policies.clear();

  // Repeated positions and non-root positions after two or more passes are leaf nodes
  // For the root position, create candidates when it is reevaluated
  if (!is_repeated && (_passed < 2 || _parent == nullptr)) {
    // Build a candidate list excluding superko moves
    const auto& result_policies = result.getPolicies();
    const bool superko = getSuperko();
    std::vector<std::pair<Move, float>> filtered_policies;

    // When applying superko, collect the hash values of this node and its ancestors and
    // the root node once before looping over the candidate moves
    std::unordered_set<uint64_t> ancestor_hashes;
    const MctsNode* root_node = this;

    if (superko) {
      for (const MctsNode* node = this; node != nullptr; node = node->_parent) {
        ancestor_hashes.insert(node->_board._hash);
        root_node = node;
      }
    }

    filtered_policies.reserve(result_policies.size());

    for (const auto& policy : result_policies) {
      // Skip the check when superko is not applied and for passes
      if (!superko || policy.first.isPass()) {
        filtered_policies.push_back(policy);
        continue;
      }

      // Create the hash key after applying the candidate move without copying the board
      BoardHash black_hash(&_board, policy.first, COLOR_BLACK);
      BoardHash white_hash(&_board, policy.first, COLOR_WHITE);

      // Search positions that appeared before the root with both black and white to play
      const auto& appeared_hashes = root_node->_appearedBoardHashes;
      bool repeated =
          appeared_hashes.find(black_hash) != appeared_hashes.end() ||
          appeared_hashes.find(white_hash) != appeared_hashes.end();

      // Fully compare the arrangement only if the hash matches an ancestor node
      if (!repeated && ancestor_hashes.count(black_hash.getHash()) != 0) {
        repeated = _isRepeatedBoard(black_hash) || _isRepeatedBoard(white_hash);
      }

      // Do not register candidate moves that lead to an existing arrangement
      if (repeated) {
        continue;
      }

      filtered_policies.push_back(policy);
    }

    // Check whether any non-pass candidates exist
    bool has_move = std::any_of(
        filtered_policies.begin(), filtered_policies.end(),
        [](const auto& policy) { return !policy.first.isPass(); });

    // Exclude passes if on-board candidates exist under rules other than Japanese
    if (getRule() != RULE_JP && has_move) {
      std::erase_if(filtered_policies, [](const auto& policy) {
        return policy.first.isPass();
      });
    }

    // Compute move probabilities only if candidates remain
    if (filtered_policies.size() > 0) {
      // Compute the sum of the candidate move probabilities
      // Tiny smoothing normalizes to a uniform distribution without branching if all are 0
      constexpr float PROBABILITY_SMOOTHING = std::numeric_limits<float>::min();
      float total_probability =
          PROBABILITY_SMOOTHING * static_cast<float>(filtered_policies.size());

      for (const auto& policy : filtered_policies) {
        total_probability += policy.second;
      }

      // Normalize and register the candidate move probabilities
      for (const auto& policy : filtered_policies) {
        float probability =
            (policy.second + PROBABILITY_SMOOTHING) / total_probability;

        _policies.emplace_back(policy.first, probability);
      }
    }
  }

  // Mark as evaluated only after all results are stored
  _evaluating = false;
  _evaluated.store(true, std::memory_order_release);

  // Notify threads waiting for evaluation to complete
  _condition.notify_all();
}

/**
 * Gets the next node to evaluate.
 * Returns this node if there is no next node to evaluate.
 * Returns nullptr if the search is canceled.
 * @param equally True if search count should be equally distributed
 * @param width Search width
 * @param temperature Temperature parameter for search
 * @param noise Strength of Gumbel noise
 * @param isCanceled Function that returns true if the search is canceled
 * @return Next node to evaluate
 */
MctsNode* MctsNode::pickupNextNode(
    bool equally, int32_t width, float temperature, float noise,
    std::function<bool()> isCanceled) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // If this node is being evaluated, wait for evaluation to complete
  if (_evaluating) {
    _condition.wait(lock, [this] { return !_evaluating; });
  }

  // Increment the visit count `_mctsProceeds`
  // For root nodes, increment `_mctsSelects` for itself
  _mctsProceeds.fetch_add(1, std::memory_order_relaxed);

  if (_parent == nullptr) {
    _mctsSelects.fetch_add(1, std::memory_order_relaxed);
  }

  // If this node has already been evaluated, find the next node to evaluate
  if (_evaluated) {
    // If the search is canceled
    if (isCanceled()) {
      // The variable `_mctsSelects` and `_mctsProceeds` have already been incremented
      // Cancel the changes in these variables for this node and parent nodes
      MctsNode* current_node = this;

      while (current_node != nullptr) {
        current_node->_mctsSelects.fetch_sub(1, std::memory_order_relaxed);
        current_node->_mctsProceeds.fetch_sub(1, std::memory_order_relaxed);
        current_node = current_node->_parent;
      }

      // Return nullptr when search is canceled
      return nullptr;
    }

    // If there is a next node to evaluate, return it
    if (!_policies.empty()) {
      return _pickupNextNode(equally, width, temperature, noise);
    }

    // Increment the search count because this is a leaf node
    MctsNode* current_node = this;

    while (current_node != nullptr) {
      current_node->_incrementVisits();
      current_node = current_node->_parent;
    }

    return this;
  }

  // Increment the search counts of this node and its ancestors
  MctsNode* current_node = this;

  while (current_node != nullptr) {
    current_node->_incrementVisits();
    current_node = current_node->_parent;
  }

  // Mark this node as being evaluated
  _evaluating = true;

  return this;
}

/**
 * Sets this node as the root node.
 * Detach the parent and reset evaluation and statistics when needed.
 */
void MctsNode::setAsRootNode() {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // Detach the parent and reset the move probability
  _parent = nullptr;
  _probability = 1.0f;

  // Reevaluate an evaluated node with no candidates as a root position
  if (_evaluated && _policies.empty()) {
    ResetSearchState();
  }
}

/**
 * Inherit the historical positions when the root changes.
 * @param oldRootNode Previous root node
 */
void MctsNode::copyAppearedBoardHashes(const MctsNode* oldRootNode) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // Copy positions that occurred before the previous root
  _appearedBoardHashes = oldRootNode->_appearedBoardHashes;

  // Add the previous root position to the history
  _appearedBoardHashes.insert(BoardHash(&oldRootNode->_board, oldRootNode->getNextColor()));
}

/**
 * Checks whether the arrangement appears in this node, its ancestors or past positions.
 * @param board const Board*: Board to compare (the turn is not compared)
 * @return bool: True if a position with the same arrangement exists
 * @throws std::invalid_argument If the board is nullptr
 */
bool MctsNode::isRepeatedBoard(const Board* board) {
  if (board == nullptr) {
    throw std::invalid_argument("Board must not be null.");
  }

  // Search both turns using the existing history check without conflicting with evaluation
  std::shared_lock<std::shared_mutex> lock(_mutex);
  return _isRepeatedBoard(BoardHash(board, COLOR_BLACK)) ||
         _isRepeatedBoard(BoardHash(board, COLOR_WHITE));
}

/**
 * Returns true if this node has been evaluated.
 * @return True if evaluated
 */
bool MctsNode::isEvaluated() {
  // Read without locking so the update thread does not wait for searching nodes
  return _evaluated.load(std::memory_order_acquire);
}

/**
 * Returns the board evaluation value.
 * @return Board evaluation value
 */
float MctsNode::getNodeValue() {
  return _nodeValue.load(std::memory_order_relaxed);
}

/**
 * Get the board's predicted score difference.
 * @return Predicted score difference of the board
 */
float MctsNode::getNodeScore() {
  return _nodeScore.load(std::memory_order_relaxed);
}

/**
 * Changes the previous color of a stopped root and discards results for the old turn.
 * @param color Color of the previously played stone
 * @throws std::invalid_argument If the color is not black/white or the node is not the root
 */
void MctsNode::setPreviousColor(int32_t color) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // Validate the color and the target node before changing the game state
  if ((color != COLOR_BLACK && color != COLOR_WHITE) || _parent != nullptr) {
    throw std::invalid_argument("Color change requires a root node and a valid color.");
  }

  // Set only the previous color to search the specified turn without playing a move
  ResetSearchState();
  _move = Move(_move.getX(), _move.getY(), color);
}

/**
 * Returns the komi.
 * @return Komi
 */
float MctsNode::getKomi() const {
  return _komi;
}

/**
 * Returns the rule.
 * @return Rule
 */
int32_t MctsNode::getRule() const {
  return _manager->getParameter().getRule();
}

/**
 * Returns true if the superko rule is applied.
 * @return True if the superko rule is applied
 */
bool MctsNode::getSuperko() const {
  return _manager->getParameter().getSuperko();
}

/**
 * Returns the candidate move with the highest PolicyNetwork evaluation value.
 * @return Candidate move
 */
Move MctsNode::getPolicyMove() {
  std::shared_lock<std::shared_mutex> lock(_mutex);

  // If there are no candidate moves, return a pass
  if (_policies.empty()) {
    return Move::createPassMove(getNextColor());
  }

  // Get the candidate move with the highest move probability
  MctsPolicy max_policy = _policies[0];

  for (const MctsPolicy& policy : _policies) {
    if (max_policy.getProbability() < policy.getProbability()) {
      max_policy = policy;
    }
  }

  // Return the candidate move with the highest move probability
  return max_policy.getMove();
}

/**
 * Returns the list of child nodes.
 * @return List of child nodes
 */
std::vector<MctsNode*> MctsNode::getChildren() {
  std::shared_lock<std::shared_mutex> lock(_mutex);
  std::vector<MctsNode*> children;

  for (const auto& item : _children) {
    children.push_back(item.second);
  }

  return children;
}

/**
 * Returns the parent node.
 * @return Parent node
 */
MctsNode* MctsNode::getParent() {
  // The parent is set before the node joins the tree and only changes while search is stopped
  return _parent;
}

/**
 * Returns the node corresponding to the specified move.
 * Return a newly created node if the child does not exist.
 * Do not register the newly created node in the child list.
 * @param move Move
 * @return Node corresponding to the move
 */
MctsNode* MctsNode::getChild(const Move& move) {
  std::unique_lock<std::shared_mutex> lock(_mutex);

  // Return the existing child node
  int32_t hash = move.getHash();
  auto child = _children.find(hash);

  if (child != _children.end()) {
    return child->second;
  }

  // Create an unregistered node if the child does not exist
  MctsNode* node = _manager->createNode();

  node->_resetNode();
  node->_board.copyFrom(&_board);
  node->_captured = node->_board.play(move).getCaptured();
  node->_board.updateStatus();
  node->_move = move;
  node->_komi = _getChildKomi(move);
  node->_passed = move.isPass() ? _passed + 1 : 0;
  node->_probability = 0.0f;

  return node;
}

/**
 * Removes the child node corresponding to the specified move.
 * @param move Move
 */
void MctsNode::removeChild(const Move& move) {
  std::unique_lock<std::shared_mutex> lock(_mutex);
  _children.erase(move.getHash());

  // Recompute the maximum from the remaining children
  int32_t pv_visits = 0;

  for (const auto& child : _children) {
    pv_visits = std::max(pv_visits, child.second->getVisits());
  }

  _pvVisits.store(pv_visits, std::memory_order_relaxed);
}

/**
 * Returns the visit count of this node.
 * @return Visit count
 */
int32_t MctsNode::getVisits() {
  return _visits.load(std::memory_order_relaxed);
}

/**
 * Get the maximum visit count among the immediate children.
 * @return Maximum child visit count
 */
int32_t MctsNode::getPvVisits() {
  return _pvVisits.load(std::memory_order_relaxed);
}

/**
 * Update the MCTS evaluation and predicted score difference.
 * @param value Evaluation value
 * @param score Predicted score difference
 */
void MctsNode::updateMctsValue(float value, float score) {
  _mctsValue.update(value, score);
}

/**
 * Returns the MCTS evaluation value.
 * @return MCTS evaluation value
 */
float MctsNode::getMctsValue() {
  return _mctsValue.getValue(_nodeValue);
}

/**
 * Get the predicted score difference aggregated by MCTS.
 * @return Mean predicted score difference
 */
float MctsNode::getMctsScore() {
  return _mctsValue.getScore(_nodeScore);
}

/**
 * Get the lower confidence bound of the MCTS evaluation.
 * @return Lower confidence bound
 */
float MctsNode::getMctsValueLCB() {
  return _mctsValue.getValueLCB(_move.getColor(), _nodeValue);
}

/**
 * Returns the priority based on PUCB.
 * @param totalVisits Total visit count
 * @param childrenSize Number of children of the parent node
 * @return Pair of minimum-visit eligibility and PUCB priority
 */
std::pair<bool, float> MctsNode::getPriorityByPUCB(
    int32_t totalVisits, int32_t childrenSize) {
  // Compute the shared terms from the parent's visits and the number of children
  PucbTerms terms = calculatePucbTerms(_manager->getParameter(), totalVisits, childrenSize);

  return _getPriorityByPUCB(terms.cPucb, terms.sqrtTotalVisits, terms.minVisits);
}

/**
 * Returns this node's PUCB priority using the common terms computed by the parent node.
 * @param cPucb Coefficient of the PUCB exploration term
 * @param sqrtTotalVisits Square root of the parent node's total visits
 * @param minVisits Minimum visits (the condition holds if visits are below this value)
 * @return Pair of whether the minimum visits condition holds and the PUCB priority
 */
std::pair<bool, float> MctsNode::_getPriorityByPUCB(
    float cPucb, float sqrtTotalVisits, float minVisits) {
  // Called while the parent is locked, so compute without locking the child
  // Move and prior probability are set before joining the tree and change only when stopped
  int32_t visits = _mctsSelects.load(std::memory_order_relaxed);

  // Add the Policy-based search bonus to the evaluation value from the current player's perspective
  float value = _mctsValue.getValue(_nodeValue) * _move.getColor();
  float ucb = _probability * sqrtTotalVisits / (1 + visits);

  return std::make_pair(static_cast<float>(visits) < minVisits, value + cPucb * ucb);
}

/**
 * Returns the predicted variation from this node.
 * @return Predicted variation
 */
std::vector<Move> MctsNode::getVariations() {
  std::vector<Move> variations;
  MctsNode* max_child = nullptr;

  {
    // Lock the synchronization mutex
    std::shared_lock<std::shared_mutex> lock(_mutex);

    // Add this node's move to the front of the predicted variation
    variations.push_back(_move);

    // Build the predicted variation by following the child node with the highest evaluation LCB
    float max_lcb = -std::numeric_limits<float>::infinity();

    for (auto child : _children) {
      float child_lcb = child.second->getMctsValueLCB() * getNextColor();

      if (child_lcb > max_lcb) {
        max_lcb = child_lcb;
        max_child = child.second;
      }
    }
  }

  // Append the child node's predicted variation to the end
  if (max_child != nullptr) {
    std::vector<Move> child_variations = max_child->getVariations();
    variations.insert(variations.end(), child_variations.begin(), child_variations.end());
  }

  return variations;
}

/**
 * Returns the predicted territory probabilities.
 * @return Predicted territory probabilities with settled territories applied
 */
std::array<float, MODEL_TERRITORY_SIZE> MctsNode::getTerritories() {
  // Lock the synchronization mutex
  std::shared_lock<std::shared_mutex> lock(_mutex);

  // Copy the model's predicted territory probabilities for this node
  std::array<float, MODEL_TERRITORY_SIZE> territories = _territories;
  const int32_t width = _board.getWidth();
  const int32_t height = _board.getHeight();
  std::vector<int32_t> board_territories(width * height);

  // Get settled territories from this node's board
  _board.getFixedTerritories(board_territories.data());

  const int32_t model_length = MODEL_BOARD_SIZE * MODEL_BOARD_SIZE;
  const int32_t x_begin = (MODEL_BOARD_SIZE - width) / 2;
  const int32_t y_begin = (MODEL_BOARD_SIZE - height) / 2;

  // Apply settled territories to the predicted territory probabilities
  for (int32_t y = 0; y < height; y++) {
    for (int32_t x = 0; x < width; x++) {
      const int32_t board_index = y * width + x;
      const int32_t model_index = (y_begin + y) * MODEL_BOARD_SIZE + (x_begin + x);

      if (board_territories[board_index] == COLOR_BLACK) {
        territories[model_index + 0 * model_length] = 0.0f;
        territories[model_index + 1 * model_length] = 0.0f;
        territories[model_index + 2 * model_length] = 1.0f;
      } else if (board_territories[board_index] == COLOR_WHITE) {
        territories[model_index + 0 * model_length] = 1.0f;
        territories[model_index + 1 * model_length] = 0.0f;
        territories[model_index + 2 * model_length] = 0.0f;
      }
    }
  }

  return territories;
}

/**
 * Initializes all state except the board.
 */
void MctsNode::_resetNode() {
  _move = Move::createPassMove(COLOR_WHITE);
  _komi = _manager->getParameter().getKomi();
  _passed = 0;
  _probability = 0.0f;

  _evaluating = false;
  _evaluated = false;
  _nodeValue = 0.0f;
  _nodeScore = 0.0f;
  _territories.fill(0.0f);
  _policies.clear();

  _parent = nullptr;
  _children.clear();
  _appearedBoardHashes.clear();

  _mctsSelects.store(0, std::memory_order_relaxed);
  _mctsProceeds.store(0, std::memory_order_relaxed);
  _mctsValue.reset();
  _visits.store(0, std::memory_order_relaxed);
  _pvVisits.store(0, std::memory_order_relaxed);

  _waitingPolicies = std::queue<MctsPolicy>();
  _waitingMoves.clear();
}

/**
 * Resets the search results while keeping the game state.
 * The caller must lock the node and have stopped searching and updating.
 * @return void No return value
 */
void MctsNode::ResetSearchState() {
  // Save the game state that is not reset (the board itself is not changed by _resetNode)
  Move move = _move;
  float komi = _komi;
  int32_t captured = _captured;
  int32_t passed = _passed;
  std::set<BoardHash> appeared_board_hashes = _appearedBoardHashes;

  // Return the subtrees to the node pool before clearing the child references
  for (const auto& child : _children) {
    _manager->releaseTree(child.second);
  }

  // Clear evaluations, visits, candidates, etc. and restore the game state
  _resetNode();
  _move = move;
  _komi = komi;
  _captured = captured;
  _passed = passed;
  _probability = 1.0f;
  _appearedBoardHashes.swap(appeared_board_hashes);
}

/**
 * Update this node's visit count and its parent's maximum child visit count.
 */
void MctsNode::_incrementVisits() {
  int32_t visits = _visits.fetch_add(1, std::memory_order_relaxed) + 1;
  MctsNode* parent_node = _parent;

  // Update the parent's maximum child visit count
  if (parent_node != nullptr) {
    int32_t current = parent_node->_pvVisits.load(std::memory_order_relaxed);

    while (current < visits &&
           !parent_node->_pvVisits.compare_exchange_weak(
               current, visits,
               std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
  }
}

/**
 * Get the komi used to evaluate the position after the specified move.
 * @param move Move
 * @return Komi used to evaluate the position after the move
 */
float MctsNode::_getChildKomi(const Move& move) const {
  // For on-board moves under Japanese rules, adjust komi
  // to convert Chinese area evaluation into Japanese territory evaluation
  if (getRule() == RULE_JP && !move.isPass()) {
    return _komi + move.getColor();
  }

  // Keep the current komi for Chinese-rule moves and Japanese-rule passes
  return _komi;
}

/**
 * Checks whether the arrangement and turn match this node, an ancestor or a pre-root position.
 * @param boardHash Hash key of the arrangement and next turn to check
 * @return True if the position is repeated
 */
bool MctsNode::_isRepeatedBoard(const BoardHash& boardHash) const {
  // Compare the arrangement and next turn of this node and its ancestors on the path
  const MctsNode* current_node = this;
  const MctsNode* root_node = nullptr;

  while (current_node != nullptr) {
    BoardHash appeared_hash(&current_node->_board, current_node->getNextColor());

    if (!(boardHash < appeared_hash) && !(appeared_hash < boardHash)) {
      return true;
    }

    root_node = current_node;
    current_node = current_node->_parent;
  }

  // Check arrangements and next turns that appeared before the root node
  return root_node->_appearedBoardHashes.find(boardHash) !=
         root_node->_appearedBoardHashes.end();
}

/**
 * Calculate the predicted score difference from predicted territories.
 * @return Predicted score difference from Black's perspective
 */
float MctsNode::_calculateScoreFromTerritories() {
  const int32_t width = _board.getWidth();
  const int32_t height = _board.getHeight();
  const int32_t model_length = MODEL_BOARD_SIZE * MODEL_BOARD_SIZE;
  const int32_t x_begin = (MODEL_BOARD_SIZE - width) / 2;
  const int32_t y_begin = (MODEL_BOARD_SIZE - height) / 2;
  std::vector<int32_t> territories(width * height);
  std::vector<int32_t> fixed_territories(width * height);
  std::vector<int32_t> owners(width * height);

  // Use the most probable owner at each coordinate as its predicted territory
  for (int32_t y = 0; y < height; y++) {
    for (int32_t x = 0; x < width; x++) {
      int32_t board_index = y * width + x;
      int32_t model_index = (y_begin + y) * MODEL_BOARD_SIZE + (x_begin + x);
      int32_t max_owner = 0;

      for (int32_t owner = 1; owner < 3; owner++) {
        if (_territories[model_index + owner * model_length] >
            _territories[model_index + max_owner * model_length]) {
          max_owner = owner;
        }
      }

      // Convert channel indices into white, neutral, and black ownership values
      territories[board_index] = max_owner - 1;
    }
  }

  // Get settled territories from the board
  _board.getFixedTerritories(fixed_territories.data());

  // Apply settled territories to the predicted territories
  for (int32_t index = 0; index < width * height; index++) {
    if (fixed_territories[index] != COLOR_EMPTY) {
      territories[index] = fixed_territories[index];
    }
  }

  // Apply on-board stones and scoring rules to the predicted territories
  _board.getOwners(owners.data(), territories.data(), getRule());

  // Subtract komi from total ownership from Black's perspective
  return std::accumulate(owners.begin(), owners.end(), 0.0f) - _komi;
}

/**
 * Gets the next node to evaluate.
 * @param equally True if search count should be equally distributed
 * @param width Search width
 * @param temperature Temperature parameter for search
 * @param noise Strength of Gumbel noise
 * @return Next node to evaluate
 */
MctsNode* MctsNode::_pickupNextNode(bool equally, int32_t width, float temperature, float noise) {
  // If there are remaining Policy candidates and search width allows, add a new move as an
  // expansion candidate
  int32_t children_size = static_cast<int32_t>(_children.size() + _waitingMoves.size());

  if (children_size < static_cast<int32_t>(_policies.size()) &&
      (width < 1 || children_size < width)) {
    int32_t max_index = 0;
    int32_t max_priority_type = 0;
    float max_priority = 0.0f;

    // Compute the temperature parameter
    // With temperature 1 the exponent is 1, so skip reading the win rate and the power
    const bool use_temperature = (temperature != 1.0f);
    float temperature_power = 1.0f;

    if (use_temperature) {
      float win_chance = _mctsValue.getValue(_nodeValue) * getNextColor() * 0.5f + 0.5f;

      temperature_power = win_chance + (1.0f / temperature) * (1 - win_chance);
    }

    // Create the Gumbel noise distribution object
    // Do not add noise if the number of child nodes is 4 or fewer
    // With zero noise the multiplier is always 1, so skip generating random numbers
    float noise_scale = (children_size <= 4) ? 0.0f : noise;
    const bool use_noise = (noise_scale > 0.0f);
    std::extreme_value_distribution<float> noise_dist(0.0f, use_noise ? noise_scale : 1.0f);

    // Select the next candidate based on predicted probability, temperature, Gumbel noise, and
    // unexpanded-first priority
    for (int32_t i = 0; i < static_cast<int32_t>(_policies.size()); i++) {
      MctsPolicy& policy = _policies[i];
      float probability = policy.getProbability();

      // Apply the temperature parameter
      if (use_temperature) {
        probability = std::pow(probability, temperature_power);
      }

      // Add Gumbel noise
      // Noise is added to logits, so multiply probabilities by e^noise
      if (use_noise) {
        probability *= std::exp(noise_dist(random_engine));
      }

      // Calculate the priority
      int32_t priority_type = 1;
      float priority = probability / (policy.getVisits() + 1);

      // If configured to equalize visit counts, lower the priority of already-registered candidates
      if (equally) {
        int32_t policy_hash = policy.getMove().getHash();

        if (_children.find(policy_hash) != _children.end() ||
            _waitingMoves.find(policy_hash) != _waitingMoves.end()) {
          priority_type = 0;
        }
      }

      // Keep the candidate with the highest priority
      if (priority_type > max_priority_type ||
          (priority_type == max_priority_type && priority > max_priority)) {
        max_index = i;
        max_priority_type = priority_type;
        max_priority = priority;
      }
    }

    // If the selected candidate is not yet registered, add it to the waiting list
    MctsPolicy& max_policy = _policies[max_index];
    int32_t max_policy_hash = max_policy.getMove().getHash();

    if (_children.find(max_policy_hash) == _children.end() &&
        _waitingMoves.find(max_policy_hash) == _waitingMoves.end()) {
      _waitingPolicies.push(max_policy);
      _waitingMoves.insert(max_policy_hash);
    }

    _policies[max_index].incrementVisits();
  }

  // If no search width is specified or the number of child nodes has not reached the specified
  // width,
  // and if there is a candidate in the waiting list, create a new child node and return it as the
  // next search target
  if (_waitingPolicies.size() > 0 && (width <= 0 || _children.size() < width)) {
    // Get the first registered candidate from the waiting list
    MctsPolicy policy = _waitingPolicies.front();
    int32_t policy_hash = policy.getMove().getHash();

    _waitingPolicies.pop();
    _waitingMoves.erase(policy_hash);

    // For an unregistered candidate, create and return a new child as the next search target
    // Initialize the node evaluation to the minimum evaluation value
    if (_children.find(policy_hash) == _children.end()) {
      // Create a new child node
      MctsNode* node = _manager->createNode();

      node->_resetNode();
      node->_board.copyFrom(&_board);
      node->_captured = node->_board.PlayUnchecked(policy.getMove()).getCaptured();
      node->_board.updateStatus();
      node->_move = policy.getMove();
      node->_komi = _getChildKomi(policy.getMove());
      node->_passed = policy.getMove().isPass() ? _passed + 1 : 0;
      node->_probability = policy.getProbability();
      node->_nodeValue = _move.getColor();
      node->_parent = this;
      _children[policy_hash] = node;

      // Increment visit count
      node->_mctsSelects.fetch_add(1, std::memory_order_relaxed);

      // Return the new child node as the next search target
      return node;
    }
  }

  // Return this node if it has no child nodes
  if (_children.empty()) {
    return this;
  }

  // Build the list of child nodes to search
  // Compute the value LCB only when the search width limits the child nodes
  const bool limit_width = (width > 0 && _children.size() > static_cast<size_t>(width));
  std::vector<std::pair<MctsNode*, float>> children;

  children.reserve(_children.size());

  for (std::pair<int32_t, MctsNode*> child : _children) {
    float lcb = limit_width ? child.second->getMctsValueLCB() * getNextColor() : 0.0f;

    children.push_back(std::make_pair(child.second, lcb));
  }

  // Limit the number of child nodes to search if a search width is specified
  if (limit_width) {
    std::sort(children.begin(), children.end(), [](auto a, auto b) {
      return a.second > b.second;
    });

    children.resize(width);
  }

  // Return the node with the highest priority as the next search target
  int32_t total_visits = _mctsProceeds.load(std::memory_order_relaxed);
  int32_t max_priority_type = -1;
  float max_priority = -std::numeric_limits<float>::infinity();
  MctsNode* max_node = children[0].first;

  // Compute the PUCB terms shared among children only once in the parent node
  PucbTerms terms = calculatePucbTerms(
      _manager->getParameter(), total_visits, static_cast<int32_t>(_children.size()));

  for (std::pair<MctsNode*, float> child : children) {
    int32_t priority_type = 0;
    float priority;

    // When search counts should be distributed equally,
    // prioritize by visit count and use evaluation values to break ties
    if (equally) {
      float visits = static_cast<float>(child.first->_mctsSelects.load(std::memory_order_relaxed));
      float value = child.first->getMctsValue() * getNextColor();
      priority = 1.0f / (visits + 1 - value * 0.5f);
    }
    // Otherwise, calculate priority based on PUCB
    else {
      std::pair<bool, float> pucb_priority = child.first->_getPriorityByPUCB(
          terms.cPucb, terms.sqrtTotalVisits, terms.minVisits);

      priority_type = pucb_priority.first ? 1 : 0;
      priority = pucb_priority.second;
    }

    // Keep the node with the highest priority
    if (priority_type > max_priority_type ||
        (priority_type == max_priority_type && max_priority < priority)) {
      max_node = child.first;
      max_priority_type = priority_type;
      max_priority = priority;
    }
  }

  // Increment visit count
  max_node->_mctsSelects.fetch_add(1, std::memory_order_relaxed);

  // Return the node with the highest priority as the next search target
  return max_node;
}

}  // namespace deepgo
