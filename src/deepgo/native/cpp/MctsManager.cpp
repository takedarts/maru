#include "MctsManager.h"

#include <sstream>
#include <utility>

#include "MctsNode.h"

namespace deepgo {

/**
 * Creates a node management object.
 * @param parameter Node creation parameter
 */
MctsManager::MctsManager(const MctsParameter& parameter)
    : _mutex(),
      _parameter(parameter),
      _nodes(),
      _poolNodes() {
}

/**
 * Creates a node object.
 * @return Node object
 */
MctsNode* MctsManager::createNode() {
  {
    std::lock_guard<std::mutex> lock(_mutex);

    // If an unused node object exists, mark it as used and reuse it
    if (!_poolNodes.empty()) {
      MctsNode* node = _poolNodes.back();

      _poolNodes.pop_back();
      node->_used = true;

      return node;
    }
  }

  // If no unused node object exists, create a new node outside the lock
  // Avoid blocking other threads while allocating a node and its board
  auto new_node = std::make_unique<MctsNode>(this);
  MctsNode* node = new_node.get();

  {
    std::lock_guard<std::mutex> lock(_mutex);

    // Register it in the list as a used node object
    node->_used = true;
    _nodes.push_back(std::move(new_node));
  }

  // Return the node object
  return node;
}

/**
 * Releases a node object back to the unused pool.
 * @param node Node object
 */
void MctsManager::releaseNode(MctsNode* node) {
  std::lock_guard<std::mutex> lock(_mutex);

  // Do nothing if it is already unused
  if (!node->_used) {
    return;
  }

  // Mark the node object as unused
  node->_used = false;
  _poolNodes.push_back(node);
}

/**
 * Releases a node and all its descendants.
 * @param root Root of the search tree to release
 */
void MctsManager::releaseTree(MctsNode* root) {
  std::vector<MctsNode*> stack = {root};

  // Traverse depth-first and release each node
  while (!stack.empty()) {
    MctsNode* current = stack.back();
    stack.pop_back();

    for (MctsNode* child : current->getChildren()) {
      stack.push_back(child);
    }

    releaseNode(current);
  }
}

/**
 * Returns the state of the MCTS search node manager as a string.
 * @return String representing the state
 */
std::string MctsManager::toString() {
  std::lock_guard<std::mutex> lock(_mutex);
  std::ostringstream ss;

  ss << "NodeManager: nodes=" << _nodes.size();
  ss << "(" << (_nodes.size() - _poolNodes.size()) << "/" << _poolNodes.size() << ")";
  ss << std::endl;

  return ss.str();
}

}  // namespace deepgo
