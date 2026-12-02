#include "BoardHash.h"

#include <algorithm>
#include <array>

#include "Constant.h"

namespace deepgo {

/**
 * Creates an object that manages the hash value of a board object.
 * @param board Board object
 */
BoardHash::BoardHash(const Board* board, int32_t nextColor) {
  _hash = board->_hash;
  _size = board->_width << 16 | board->_height;

  // Copy the board's bitboards for each color
  _blackBitBoard = board->_blackBitBoard;
  _whiteBitBoard = board->_whiteBitBoard;

  // Store the next turn associated with this stone arrangement
  _nextColor = nextColor;
}

/**
 * Creates the hash key of the position after applying a legal move, without modifying the board.
 * Reflects the added stone and the removal of opponent groups whose only liberty is the move.
 * @param board Board object before the move
 * @param move Legal move on the board (a pass does not change the arrangement)
 * @param nextColor Color of the stone to play next after the move
 */
BoardHash::BoardHash(const Board* board, const Move& move, int32_t nextColor)
    : BoardHash(board, nextColor) {
  // A pass does not change the stone arrangement
  if (move.isPass()) {
    return;
  }

  const int32_t index = board->_getIndex(move.getX(), move.getY());
  const int32_t my_color = move.getColor();
  const int32_t op_color = OPPOSITE(my_color);

  // Add the played stone to the hash value and the bitboards
  _hash ^= BOARD_HASH_VALUES[(my_color == COLOR_BLACK) ? 0 : 1][index];

  if (my_color == COLOR_BLACK) {
    _blackBitBoard[index / 64] |= 1ULL << (index % 64);
  } else {
    _whiteBitBoard[index / 64] |= 1ULL << (index % 64);
  }

  // Search for opponent groups to be captured around the move (left, up, right, down)
  const std::array<int32_t, 4> arounds = {-1, -board->_width, 1, board->_width};
  std::array<int32_t, 4> removed_ids = {-1, -1, -1, -1};

  for (int32_t direction = 0; direction < 4; direction++) {
    const int32_t ren_id = board->_renIds[index + arounds[direction]];

    // Skip empty positions and groups that do not belong to the opponent
    if (ren_id == -1 || board->_renObjs[ren_id].color != op_color) {
      continue;
    }

    // Process a group adjacent in multiple directions only once
    if (std::find(removed_ids.begin(), removed_ids.end(), ren_id) != removed_ids.end()) {
      continue;
    }

    // Capture only groups whose last liberty is the move position
    const auto& spaces = board->_renObjs[ren_id].spaces;

    if (spaces.size() != 1 || *spaces.begin() != index) {
      continue;
    }

    removed_ids[direction] = ren_id;

    // Remove the captured stones from the hash value and the bitboards
    const int32_t hash_color = (op_color == COLOR_BLACK) ? 0 : 1;

    for (int32_t pos : board->_renObjs[ren_id].positions) {
      _hash ^= BOARD_HASH_VALUES[hash_color][pos];

      if (op_color == COLOR_BLACK) {
        _blackBitBoard[pos / 64] &= ~(1ULL << (pos % 64));
      } else {
        _whiteBitBoard[pos / 64] &= ~(1ULL << (pos % 64));
      }
    }
  }
}

}  // namespace deepgo
