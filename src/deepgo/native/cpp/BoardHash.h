#pragma once

#include <cstdint>

#include "Board.h"

namespace deepgo {

/**
 * Class that manages a hash key representing the stone arrangement and the next turn.
 */
class BoardHash {
 public:
  /**
   * Creates an object that manages the hash value of a board object.
   * @param board Board object
   * @param nextColor Color of the stone to play next
   */
  BoardHash(const Board* board, int32_t nextColor);

  /**
   * Creates the hash key of the position after applying a legal move, without modifying the board.
   * Reflects the added stone and the removal of opponent groups whose only liberty is the move.
   * @param board Board object before the move
   * @param move Legal move on the board (a pass does not change the arrangement)
   * @param nextColor Color of the stone to play next after the move
   */
  BoardHash(const Board* board, const Move& move, int32_t nextColor);

  /**
   * Creates a copy of the object that manages the hash value of a board object.
   * @param boardHash Source object managing the board hash value
   */
  BoardHash(const BoardHash& boardHash) = default;

  /**
   * Destroys the object that manages the hash value of a board object.
   */
  virtual ~BoardHash() = default;

  /**
   * Returns the 64-bit hash value representing the stone arrangement.
   * Equal values do not guarantee identical arrangements, so use it only as a first check.
   * @return Hash value representing the stone arrangement
   */
  inline uint64_t getHash() const {
    return _hash;
  }

  /**
   * Compares two objects that manage board hash values.
   * @param other The other board hash object to compare against
   * @return true if this object is less than other
   */
  inline bool operator<(const BoardHash& other) const {
    if (_hash != other._hash) {
      return _hash < other._hash;
    }

    if (_size != other._size) {
      return _size < other._size;
    }

    for (int32_t i = 0; i < BITBOARD_SIZE; i++) {
      if (_blackBitBoard[i] != other._blackBitBoard[i]) {
        return _blackBitBoard[i] < other._blackBitBoard[i];
      }
    }

    for (int32_t i = 0; i < BITBOARD_SIZE; i++) {
      if (_whiteBitBoard[i] != other._whiteBitBoard[i]) {
        return _whiteBitBoard[i] < other._whiteBitBoard[i];
      }
    }

    // If the stone arrangements are the same, distinguish them by the next turn
    return _nextColor < other._nextColor;
  }

 private:
  /**
   * Hash value of the board.
   */
  uint64_t _hash;

  /**
   * Board size.
   */
  uint32_t _size;

  /**
   * Bitboard representing black stone positions.
   */
  std::array<uint64_t, BITBOARD_SIZE> _blackBitBoard;

  /**
   * Bitboard representing white stone positions.
   */
  std::array<uint64_t, BITBOARD_SIZE> _whiteBitBoard;

  /**
   * Color of the stone to play next.
   */
  int32_t _nextColor;
};

}  // namespace deepgo
