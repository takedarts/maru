from typing import List, Tuple

import numpy as np

cimport numpy as np
from libc.stdint cimport int32_t
from libcpp cimport bool
from libcpp.vector cimport vector
from pyx.board cimport Board
from pyx.candidate cimport Candidate
from pyx.move cimport Move
from pyx.player cimport Player

from deepgo.config import COLOR_BLACK, COLOR_EMPTY, MODEL_BOARD_SIZE, MODEL_TERRITORY_NUM


cdef class NativePlayer:
    '''Class that manages the game state and decides moves as a player.
    Ensures the InferenceProcessor is not released before the Player object.
    '''
    cdef Player* player
    cdef NativeInferenceProcessor _processor # type: ignore
    cdef int width
    cdef int height

    def __cinit__(
        self,
        processor: NativeInferenceProcessor,  # type: ignore
        threads: int,
        max_visits: int,
        width: int,
        height: int,
        komi: float,
        rule: int,
        superko: bool,
        pucb_constant_init: float,
        pucb_constant_base: float,
        pucb_min_visits_rate: float,
    )->None:
        '''Initializes the player object.
        Args:
            processor (NativeInferenceProcessor): Inference processor object
            threads (int): Number of threads (less than 1 becomes 1)
            max_visits (int): Maximum number of visits (less than 1 becomes 1)
            width (int): Width of the board
            height (int): Height of the board
            komi (float): Komi value
            rule (int): Win/loss determination rule
            superko (bool): True to avoid repeated positions in the engine's own move choice
            pucb_constant_init (float): Finite initial PUCB constant (negative becomes 0)
            pucb_constant_base (float): Finite PUCB constant base (0 or less becomes 1)
            pucb_min_visits_rate (float): Finite minimum visits rate (negative becomes 0)
        '''
        # Reject implicit integer conversion and non-finite values even for direct native use
        threads = normalize_int('threads', threads, 1)
        max_visits = normalize_int('max_visits', max_visits, 1)
        validate_game_settings(width, height, komi, rule)
        pucb_constant_init = normalize_float('pucb_constant_init', pucb_constant_init)
        pucb_constant_base = normalize_pucb_base(pucb_constant_base)
        pucb_min_visits_rate = normalize_float('pucb_min_visits_rate', pucb_min_visits_rate)
        if processor is None:
            raise ValueError('processor must not be None.')

        # Keep a reference until the C++ Player object is destroyed
        self._processor = processor

        # Create the C++ Player object
        self.player = new Player(
            processor.processor, threads, max_visits,
            width, height, komi, rule, superko,
            pucb_constant_init, pucb_constant_base, pucb_min_visits_rate)

        # Store the width and height of the board
        self.width = width
        self.height = height

    def __dealloc__(self) -> None:
        '''Release the native object; return None.'''
        del self.player

    def initialize(
        self,
        board: NativeBoard = None, # type: ignore
        color: int = COLOR_BLACK,
    ) -> None:
        '''Resets the game and search state to the specified initial position.

        Args:
            board (NativeBoard | None): Initial board to copy from; an empty board if None
            color (int): Color of the initial turn
        Returns:
            None: No return value
        Raises:
            ValueError: If the board size or the turn color is invalid
        '''
        cdef const Board* initial_board = NULL
        cdef int32_t initial_color = color

        # Get a reference to the initial board if specified
        if board is not None:
            initial_board = board.board

        # Release the GIL while waiting for the search to stop; keep the board during the call
        with nogil:
            self.player.initialize(initial_board, initial_color)

    def play(self, pos: Tuple[int, int], color: int) -> None:
        '''Plays a stone at the specified position.

        superko applies to the engine's own move choice. This method does not reject moves
        by superko; the caller is responsible for that. Board legality checks are kept.
        Moves are stored in the history and later move choices avoid repeats if superko=True.

        Args:
            pos (Tuple[int, int]): Position to play
            color (int): Stone color
        Returns:
            None: No return value
        '''
        # Check the external color before converting it to a narrow integer
        if color not in (-1, 1):
            raise ValueError('Move color is invalid.')
        cdef Move move = Move(pos[0], pos[1], color)

        with nogil:
            self.player.play(move)

    def is_repeated_board(self, board: NativeBoard) -> bool: # type: ignore
        '''Checks whether the arrangement appears in the current position or the game history.

        Args:
            board (NativeBoard): Board to compare
        Returns:
            bool: True if a position with the same arrangement exists, regardless of superko or turn
        Raises:
            TypeError: If something other than a NativeBoard is given
        '''
        cdef bool repeated

        # Release the GIL while waiting for the lock; keep the board during the call
        with nogil:
            repeated = self.player.isRepeatedBoard(board.board)
        return repeated

    def get_captured(self, color: int) -> int:
        '''Get the number of captured stones of the specified color.
        Args:
            color (int): Stone color
        Returns:
            int: Number of captured stones
        '''
        return self.player.getCaptured(color)

    def get_pass_candidate(
        self,
    ) -> Tuple[
            Tuple[int, int], int, int, float, float, float,
            List[Tuple[Tuple[int, int], int]], np.ndarray]:
        '''Get the pass candidate move.
        Returns:
            Tuple[Tuple[int, int], int, int, float, float, float,
                  List[Tuple[Tuple[int, int], int]], np.ndarray]: Candidate move
        '''
        cdef vector[Candidate] candidates
        cdef Candidate candidate
        cdef np.ndarray[np.float32_t, ndim=1, mode='c'] territories

        with nogil:
            candidate = self.player.getPassCandidate()

        territories = np.zeros(
            (MODEL_TERRITORY_NUM * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,), dtype=np.float32)
        candidate.getTerritories(<float*> &territories[0])
        x_begin = (MODEL_BOARD_SIZE - self.width) // 2
        x_end = x_begin + self.width
        y_begin = (MODEL_BOARD_SIZE - self.height) // 2
        y_end = y_begin + self.height

        return (
            (candidate.getMove().getX(), candidate.getMove().getY()),
             candidate.getMove().getColor(),
             candidate.getVisits(),
             candidate.getPolicy(),
             candidate.getValue(),
             candidate.getScore(),
             [((variation.getX(), variation.getY()), variation.getColor())
              for variation in candidate.getVariations()],
             territories.reshape(
                (MODEL_TERRITORY_NUM, MODEL_BOARD_SIZE, MODEL_BOARD_SIZE)
             )[:, y_begin:y_end, x_begin:x_end],
        )

    def start_evaluation(
        self,
        equally: bool,
        candidate_width: int,
        temperature: float,
        noise: float,
        color: int | None = None,
    ) -> None:
        '''Starts the evaluation.
        Args:
            equally (bool): True to distribute visits equally
            candidate_width (int): Search width of candidate moves
            temperature (float): Temperature parameter of the search
            noise (float): Strength of the Gumbel noise in the search
            color (int | None): Color to search (the current turn if None)
        Returns:
            None: No return value
        '''
        cdef bool equally_bool = equally
        cdef int32_t candidate_width_int = candidate_width
        cdef float temperature_float = temperature
        cdef float noise_float = noise
        cdef int32_t color_int = COLOR_EMPTY if color is None else color

        with nogil:
            self.player.startEvaluation(
                color_int, equally_bool, candidate_width_int, temperature_float, noise_float)

    def wait_evaluation(
        self,
        visits: int,
        timelimit: float,
        stop: bool,
    ) -> None:
        '''Wait until the specified search conditions are satisfied.
        Args:
            visits (int): Number of visits
            timelimit (float): Time limit (seconds)
            stop (bool): True to stop the search
        '''
        cdef int32_t visits_int = visits
        cdef float timelimit_float = timelimit
        cdef bool stop_bool = stop

        with nogil:
            self.player.waitEvaluation(
                visits_int, timelimit_float, stop_bool)

    def get_candidates(
        self,
    ) -> List[Tuple[
            Tuple[int, int], int, int, float, float, float,
            List[Tuple[Tuple[int, int], int]], np.ndarray]]:
        '''Get the list of candidate moves.
        Returns:
            List[Tuple[Tuple[int, int], int, int, float, float, float,
                 List[Tuple[Tuple[int, int], int]], np.ndarray]]: Candidate moves
        '''
        cdef vector[Candidate] candidates
        cdef np.ndarray[np.float32_t, ndim=1, mode='c'] territories

        with nogil:
            candidates = self.player.getCandidates()

        x_begin = (MODEL_BOARD_SIZE - self.width) // 2
        x_end = x_begin + self.width
        y_begin = (MODEL_BOARD_SIZE - self.height) // 2
        y_end = y_begin + self.height

        results = []

        for candidate in candidates:
            territories = np.zeros(
                (MODEL_TERRITORY_NUM * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,), dtype=np.float32)
            candidate.getTerritories(<float*> &territories[0])

            results.append((
                (candidate.getMove().getX(), candidate.getMove().getY()),
                candidate.getMove().getColor(),
                candidate.getVisits(),
                candidate.getPolicy(),
                candidate.getValue(),
                candidate.getScore(),
                [((variation.getX(), variation.getY()), variation.getColor())
                 for variation in candidate.getVariations()],
                territories.reshape(
                    (MODEL_TERRITORY_NUM, MODEL_BOARD_SIZE, MODEL_BOARD_SIZE)
                )[:, y_begin:y_end, x_begin:x_end],
            ))

        return results

    def get_color(self) -> int:
        '''Get the color of the next stone to play.
        Returns:
            int: Stone color
        '''
        return self.player.getColor()

    def get_predicted_territories(self) -> np.ndarray:
        '''Get the root node's predicted territories.
        Returns:
            np.ndarray: Predicted territories from Black's perspective
        '''
        cdef np.ndarray[np.float32_t, ndim=1, mode='c'] territories

        # Create an array holding predicted territories for the full model board
        territories = np.zeros(
            (MODEL_TERRITORY_NUM * MODEL_BOARD_SIZE * MODEL_BOARD_SIZE,), dtype=np.float32)

        # Get the root node's predicted territories from the C++ Player object
        with nogil:
            self.player.getPredictedTerritories(<float*> &territories[0])

        # Crop to the actual board dimensions
        x_begin = (MODEL_BOARD_SIZE - self.width) // 2
        x_end = x_begin + self.width
        y_begin = (MODEL_BOARD_SIZE - self.height) // 2
        y_end = y_begin + self.height
        shaped_territories = territories.reshape(
            (MODEL_TERRITORY_NUM, MODEL_BOARD_SIZE, MODEL_BOARD_SIZE)
        )[:, y_begin:y_end, x_begin:x_end]

        # Convert the most probable class into black, neutral, and white territory values
        return shaped_territories.argmax(axis=0) - 1

    def get_predicted_score(self) -> float:
        '''Get the root node's predicted score difference.
        Returns:
            float: Predicted score difference from Black's perspective
        '''
        cdef float score

        with nogil:
            score = self.player.getPredictedScore()

        return score

    def copy_board_to(self, NativeBoard board) -> None: # type: ignore
        '''Copy the board state to the specified board object.
        Args:
            board (NativeBoard): Destination board
        '''
        self.player.copyBoardTo(board.board)

    def to_string(self) -> str:
        '''Get the string representation of the search tree.
        Returns:
            str: String representation
        '''
        return self.player.toString().decode('utf-8')
