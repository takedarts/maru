import logging
import math
import random
import time
from threading import Event, Thread
from typing import Callable, List, Tuple

import numpy as np
from deepgo.exception import GoException

from .board import (Board, get_color_name, get_handicap_positions,
                    is_valid_position)
from .config import (COLOR_BLACK, COLOR_EMPTY, COLOR_WHITE, DEFAULT_KOMI,
                     DEFAULT_MAX_VISITS, DEFAULT_PUCB_CONSTANT_BASE,
                     DEFAULT_PUCB_CONSTANT_INIT, DEFAULT_PUCB_MIN_VISITS_RATE,
                     DEFAULT_SIZE, MOVE_PASS, RULE_CH)
from .native import NativePlayer
from .processor import Processor
from .validation import (finite_float, normalize_float, normalize_int,
                         normalize_pucb_base, normalize_timelimit,
                         validate_game_settings)

LOGGER = logging.getLogger(__name__)
STOP_CHECK_INTERVAL = 0.1
STOP_CHECK_MARGIN = 0.01


class Candidate(object):
    '''Search candidate with probability, value, score, and principal variation.
    '''
    def __init__(
        self,
        pos: Tuple[int, int],
        color: int,
        visits: int,
        policy: float,
        value: float,
        score: float,
        variations: List[Tuple[Tuple[int, int], int]],
        territories: np.ndarray,
    ) -> None:
        '''Initialize candidate move object.
        Args:
            pos (Tuple[int, int]): Coordinates to place stone
            color (int): Stone color
            visits (int): Number of visits
            policy (float): Predicted move probability
            value (float): Predicted win rate
            score (float): Predicted score difference from Black's perspective
            variations (List[Tuple[Tuple[int, int], int]]): Predicted sequence
            territories (np.ndarray): Predicted territory
        Returns:
            None: No return value.
        '''
        self.pos = pos
        self.color = color
        self.visits = visits
        self.policy = policy
        self.value = value
        self.score = score
        self.variations = variations
        self.territories = territories

        if math.isnan(self.policy):
            raise GoException('Policy is NaN')

        if math.isnan(self.value):
            raise GoException('Value is NaN')

        if math.isnan(self.score):
            raise GoException('Score is NaN')

        self.win_chance = self.value * self.color * 0.5 + 0.5

        self.value_lcb = value - color * 1.96 * 0.5 / (visits + 1)**0.5
        self.win_chance_lcb = self.value_lcb * self.color * 0.5 + 0.5

    def __str__(self) -> str:
        '''Return a readable string representation.
        Returns:
            str: Result of the operation.
        '''
        return (
            f'Candidate(pos={self.pos}, color={get_color_name(self.color)},'
            f' visits={self.visits}, policy={self.policy:.2f},'
            f' value={self.value: .3f}, value_lcb={self.value_lcb: .3f},'
            f' win_chance={self.win_chance: .3f}, win_chance_lcb={self.win_chance_lcb: .3f},'
            f' score={self.score: .2f}, variations={self.variations})')

    def __repr__(self) -> str:
        '''Return the diagnostic string representation.
        Returns:
            str: Result of the operation.
        '''
        return str(self)


class Player(object):
    '''Manage the native search tree and play moves.
    '''
    def __init__(
        self,
        processor: Processor,
        threads: int = 1,
        width: int = DEFAULT_SIZE,
        height: int = DEFAULT_SIZE,
        komi: float = DEFAULT_KOMI,
        rule: int = RULE_CH,
        superko: bool = False,
        pucb_constant_init: float = DEFAULT_PUCB_CONSTANT_INIT,
        pucb_constant_base: float = DEFAULT_PUCB_CONSTANT_BASE,
        pucb_min_visits_rate: float = DEFAULT_PUCB_MIN_VISITS_RATE,
        max_visits: int = DEFAULT_MAX_VISITS,
    ) -> None:
        '''Initializes the player object.
        Args:
            processor (Processor): Computation manager object
            threads (int): Number of threads to use (less than 1 becomes 1)
            width (int): Width of the board
            height (int): Height of the board
            komi (float): Komi value
            rule (int): Win/loss determination rule
            superko (bool): True to avoid repeated positions in the engine's own move choice
            pucb_constant_init (float): Finite initial PUCB constant (negative becomes 0)
            pucb_constant_base (float): Finite PUCB constant base (0 or less becomes 1)
            pucb_min_visits_rate (float): Finite minimum visits rate (negative becomes 0)
            max_visits (int): Maximum number of visits (less than 1 becomes 1)
        '''
        # Validate game settings before type conversion and fix adjustable values at creation
        threads = normalize_int('threads', threads, 1)
        max_visits = normalize_int('max_visits', max_visits, 1)
        validate_game_settings(width, height, komi, rule)
        pucb_constant_init = normalize_float('pucb_constant_init', pucb_constant_init)
        pucb_constant_base = normalize_pucb_base(pucb_constant_base)
        pucb_min_visits_rate = normalize_float('pucb_min_visits_rate', pucb_min_visits_rate)
        self.native = NativePlayer(
            processor=processor.native, threads=threads, max_visits=max_visits,
            width=width, height=height, komi=komi, rule=rule, superko=superko,
            pucb_constant_init=pucb_constant_init,
            pucb_constant_base=pucb_constant_base,
            pucb_min_visits_rate=pucb_min_visits_rate)
        self.processor = processor
        self.width = width
        self.height = height
        self.turn = 0

        # Use the same settings as C++ for choosing dead-stone cleanup moves in Python
        self._superko = superko

    def initialize(self, board: Board | None = None, color: int = COLOR_BLACK) -> None:
        '''Initializes the game and search state with the given board and turn.

        Args:
            board (Board | None): Initial board; an empty board if None
            color (int): Color of the initial turn
        Returns:
            None: No return value
        Raises:
            ValueError: If the board size or the turn color is invalid
        '''
        # Reset the Python move count after the native side has copied the board
        self.native.initialize(None if board is None else board.native, color)
        self.turn = 0

    def set_handicap(self, handicap: int) -> None:
        '''Set handicap stones.
        Args:
            handicap (int): Number of handicap stones
        Returns:
            None: No return value.
        '''
        for pos in get_handicap_positions(self.width, self.height, handicap):
            self.native.play(pos, COLOR_BLACK)

    def is_valid_position(self, pos: Tuple[int, int]) -> bool:
        '''Return whether the specified coordinates are valid.
        Args:
            pos (Tuple[int, int]): Coordinates
        Returns:
            bool: True if valid coordinates
        '''
        return is_valid_position(pos, self.width, self.height)

    def get_cleanup_position(self, color: int) -> Tuple[int, int]:
        '''Returns a position that captures dead stones.

        Checks candidates in order for COM rules; with superko=True, skips repeating moves.

        Args:
            color (int): Color of the stone to place
        Returns:
            Tuple[int, int]: First valid candidate position, or MOVE_PASS if none remain
        '''
        board = self.get_board()
        colors = board.get_colors(color)

        # Convert settled territories from Black's perspective to the playing color's perspective
        territories = board.get_fixed_territories() * color
        enableds = board.get_enableds(color)

        territories_black = (territories == COLOR_BLACK)
        colors_white = (colors == COLOR_WHITE)
        deads = (territories_black & colors_white).astype(np.int32)

        targets = np.zeros_like(deads)
        targets[1:, :] += deads[:-1, :]
        targets[:-1, :] += deads[1:, :]
        targets[:, 1:] += deads[:, :-1]
        targets[:, :-1] += deads[:, 1:]

        positions = (targets != 0) & enableds
        ys, xs = np.where(positions)

        # Try each candidate from the original board without changing the game state
        candidate_board = Board(self.width, self.height) if self._superko else None
        for x, y in zip(xs, ys):
            pos = (int(x), int(y))
            if candidate_board is not None:
                candidate_board.copy_from(board)
                candidate_board.play(pos, color)
                if self.is_repeated_board(candidate_board):
                    continue

            return pos

        # If all candidates repeat, choose a pass as when there are no candidates
        return MOVE_PASS

    def play(self, pos: Tuple[int, int], color: int | None = None) -> None:
        '''Places a stone.

        superko applies to the engine's own move choice. This method does not reject moves
        by superko; the caller is responsible for that. Board legality checks are kept.
        Moves are stored in the history and later move choices avoid repeats if superko=True.

        Args:
            pos (Tuple[int, int]): Position to place the stone
            color (int | None): Stone color (the color to move if unspecified)
        Returns:
            None: No return value
        '''
        # Use the color to move if no color is specified
        if color is None:
            color = self.native.get_color()

        # Play the move
        self.native.play(pos, color)
        self.turn += 1

    def get_pass_candidate(self) -> Candidate:
        '''Return a candidate for pass.
        Returns:
            Candidate: Pass candidate
        '''
        return Candidate(*self.native.get_pass_candidate())

    def _get_candidates(self, criterion: str | None = None) -> List[Candidate]:
        '''Returns the current candidate moves sorted by the specified criterion.

        Args:
            criterion (str | None): Priority criterion; keep the original order if None
        Returns:
            List[Candidate]: Current candidates; an empty list if not expanded
        '''
        # Pause the search natively and get the statistics and values together
        candidates = [Candidate(*c) for c in self.native.get_candidates()]

        # Keep the order for random selection; apply the criterion for normal search
        if criterion == 'visits':
            candidates.sort(key=lambda cand: cand.visits, reverse=True)
        elif criterion is not None:
            candidates.sort(key=lambda cand: cand.win_chance_lcb, reverse=True)

        return candidates

    def _wait_evaluation(
        self,
        visits: int,
        deadline: float,
        ponder: bool,
        callback: Callable[[List[Candidate]], None] | None,
        interval: float,
        criterion: str | None = None,
        next_report: float | None = None,
        stop_event: Event | None = None,
    ) -> float | None:
        '''Waits for the search with the usual stop conditions, reporting progress if needed.

        Args:
            visits (int): Target number of visits
            deadline (float): Deadline of the whole search based on time.monotonic()
            ponder (bool): True to keep searching after the wait completes
            callback (Callable | None): Function receiving interim candidates on the caller thread
            interval (float): Report interval in seconds; no interim reports if 0 or less
            criterion (str | None): Sort criterion of interim candidates
            next_report (float | None): Next report time carried over from a re-search
            stop_event (Event | None): Event that stops waiting when set.
                Used only when interim reports are disabled
        Returns:
            float | None: Next report time; None if interim reports are disabled
        Raises:
            BaseException: If waiting, getting candidates or reporting raises an exception
        '''
        # For a normal search or an expired deadline, wait directly without a helper thread
        remaining_time = max(deadline - time.monotonic(), 0.0)
        if stop_event is not None and (callback is None or interval <= 0):
            self._wait_evaluation_until_stopped(visits, deadline, ponder, stop_event)
            return None

        if callback is None or interval <= 0 or remaining_time <= 0:
            self.native.wait_evaluation(visits, remaining_time, not ponder)
            return None

        finished = Event()
        errors: List[BaseException] = []

        def wait() -> None:
            '''Runs the usual search wait and notifies the caller of completion or exceptions.

            Returns:
                None: No return value
            '''
            try:
                # Subtract the time spent starting the thread from the overall deadline
                timeout = max(deadline - time.monotonic(), 0.0)
                self.native.wait_evaluation(visits, timeout, not ponder)
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        # Leave the stop decision to the usual wait and report from the caller thread
        thread = Thread(target=wait)
        thread.start()

        try:
            if next_report is None:
                next_report = time.monotonic() + interval
            while not finished.wait(max(next_report - time.monotonic(), 0.0)):
                if finished.is_set():
                    break

                # Get the list of candidate moves
                candidates = self._get_candidates(criterion)

                # If the wait ended while getting candidates, the caller gets the final ones
                if finished.is_set():
                    break

                if candidates:
                    callback(candidates)

                # Skip past report times after a slow report to avoid back-to-back reports
                next_report += interval
                now = time.monotonic()
                if next_report <= now:
                    next_report = now + interval
        finally:
            # Do not leave the wait thread behind on report errors; no further native calls
            thread.join()

        # If the wait failed, propagate it before getting the final candidates
        if errors:
            raise errors[0]
        return next_report

    def _wait_evaluation_until_stopped(
        self,
        visits: int,
        deadline: float,
        ponder: bool,
        stop_event: Event,
    ) -> None:
        '''Keeps searching without getting candidates until a stop condition or request.

        Args:
            visits (int): Target number of visits
            deadline (float): Deadline of the whole search based on time.monotonic()
            ponder (bool): True to keep searching after the wait completes
            stop_event (Event): Event that stops waiting when set
        '''
        # Wait natively in short slices to check for stop requests without pausing the search
        while not stop_event.is_set():
            remaining_time = max(deadline - time.monotonic(), 0.0)

            if remaining_time <= 0:
                break

            # If the wait returns before the slice ends, the search stop condition was met
            # Allow a margin so native truncation to milliseconds is not misdetected
            timeout = min(remaining_time, STOP_CHECK_INTERVAL)
            started_at = time.monotonic()
            self.native.wait_evaluation(visits, timeout, False)

            if time.monotonic() - started_at < timeout - STOP_CHECK_MARGIN:
                break

        # After waiting, stop the search if needed as in the usual wait
        self.native.wait_evaluation(0, 0.0, not ponder)

    def get_random_candidate(
        self,
        width: int = 16,
        timelimit: float = 120.0,
        temperature: float = 1.0,
        noise: float = 0.0,
        delta: float = 0.1,
        ponder: bool = False,
        color: int | None = None,
        callback: Callable[[List[Candidate]], None] | None = None,
        interval: float | None = None,
    ) -> Candidate:
        '''Returns a random move.
        Args:
            width (int): Number of candidate moves
            timelimit (float): Time limit (seconds)
            temperature (float): Temperature parameter
            noise (float): Strength of the Gumbel noise in the search
            delta (float): Acceptable decrease in win rate
            ponder (bool): True to continue searching
            color (int | None): Color to search (the current turn if None)
            callback (Callable | None): Receiver of interim candidates; no reports if None
            interval (float | None): Report interval in seconds; no reports if None or 0 or less
        Returns:
            Candidate: Candidate move
        '''
        # Fix the dynamic search conditions once before starting the search
        width = normalize_int('width', width, 1)
        timelimit = normalize_timelimit(timelimit)
        temperature = normalize_float('temperature', temperature, 1e-3)
        noise = normalize_float('noise', noise)
        delta = min(normalize_float('delta', delta), 1.0)
        interval = finite_float('interval', interval) if interval is not None else 0.0

        # Use temperature 1.0 for the search and apply the given one to the final draw
        started_at = time.monotonic()
        deadline = started_at + timelimit
        next_report = started_at + interval if callback is not None and interval > 0 else None
        self.native.start_evaluation(True, width, 1.0, noise, color)
        self._wait_evaluation(
            width + 1, deadline, ponder, callback, interval, next_report=next_report)

        # Create the list of candidate moves
        candidates = self._get_candidates()

        # Keep all searched candidates for log statistics
        evaluated_candidates = candidates

        # Get the maximum expected win rate
        max_win_chance = max(c.win_chance for c in candidates)

        # Exclude candidate moves with expected win rate less than max_win_chance - delta
        candidates = [
            c for c in candidates if c.win_chance >= max_win_chance - delta]

        # Convert the policy values into selection probabilities
        max_policy = max(c.policy for c in candidates)
        probs = [(c.policy / max_policy)**(1 / temperature) for c in candidates]

        # Return a randomly selected candidate move
        candidate = random.choices(candidates, weights=probs, k=1)[0]

        # Log the search results and the selected candidate
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                'Evaluation: %d visits (batch fill rate=%.2f, cache hit rate=%.2f)',
                sum(c.visits for c in evaluated_candidates),
                self.processor.get_batch_fill_rate(),
                self.processor.get_cache_hit_rate())
            LOGGER.debug(candidate)

        # Return the randomly selected candidate
        return candidate

    def evaluate(
        self,
        visits: int,
        timelimit: float = 120.0,
        equally: bool = False,
        criterion: str = 'value',
        width: int | None = None,
        temperature: float = 1.0,
        noise: float = 0.0,
        ponder: bool = False,
        extends: int = 0,
        color: int | None = None,
        callback: Callable[[List[Candidate]], None] | None = None,
        interval: float | None = None,
        stop_event: Event | None = None,
    ) -> List[Candidate]:
        '''Evaluates the board.
        Args:
            visits (int): Target number of visits
            timelimit (float): Time limit including re-searches (seconds)
            equally (bool): True to visit first moves equally, False to use PUCB, etc.
            criterion (str): Priority criterion of candidates ('value' or 'visits')
            width (int): Search width (candidates up to this width are searched; 0 for automatic)
            temperature (float): Temperature parameter of the search
            noise (float): Strength of the Gumbel noise in the search
            ponder (bool): True to continue searching
            extends (int): Maximum number of re-searches
            color (int | None): Color to search (the current turn if None)
            callback (Callable | None): Receiver of interim candidates; no reports if None
            interval (float | None): Report interval in seconds; no reports if None or 0 or less
            stop_event (Event | None): Event that stops the search when set; unused if None
        Returns:
            List[Candidate]: List of candidate moves
        '''
        # Keep setting validation out of the re-search and candidate loops
        visits = normalize_int('visits', visits)
        timelimit = normalize_timelimit(timelimit)
        temperature = normalize_float('temperature', temperature, 1e-3)
        noise = normalize_float('noise', noise)
        width = normalize_int('width', width) if width is not None else 0
        extends = normalize_int('extends', extends)
        interval = finite_float('interval', interval) if interval is not None else 0.0
        if criterion not in ('value', 'visits'):
            raise ValueError('Unknown candidate criterion.')

        # Set the deadline and the visit increment shared by re-searches
        started_at = time.monotonic()
        deadline = started_at + timelimit
        next_report = started_at + interval if callback is not None and interval > 0 else None
        additional_visits = max(visits // 2, 1)
        candidates: List[Candidate] = []
        repeats = 0

        # Run the initial search and at most the requested number of extensions
        while repeats <= extends:
            # Skip re-searches with less than one second left or after a stop request
            remaining_time = max(deadline - time.monotonic(), 0.0)

            if repeats > 0 and remaining_time < 1.0:
                break

            if repeats > 0 and stop_event is not None and stop_event.is_set():
                break

            # Increase the cumulative visit target from the initial requested count
            target_visits = min(visits + repeats * additional_visits, 0x7fffffff)

            # Evaluate the board
            LOGGER.debug('Evaluation: %d visits, %.1f seconds', target_visits, remaining_time)

            # Re-searches with the same color keep the native accumulated visits and tree
            self.native.start_evaluation(equally, width, temperature, noise, color)

            # Subtract the time spent starting the search from the time limit
            next_report = self._wait_evaluation(
                target_visits, deadline, ponder, callback, interval, criterion, next_report,
                stop_event)

            # Create the list of candidate moves
            candidates = self._get_candidates(criterion)

            # Add a pass candidate when no candidates are available
            if not candidates:
                candidates.append(self.get_pass_candidate())

            # Output search statistics and candidates
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    'Evaluation: %d visits (batch fill rate=%.2f, cache hit rate=%.2f)',
                    sum(c.visits for c in candidates),
                    self.processor.get_batch_fill_rate(),
                    self.processor.get_cache_hit_rate())
                for candidate in candidates:
                    LOGGER.debug(candidate)

            # Stop if the selected move has a win chance outside the extension range
            if not (0.05 < candidates[0].win_chance < 0.95):
                break

            # Stop unless another candidate has at least two thirds of the selected visits
            if not any(c.visits * 3 >= candidates[0].visits * 2 for c in candidates[1:]):
                break

            # Advance the extension count
            repeats += 1

        # Return the latest list of candidates
        return candidates

    def stop_evaluation(self) -> None:
        '''Stop if pondering.
        Returns:
            None: No return value.
        '''
        self.native.wait_evaluation(0, 0.0, True)

    def get_predicted_territories(self) -> np.ndarray:
        '''Predicts the final territories of the current board.
        Returns:
            np.ndarray: Predicted territories from Black's perspective
        '''
        # Get the settled territories of the board before the C++ territory computation
        board_territories = self.get_board().get_fixed_territories()

        # Get predicted territories from the C++ root node
        predicted_territories = self.native.get_predicted_territories()

        # Apply the board's settled territories to the predictions
        fixed_positions = board_territories != COLOR_EMPTY
        predicted_territories[fixed_positions] = board_territories[fixed_positions]

        return predicted_territories

    def get_color(self) -> int:
        '''Return the color of the next stone to be placed.
        Returns:
            int: Stone color
        '''
        return self.native.get_color()

    def get_board(self) -> Board:
        '''Return board data.
        Returns:
            Board: Board data
        '''
        board = Board(self.width, self.height)
        self.native.copy_board_to(board.native)
        return board

    def is_repeated_board(self, board: Board) -> bool:
        '''Checks whether the arrangement appears in the current position or the game history.

        Args:
            board (Board): Board to compare
        Returns:
            bool: True if a position with the same arrangement exists, regardless of superko or turn
        '''
        return self.native.is_repeated_board(board.native)

    def get_captured(self, color: int) -> int:
        '''Return the number of captured stones of the specified color.
        Args:
            color (int): Stone color
        Returns:
            int: Number of captured stones
        '''
        return self.native.get_captured(color)

    def get_predicted_score(self) -> float:
        '''Get the predicted score difference of the current board.
        Returns:
            float: Predicted score difference from Black's perspective
        '''
        return self.native.get_predicted_score()

    def __str__(self) -> str:
        '''Get the string representation of the search tree.
        Returns:
            str: String representation
        '''
        return self.native.to_string()
