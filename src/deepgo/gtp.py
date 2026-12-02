import json
import logging
import math
import re
import struct
import subprocess
import sys
from io import TextIOWrapper
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any, Callable, Dict, List, TextIO, Tuple

import numpy as np
from deepgo.record import Record

from .board import (Board, get_array_string, get_color_name,
                    get_handicap_positions, get_opposite_color,
                    is_valid_position)
from .config import (COLOR_BLACK, COLOR_EMPTY, COLOR_WHITE, DEFAULT_KOMI,
                     DEFAULT_MAX_VISITS, DEFAULT_PUCB_CONSTANT_BASE,
                     DEFAULT_PUCB_CONSTANT_INIT, DEFAULT_PUCB_MIN_VISITS_RATE,
                     DEFAULT_SIZE, MODEL_BOARD_SIZE, MOVE_PASS, NAME, RULE_CH,
                     RULE_COM, RULE_JP, VERSION)
from .exception import GoException, GTPCommandError
from .player import Candidate, Player
from .processor import Processor
from .validation import (MAX_INITIAL_KOMI, MAX_TIMELIMIT, normalize_float,
                         normalize_int, normalize_pucb_base,
                         normalize_timelimit, validate_game_settings)

LOGGER = logging.getLogger(__name__)
DEFAULT_DISPLAY_TIMEOUT = 5.0
DISPLAY_CLOSE_TIMEOUT = 1.0
ANALYSIS_VISITS = 0x7fffffff
ANALYSIS_TIMELIMIT = MAX_TIMELIMIT
MIN_ANALYSIS_INTERVAL = 0.1

# Analysis options that do not affect behavior, and the number of values after each key
IGNORED_ANALYSIS_OPTIONS: Dict[str, int] = {
    'minmoves': 1,
    'maxmoves': 1,
    'allow': 3,
    'avoid': 3,
    'focus': 2,
    'ownershipstdev': 1,
    'movesownership': 1,
    'movesownershipstdev': 1,
    'pvvisits': 1,
    'pvedgevisits': 1,
    'noresultvalue': 1,
}


def _validate_handicap_count(size: int, handicap: int) -> None:
    '''Validates the number of fixed handicap stones for the board size.

    Args:
        size (int): Board size
        handicap (int): Number of fixed handicap stones
    Returns:
        None: No return value
    Raises:
        GTPCommandError: If the stones cannot be placed at fixed positions
    '''
    # None below 7x7, up to 4 on 7x7 and even sizes, otherwise up to 9
    if size < 7:
        max_handicap = 0
    elif size == 7 or size % 2 == 0:
        max_handicap = 4
    else:
        max_handicap = 9
    if not 2 <= handicap <= max_handicap:
        raise GTPCommandError('invalid number of stones')


def parse_gtp_int(value: str) -> int:
    '''Parses a GTP non-negative integer.

    Args:
        value (str): String representation of the number
    Returns:
        int: Integer from 0 to less than 2**31
    Raises:
        GTPCommandError: If the format or range is invalid
    '''
    # Accept only ASCII digits and treat conversion errors as input errors
    if re.fullmatch(r'[0-9]+', value) is None:
        raise GTPCommandError('syntax error')

    try:
        result = int(value)
    except (ValueError, OverflowError) as error:
        raise GTPCommandError('syntax error') from error

    # Reject values outside the GTP integer range even if Python can convert them
    if not 0 <= result <= 2**31 - 1:
        raise GTPCommandError('syntax error')

    return result


def parse_gtp_float(value: str) -> float:
    '''Parses a GTP floating-point number.

    Args:
        value (str): String representation of the number
    Returns:
        float: Finite value within the single-precision range
    Raises:
        GTPCommandError: If the format or range is invalid
    '''
    # Allow signs, decimal points and exponents
    pattern = r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
    if re.fullmatch(pattern, value) is None:
        raise GTPCommandError('syntax error')

    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise GTPCommandError('syntax error') from error

    # Reject NaN, infinity and values beyond single precision before passing them to C++
    if not math.isfinite(result) or abs(result) > float(np.finfo(np.float32).max):
        raise GTPCommandError('syntax error')

    return result


def gtp_string_to_position(s: str, width: int, height: int) -> Tuple[int, int] | None:
    '''Convert GTP string representation to coordinate values.
    Returns (-1, -1) for pass, and None for resign.
    Args:
        s (str): GTP string representation
        width (int): Board width
        height (int): Board height
    Returns:
        Tuple[int, int]: Coordinate values
    '''
    if s.lower() == 'pass':
        return MOVE_PASS
    elif s.lower() == 'resign':
        return None

    if re.fullmatch(r'[A-HJ-Ta-hj-t][0-9]+', s) is None:
        raise GTPCommandError('syntax error')

    x = s[0].upper().encode('ascii')[0] - 65
    x = x - 1 if x > 8 else x
    y = height - parse_gtp_int(s[1:])

    if not is_valid_position((x, y), width, height):
        raise GTPCommandError('syntax error')

    return (x, y)


def gtp_string_to_color(s: str) -> int | None:
    '''Convert string representation to stone color.
    Args:
        s (str): String representation
    Returns:
        int | None: Stone color
    '''
    s = s.lower().strip()

    if s in ('b', 'black'):
        return COLOR_BLACK
    elif s in ('w', 'white'):
        return COLOR_WHITE
    else:
        return None


def _parse_analysis_interval(value: str) -> float | None:
    '''Converts the output interval of the analysis extensions to seconds.

    Args:
        value (str): Output interval in centiseconds
    Returns:
        float | None: Output interval (seconds); None for 0, meaning no interim output
    Raises:
        GTPCommandError: If the value is not a valid integer
    '''
    centiseconds = parse_gtp_int(value)

    # Treat 0 as no interim output and clamp positive values to the minimum interval
    if centiseconds == 0:
        return None

    return max(centiseconds / 100, MIN_ANALYSIS_INTERVAL)


def _parse_analysis_args(args: List[str]) -> Tuple[int | None, float | None, bool, bool]:
    '''Parses the analysis extension arguments and extracts the settings in use.

    Args:
        args (List[str]): Arguments without the command name
    Returns:
        Tuple[int | None, float | None, bool, bool]: Color, interval (s), rootInfo, ownership.
            Defaults are no color, no interim output (None) and neither extra output
    Raises:
        GTPCommandError: If a used value is invalid or a known option lacks values
    '''
    color: int | None = None
    interval: float | None = None
    rootinfo = False
    ownership = False
    arg_idx = 0

    # Take a leading color and bare number first, distinct from those inside options
    if args:
        color = gtp_string_to_color(args[0])
        if color is not None:
            arg_idx += 1

    if (arg_idx < len(args)
            and re.match(r'[+-]?(?:[0-9]|\.[0-9])', args[arg_idx]) is not None):
        interval = _parse_analysis_interval(args[arg_idx])
        arg_idx += 1

    # Prepare all known keys so parsing can resume after unknown arguments
    known_options = {'interval', 'rootinfo', 'ownership'} | IGNORED_ANALYSIS_OPTIONS.keys()

    while arg_idx < len(args):
        key = args[arg_idx].lower()
        arg_idx += 1

        if key in ('interval', 'rootinfo', 'ownership'):
            if arg_idx >= len(args):
                raise GTPCommandError('syntax error')

            value = args[arg_idx]
            arg_idx += 1

            # Validate used values before applying them; for duplicate keys the last one wins
            if key == 'interval':
                interval = _parse_analysis_interval(value)
            else:
                if value.lower() not in ('true', 'false'):
                    raise GTPCommandError('syntax error')

                if key == 'rootinfo':
                    rootinfo = value.lower() == 'true'
                else:
                    ownership = value.lower() == 'true'
        elif key in IGNORED_ANALYSIS_OPTIONS:
            count = IGNORED_ANALYSIS_OPTIONS[key]
            values = args[arg_idx:arg_idx + count]

            # Skip only options with all their values, without consuming the next key as a value
            if len(values) != count or any(value.lower() in known_options for value in values):
                raise GTPCommandError('syntax error')

            arg_idx += count
        else:
            # Ignore unknown keys and values up to the next known key, without reparsing them
            while arg_idx < len(args) and args[arg_idx].lower() not in known_options:
                arg_idx += 1

    return (color, interval, rootinfo, ownership)


def gtp_position_to_string(p: Tuple[int, int] | None, width: int, height: int) -> str:
    '''Convert coordinate values to GTP string representation.
    Args:
        p (Tuple[int, int] | None): Coordinate values
        width (int): Board width
        height (int): Board height
    Returns:
        str: GTP string representation
    '''
    if p is None:
        return 'resign'

    x, y = p

    if not is_valid_position(p, width, height):
        return 'PASS'

    x = x + 1 if x >= 8 else x
    x_char = struct.pack('B', 65 + x).decode('ascii')
    y_char = str(height - y)

    return f'{x_char}{y_char}'


def gtp_color_to_string(c: int) -> str:
    '''Convert stone color to string representation.
    Args:
        c (int): Stone color
    Returns:
        str: String representation
    '''
    if c == COLOR_BLACK:
        return 'black'
    elif c == COLOR_WHITE:
        return 'white'
    else:
        raise GoException(f'{c} is not color')


def gtp_args_to_color(args: List[str]) -> int | None:
    '''Get color from argument list.
    Args:
        args (List[str]): Argument list
    Returns:
        int | None: Stone color
    '''
    for arg in args:
        color = gtp_string_to_color(arg)

        if color is not None:
            return color

    return None


def lz_candidate_to_string(
    order: int,
    candidate: Candidate,
    width: int,
    height: int,
) -> str:
    '''Convert candidate move to LeelaZero string representation.
    Args:
        order (int): Priority
        candidate (Candidate): Candidate move
        width (int): Board width
        height (int): Board height
    Returns:
        str: LeelaZero string representation
    '''
    candidate_text = (
        f'info move {gtp_position_to_string(candidate.pos, width, height)}'
        f' visits {candidate.visits}'
        f' winrate {int(candidate.win_chance * 10000)}'
        f' lcb {int(candidate.win_chance_lcb * 10000)}'
        f' prior {int(candidate.policy * 10000)}'
        f' order {order}')

    if len(candidate.variations) != 0:
        variations = ' '.join(
            gtp_position_to_string(p[0], width, height) for p in candidate.variations)
        candidate_text += f' pv {variations}'

    return candidate_text.strip()


def lz_candidates_to_string(
    candidates: List[Candidate],
    territories: np.ndarray,
    score: float,
    width: int,
    height: int,
    rootinfo: bool,
    ownership: bool,
) -> str:
    '''Convert list of candidate moves to LeelaZero string representation.
    Args:
        candidates (List[Candidate]): List of candidate moves
        territories (np.ndarray): Territory data (not used, ignored)
        score (float): Predicted score difference
        width (int): Board width
        height (int): Board height
        rootinfo (bool): True if root info should be output (not used, always disabled)
        ownership (bool): True if ownership should be output (not used, always disabled)
    Returns:
        str: LeelaZero string representation
    '''
    return ' '.join(
        lz_candidate_to_string(o, c, width, height)
        for o, c in enumerate(candidates))


def kata_candidate_to_string(
    order: int,
    candidate: Candidate,
    width: int,
    height: int,
) -> str:
    '''Convert candidate move to KataGo string representation.
    Args:
        order (int): Priority
        candidate (Candidate): Candidate move
        width (int): Board width
        height (int): Board height
    Returns:
        str: KataGo string representation
    '''
    candidate_text = (
        f'info move {gtp_position_to_string(candidate.pos, width, height)}'
        f' visits {candidate.visits}'
        f' winrate {candidate.win_chance:.4f}'
        f' lcb {candidate.win_chance_lcb:.4f}'
        f' prior {candidate.policy:.4f}'
        f' order {order}')

    if len(candidate.variations) != 0:
        variations = ' '.join(
            gtp_position_to_string(p[0], width, height) for p in candidate.variations)
        candidate_text += f' pv {variations}'

    return candidate_text.strip()


def kata_candidates_to_root_info(candidates: List[Candidate]) -> Tuple[int, float, float]:
    '''Creates root information for the side to move from visit-weighted candidate averages.

    Args:
        candidates (List[Candidate]): Candidates for the same color, with non-negative visits
    Returns:
        Tuple[int, float, float]: Total visits, average win rate, average score for the mover.
            Returns (0, 0.5, 0.0) as empty values when the total visits are 0
    '''
    # Sum the visits of the candidates and avoid division by zero when empty
    visits = sum(candidate.visits for candidate in candidates)
    if visits == 0:
        return (0, 0.5, 0.0)

    # Win rates are already from the mover's view; average over candidates with visits
    win_chance = math.fsum(
        candidate.visits * candidate.win_chance
        for candidate in candidates if candidate.visits > 0) / visits

    # Average the black-based score and convert it to the mover's point of view
    score = math.fsum(
        candidate.visits * candidate.score
        for candidate in candidates if candidate.visits > 0) / visits

    return (visits, win_chance, score * candidates[0].color)


def kata_territory_to_ownership(territory: np.ndarray, color: int) -> float:
    '''Converts the territory probabilities of a point into expected ownership for the mover.

    Args:
        territory (np.ndarray): Probabilities of one point in the order white, neutral, black
        color (int): Color to move; 1 for black and -1 for white
    Returns:
        float: Expected ownership from -1 to 1, positive for the side to move
    '''
    # Compute the expectation with white -1, neutral 0, black 1 and convert to the mover
    return (float(territory[2]) - float(territory[0])) * color


def kata_candidates_to_string(
    candidates: List[Candidate],
    territories: np.ndarray,
    score: float,
    width: int,
    height: int,
    rootinfo: bool,
    ownership: bool,
) -> str:
    '''Converts candidates and visit-weighted root information to the KataGo format.
    Args:
        candidates (List[Candidate]): List of candidate moves
        territories (np.ndarray): Territory data
        score (float): Predicted score (unused; the candidates' scores are aggregated)
        width (int): Width of the board
        height (int): Height of the board
        rootinfo (bool): True to output rootInfo
        ownership (bool): True to output ownership
    Returns:
        str: KataGo string representation
    '''
    output_texts = []

    # Create candidate move string
    candidates_text = ' '.join(
        kata_candidate_to_string(o, c, width, height)
        for o, c in enumerate(candidates))
    output_texts.append(candidates_text)

    # Create rootInfo string
    if rootinfo:
        visits, win_chance, root_score = kata_candidates_to_root_info(candidates)
        root_text = (
            f'rootInfo winrate {win_chance:.4f} visits {visits} scoreLead {root_score:.1f}')
        output_texts.append(root_text)

    # Create territory string
    if ownership:
        def territory_to_string(t: np.ndarray) -> str:
            '''Formats the expected ownership of a point with two decimal places.

            Args:
                t (np.ndarray): Probabilities of one point in the order white, neutral, black
            Returns:
                str: Expected ownership for the side to move
            '''
            v = kata_territory_to_ownership(t, candidates[0].color)
            return f'{v:.2f}'

        ownership_values = ' '.join(
            territory_to_string(territories[:, y, x]) for y, x in np.ndindex(height, width))
        ownership_text = f'ownership {ownership_values}'
        output_texts.append(ownership_text)

    return ' '.join(output_texts)


def cgos_candidates_to_string(
    candidates: List[Candidate],
    territories: np.ndarray,
    score: float,
    width: int,
    height: int,
    rootinfo: bool,
    ownership: bool,
) -> str:
    '''Converts candidates and visit-weighted root information to the CGOS format.
    Args:
        candidates (List[Candidate]): List of candidate moves
        territories (np.ndarray): Territory data
        score (float): Predicted score (unused; the candidates' scores are aggregated)
        width (int): Width of the board
        height (int): Height of the board
        rootinfo (bool): True to output rootInfo (unused; always enabled)
        ownership (bool): True to output ownership (unused; always enabled)
    Returns:
        str: CGOS string representation
    '''
    # Variable holding the candidate data
    root_values: Dict[str, Any] = {}

    # Set the rootInfo values
    visits, win_chance, root_score = kata_candidates_to_root_info(candidates)
    root_values['winrate'] = win_chance
    root_values['score'] = root_score
    root_values['visits'] = visits

    # Create candidate move string
    move_values: List[Dict[str, Any]] = []

    for candidate in candidates:
        variations = ' '.join(
            gtp_position_to_string(p[0], width, height) for p in candidate.variations)

        move_values.append({
            'move': gtp_position_to_string(candidate.pos, width, height),
            'winrate': candidate.win_chance,
            'prior': candidate.policy,
            'pv': variations,
            'visits': candidate.visits,
        })

    root_values['moves'] = move_values

    # Set territory values
    def territory_to_string(t: np.ndarray) -> str:
        '''Encodes the expected ownership of a point as one CGOS character.

        Args:
            t (np.ndarray): Probabilities of one point in the order white, neutral, black
        Returns:
            str: Character quantizing the expected ownership for the side to move
        '''
        # Encode the shared expected ownership with the existing clamping and quantization
        c = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+'
        v = kata_territory_to_ownership(t, candidates[0].color)
        return c[round(max(0, min((v + 1) / 2, 1)) * 62)]

    root_values['ownership'] = ''.join(
        territory_to_string(territories[:, y, x]) for y, x in np.ndindex(height, width))

    return json.dumps(root_values)


class Display(object):
    '''Class that displays the board.'''

    def __init__(
        self, cmd: str, timeout: float = DEFAULT_DISPLAY_TIMEOUT, size: int = DEFAULT_SIZE
    ) -> None:
        '''Initializes the board display object.
        Args:
            cmd (str): Command to run the board display application
            timeout (float): Maximum time to wait for a whole command exchange (seconds)
            size (int): Board size to display
        Raises:
            ValueError: If the timeout or the board size is invalid
            OSError: Communication failure or timeout during initialization
        '''
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError('Display timeout must be finite and greater than 0.')

        if not isinstance(size, int) or not 2 <= size <= MODEL_BOARD_SIZE:
            raise ValueError('Invalid display board size.')

        # Use a result queue per request and handle all I/O in a single worker
        self._timeout = timeout
        self._size = DEFAULT_SIZE
        self._requests: Queue[
            Tuple[Tuple[str, ...], float, Queue[BaseException | None]] | None
        ] = Queue()
        self._stopped = Event()
        self._close_lock = Lock()
        self._close_started = False
        self._pipe = subprocess.Popen(cmd.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._worker = Thread(target=self._run, daemon=True)

        # Clean up the created process even if initialization fails midway
        try:
            self._worker.start()
            self.synchronize(size, None, [])
        except BaseException:
            self.close()
            raise

    def wait(self) -> None:
        '''Wait until display process finishes.
        Returns:
            None: No return value.
        '''
        self._pipe.wait()

    def close(self) -> None:
        '''Stops new sends and terminates the display process and worker with a deadline.

        Returns:
            None: No return value
        '''
        # Record the start of cleanup once, separately from the stopped state
        with self._close_lock:
            if self._close_started:
                return
            self._close_started = True
            self._stopped.set()
            self._requests.put(None)

        # Kill the process if it ignores termination and bound the wait for reaping
        try:
            if self._pipe.poll() is None:
                self._pipe.terminate()
            self._pipe.wait(timeout=DISPLAY_CLOSE_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._pipe.kill()
                self._pipe.wait(timeout=DISPLAY_CLOSE_TIMEOUT)
            except (OSError, subprocess.TimeoutExpired):
                LOGGER.exception('Display process cleanup failed')
        finally:
            # The worker closes the pipes, so do not wait for the stream lock while reading
            if self._worker.ident is not None:
                # If the worker has started, join it with a deadline after the stop request
                self._worker.join(timeout=DISPLAY_CLOSE_TIMEOUT)
                if self._worker.is_alive():
                    LOGGER.warning('Display worker did not stop before the cleanup deadline')
            else:
                # If the worker could not start, close the unused pipes here
                self._close_pipes()

    def play(self, pos: Tuple[int, int], color: int) -> None:
        '''Display a stone on the board.
        Args:
            pos (Tuple[int, int]): Coordinates to place stone
            color (int): Color of the stone to place
        Returns:
            None: No return value.
        '''
        pos_str = gtp_position_to_string(pos, self._size, self._size)
        color_str = 'b' if color == COLOR_BLACK else 'w'

        self.send(f'play {color_str} {pos_str}')

    def synchronize(
        self, size: int, initial_board: Board | None,
        moves: List[Tuple[Tuple[int, int], int]],
    ) -> None:
        '''Rebuilds the displayed board from the initial setup and the move history.

        Args:
            size (int): Board size to display
            initial_board (Board | None): Initial board before moves; an empty board if None
            moves (List[Tuple[Tuple[int, int], int]]): History of move positions and colors
        Returns:
            None: No return value
        Raises:
            ValueError: If the board size or the initial board size is invalid
            OSError: If resynchronization fails or exceeds the overall deadline
        '''
        # Before sending, ensure the board size is an integer within the supported range
        if not isinstance(size, int) or not 2 <= size <= MODEL_BOARD_SIZE:
            raise ValueError('Invalid display board size.')

        # Collect setup stones as (position, color) pairs separately from the moves
        positions: List[Tuple[Tuple[int, int], int]] = []

        if initial_board is not None:
            # Prevent displaying an initial board of another size in the wrong coordinates
            if initial_board.get_width() != size or initial_board.get_height() != size:
                raise ValueError('Initial board size does not match display size.')

            # Display the capture-free initial position, black then white, before the moves
            colors = initial_board.get_colors()

            for color in (COLOR_BLACK, COLOR_WHITE):
                # Swap array row/column into x/y coordinates and convert to Python integers
                positions.extend(((int(x), int(y)), color)
                                 for y, x in np.argwhere(colors == color))

        # Reset to an empty board regardless of boardsize and replay moves including passes
        messages = [f'boardsize {size}', 'clear_board']

        # Follow the setup with the moves in order, reproducing captures
        for pos, color in positions + list(moves):
            # Compute GTP coordinates for the target size and convert passes to play commands
            pos_str = gtp_position_to_string(pos, size, size)
            color_str = 'b' if color == COLOR_BLACK else 'w'
            messages.append(f'play {color_str} {pos_str}')

        # Run the commands under one shared deadline that responses do not extend
        self.send_many(messages)

        # Use the size for later moves only after all commands succeeded
        self._size = size

    def send(self, message: str) -> None:
        '''Queues a display command and waits for completion or an error within the deadline.

        Args:
            message (str): Display command
        Returns:
            None: No return value
        Raises:
            TimeoutError: If the command exchange does not finish within the deadline
            OSError: If the display is stopped or the exchange fails
        '''
        self.send_many([message])

    def send_many(self, messages: List[str]) -> None:
        '''Runs commands in order under one deadline and waits for all responses.

        Args:
            messages (List[str]): Commands to send
        Returns:
            None: No return value
        Raises:
            TimeoutError: If the whole exchange does not finish within the deadline
            OSError: If the display is stopped or any exchange fails
        '''
        deadline = monotonic() + self._timeout

        if self._stopped.is_set():
            raise BrokenPipeError('Display connection closed')

        # Wait from queueing to completion under one deadline that responses do not extend
        result: Queue[BaseException | None] = Queue(maxsize=1)
        self._requests.put((tuple(messages), deadline, result))

        try:
            error = result.get(timeout=max(deadline - monotonic(), 0.0))
        except Empty as error:
            # Disable this connection so late responses are not taken for the next request
            self._stopped.set()
            self._requests.put(None)
            raise TimeoutError('Display response timed out') from error

        if error is not None:
            raise error

    def _run(self) -> None:
        '''Processes requests in order, reports results and closes the pipes at the end.

        Returns:
            None: No return value
        '''
        try:
            # Handle all I/O in this worker so command sequences of requests do not interleave
            while not self._stopped.is_set():
                # Wait for the next request and leave the loop on None, the stop signal
                request = self._requests.get()
                if request is None:
                    break

                # Unpack the commands, the request deadline and the caller's result queue
                messages, deadline, result = request

                # Do not run requests taken from the queue after stopping
                try:
                    for message in messages:
                        if self._stopped.is_set():
                            raise BrokenPipeError('Display connection closed')

                        # Stop running further commands at the same deadline the caller waits for
                        if monotonic() >= deadline:
                            raise TimeoutError('Display response timed out')

                        # Receive each response completely before moving on to the next command
                        self._send_and_receive(message)

                    # Do not report success if the last response arrived after the deadline
                    if monotonic() >= deadline:
                        raise TimeoutError('Display response timed out')
                except BaseException as error:
                    # Report the failure and skip the remaining commands and later requests
                    self._stopped.set()
                    result.put_nowait(error)
                    break

                # Notify the caller with None that all commands finished within the deadline
                result.put_nowait(None)
        finally:
            # Report pending requests as disconnected to wake waiting callers
            self._stopped.set()
            while True:
                try:
                    # During shutdown, drain only queued requests without waiting for new ones
                    request = self._requests.get_nowait()
                except Empty:
                    break

                if request is not None:
                    # Except for the None stop signal, send a disconnect error to each result queue
                    request[2].put_nowait(BrokenPipeError('Display connection closed'))

            # The I/O worker closes the pipes itself to avoid I/O races with other threads
            self._close_pipes()

    def _close_pipes(self) -> None:
        '''Closes the pipes from the worker, or from the caller if the worker never started.

        Returns:
            None: No return value
        '''
        for stream in (self._pipe.stdin, self._pipe.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    LOGGER.exception('Display pipe close failed')

    def _send_and_receive(self, message: str) -> None:
        '''Writes a command and reads up to the empty line ending the response (worker only).

        Args:
            message (str): Display command
        Returns:
            None: No return value
        Raises:
            OSError: On a failure response, an invalid response or a disconnect
        '''
        # Ensure the pipes for communicating with the display process exist
        assert self._pipe.stdin is not None
        assert self._pipe.stdout is not None

        # Send the command in UTF-8 with LF and flush so the display starts processing
        self._pipe.stdin.write(message.encode())
        self._pipe.stdin.write(b'\n')
        self._pipe.stdin.flush()
        LOGGER.debug('Display: send=%s', message)

        # Buffer bytes up to a newline and decode only complete lines
        line = b''

        # Keep the response lines and include them with the command in errors
        response: List[str] = []

        while True:
            # Stop receiving after the connection stops, even if partial responses keep coming
            if self._stopped.is_set():
                raise BrokenPipeError('Display connection closed')

            # Read byte by byte to detect LFs and the empty line ending a response
            c = self._pipe.stdout.read(1)

            # Detect that the display exited instead of repeating empty reads
            if c == b'':
                raise BrokenPipeError('Display connection closed')

            # Ignore CR everywhere, including the response body, per the GTP newline rules
            if c == b'\r':
                continue
            # Append non-LF bytes to the current line and continue until it is complete
            if c != b'\n':
                line += c
                continue

            # Report invalid encodings to the caller as display connection failures
            try:
                line_text = line.decode()
            except UnicodeError as error:
                raise OSError(f'Invalid display response to {message}: invalid encoding') from error

            # Clear the buffer for the next line before processing the completed line
            line = b''

            if not line_text.strip():
                # Skip empty lines outside responses; only an empty line after one ends it
                if not response:
                    continue

                if response[0].startswith('?'):
                    # Report failure responses with their body to keep the display's reason
                    detail = '\n'.join(response)
                    raise OSError(f'Display command failed: {message}: {detail}')

                # The successful response is complete, so this exchange is done
                return
            # Validate the response type from the first line only and keep the body as is
            if not response and not line_text.startswith(('=', '?')):
                raise OSError(f'Invalid display response to {message}: {line_text}')

            response.append(line_text)
            LOGGER.debug('Display: recv=%s', line_text)


class GTPEngine(object):
    '''Class for running Go AI as a GTP engine.'''

    def __init__(
        self,
        processor: Processor,
        threads: int,
        visits: int,
        extends: int = 0,
        max_visits: int = DEFAULT_MAX_VISITS,
        criterion: str = 'value',
        temperature: float = 1.0,
        randomness: float = 0.0,
        rule: int = RULE_CH,
        boardsize: int = DEFAULT_SIZE,
        komi: float = DEFAULT_KOMI,
        superko: bool = False,
        pucb_constant_init: float = DEFAULT_PUCB_CONSTANT_INIT,
        pucb_constant_base: float = DEFAULT_PUCB_CONSTANT_BASE,
        pucb_min_visits_rate: float = DEFAULT_PUCB_MIN_VISITS_RATE,
        timelimit: float = 10,
        ponder: bool = False,
        resign_threshold: float = 0.0,
        resign_score: float = 0.0,
        resign_turn: int = 0,
        pass_threshold: float = 0.05,
        initial_turn: int = 0,
        client_name: str = NAME,
        client_version: str = VERSION,
        reader: TextIO = sys.stdin,
        writer: TextIO = sys.stdout,
        display: str | None = None,
    ) -> None:
        '''Creates a GTP engine.
        Args:
            processor (Processor): Inference processor object
            threads (int): Number of threads to use
            visits (int): Target number of visits
            extends (int): Maximum number of re-searches
            max_visits (int): Maximum number of visits
            criterion (str): Priority criterion of candidates ('value' or 'visits')
            temperature (float): Temperature parameter of the search
            randomness (float): Randomness of the number of visits
            rule (int): Game rule
            komi: float: Komi value
            superko (bool): True if the superko rule is applied
            pucb_constant_init (float): Initial value of the PUCB upper confidence constant
            pucb_constant_base (float): Base value of the PUCB upper confidence constant
            pucb_min_visits_rate (float): Minimum visit rate of child nodes prioritized by PUCB
            timelimit (float): Maximum thinking time
            ponder (bool): True to keep analyzing while the opponent is thinking
            resign_threshold (float): Win rate at which to resign
            resign_score (float): Score difference at which to resign
            resign_turn (int): Minimum number of turns before resigning
            pass_threshold (float): Under JP rules, right after an opponent pass, pass if the
                win rate difference to the planned move is at most this value (negative becomes 0)
            initial_turn (int): Number of initial turns played randomly
            client_name (str): Display name of the client
            client_version (str): Display version of the client
            reader (TextIO): Stream of input commands. Pass a TextIOWrapper before any reads.
                Custom streams must split lines on LF and keep CR unchanged.
            writer (TextIO): Stream for the output.
                Custom streams must send LF without automatic conversion.
            display (str | None): Display command
        '''
        # Adjust and validate the settings before starting the display or a game
        validate_game_settings(boardsize, boardsize, komi, rule)
        threads = normalize_int('threads', threads, 1)
        visits = normalize_int('visits', visits)
        max_visits = normalize_int('max_visits', max_visits, 1)
        extends = normalize_int('extends', extends)
        temperature = normalize_float('temperature', temperature, 1e-3)
        randomness = min(normalize_float('randomness', randomness), 2.0)
        pucb_constant_init = normalize_float('pucb_constant_init', pucb_constant_init)
        pucb_constant_base = normalize_pucb_base(pucb_constant_base)
        pucb_min_visits_rate = normalize_float('pucb_min_visits_rate', pucb_min_visits_rate)
        timelimit = normalize_timelimit(timelimit)
        resign_threshold = min(normalize_float('resign_threshold', resign_threshold), 1.0)
        resign_score = normalize_float('resign_score', resign_score)
        resign_turn = normalize_int('resign_turn', resign_turn)
        pass_threshold = normalize_float('pass_threshold', pass_threshold)
        initial_turn = normalize_int('initial_turn', initial_turn)
        if criterion not in ('value', 'visits'):
            raise ValueError('Unknown candidate criterion.')

        self.processor = processor
        self.threads = threads
        self.player: Player | None = None
        self.moves: List[Tuple[Tuple[int, int], int]] = []
        self.handicap: int = 0
        self._initial_board: Board | None = None
        self._initial_color = COLOR_BLACK
        self._display_updates_suspended = False

        self.visits = visits
        self.extends = extends
        self.max_visits = max_visits
        self.criterion = criterion
        self.temperature = temperature
        self.randomness = randomness

        self.rule = rule
        self.size = boardsize
        self.komi = komi
        self.superko = superko
        self.pucb_constant_init = pucb_constant_init
        self.pucb_constant_base = pucb_constant_base
        self.pucb_min_visits_rate = pucb_min_visits_rate
        self.timelimit = timelimit
        self.ponder = ponder

        # Keep the byo-yomi settings and the current clock of each color
        self.byo_yomi_time = 0
        self.byo_yomi_stones = 0
        self.remain_times = [-1, -1]
        self.remain_stones = [0, 0]

        self.resign_threshold = resign_threshold
        self.resign_score = resign_score
        self.resign_turn = resign_turn

        self.pass_threshold = pass_threshold

        self.initial_turn = initial_turn

        self.client_name = client_name
        self.client_version = client_version

        self.reader = reader
        self.writer = writer

        # The GTP engine stays usable even if the display fails to start or times out
        self.display: Display | None = None
        if display is not None:
            try:
                self.display = Display(display, size=self.size)
            except OSError:
                LOGGER.exception('Display initialization failed')

        # Keep the created Player with its settings and the Player reused for the next game
        self._created_player: Tuple[Player, Dict[str, Any]] | None = None
        self._idle_player: Player | None = None

        self.thread: Thread | None = None
        self._analysis_thread: Thread | None = None
        self._analysis_stopped = Event()
        self.terminated = False
        self._events: Queue[Tuple[str, str]] = Queue()
        self._input_stopped = Event()
        self._fatal_error: BaseException | None = None

    def load(self, path: str | Path) -> None:
        '''Loads an SGF file.

        Clears the current game after validating the settings. Failures during replay are
        raised without rolling back; the caller must not continue the failed game.

        Args:
            path (str | Path): Path of the SGF file
        Returns:
            None: No return value
        Raises:
            GoException: If the record or settings are invalid or the replay fails
            OSError: If reading the file fails
        '''
        # Validate before coordinates become passes and add the file name to parse errors
        try:
            record = Record(path, strict=True)
        except GoException as error:
            raise GoException(f'{path}: {error}') from error

        # Check the SGF number formats and settings before clearing the current game
        raw_size = record.properties.get('sz', str(DEFAULT_SIZE))
        raw_komi = record.properties.get('km', str(DEFAULT_KOMI))
        raw_handicap = record.properties.get('ha', '0')
        context = f'SZ[{raw_size}]'

        try:
            if re.fullmatch(r'[+-]?[0-9]+', raw_size) is None:
                raise GoException('invalid board size')
            board_size = int(raw_size)
            if not 2 <= board_size <= MODEL_BOARD_SIZE:
                raise GoException('unacceptable size')

            context = f'KM[{raw_komi}]'
            if re.fullmatch(r'[+-]?[0-9]+(?:\.[0-9]+)?', raw_komi) is None:
                raise GoException('invalid komi')
            komi = parse_gtp_float(raw_komi)

            context = f'HA[{raw_handicap}]'
            if re.fullmatch(r'[+-]?[0-9]+', raw_handicap) is None:
                raise GoException('invalid handicap')
            handicap = int(raw_handicap)
            if handicap < 0 or handicap == 1:
                raise GoException('invalid handicap')

            # Build the setup before clearing the board and reject irreproducible positions
            context = 'initial setup'
            initial_board = record.create_initial_board()
        except (GoException, GTPCommandError, ValueError, OverflowError) as error:
            raise GoException(f'{path}: {context}: {error}') from error

        def apply_command(
            command: Callable[[List[str]], Tuple[bool, str, bool]],
            args: List[str], description: str
        ) -> None:
            '''Converts failures or exceptions of replay commands into descriptive exceptions.

            Args:
                command (Callable[[List[str]], Tuple[bool, str, bool]]): Command to run
                args (List[str]): Command arguments
                description (str): Description of the setting or move
            Returns:
                None: No return value
            Raises:
                GoException: If the command fails or raises an exception
            '''
            try:
                success, message, _ = command(args)
            except Exception as error:
                raise GoException(f'{path}: {description}: {error}') from error
            if not success:
                raise GoException(f'{path}: {description}: {message}')

        # Do not display intermediate positions and restore the suppression state on errors
        was_suspended = self._display_updates_suspended
        self._display_updates_suspended = True

        try:
            # Clear the previous game and handicap before applying the new record's settings
            apply_command(self._perform_command_clear_board, [], 'clear_board')
            apply_command(self._perform_command_boardsize, [str(board_size)], f'SZ[{raw_size}]')
            apply_command(self._perform_command_komi, [str(komi)], f'KM[{raw_komi}]')

            # Store the initial position separately from moves; do not derive stones from HA
            if record.initial_stones or record.initial_color != COLOR_BLACK:
                try:
                    self.player = self._create_player()
                    self.player.initialize(initial_board, record.initial_color)
                except Exception as error:
                    raise GoException(f'{path}: initial setup: {error}') from error

            self._initial_board = initial_board if record.initial_stones else None
            self._initial_color = record.initial_color
            self.handicap = handicap

            # Stop immediately at an illegal move and skip the following moves
            for number, (pos, color, _) in enumerate(record.moves, start=1):
                gtp_color = get_color_name(color)
                gtp_pos = gtp_position_to_string(pos, board_size, board_size)
                sgf_pos = '' if pos == MOVE_PASS else ''.join(chr(ord('a') + p) for p in pos)
                description = f'Move {number} {gtp_color[0].upper()}[{sgf_pos}] ({gtp_pos})'
                apply_command(self._perform_command_play, [gtp_color, gtp_pos], description)
        finally:
            self._display_updates_suspended = was_suspended

        # Only on success, send the setup and the full history to the display at once
        self._sync_display()

    def _configure_streams(self) -> None:
        '''Configures the input and output streams to use LF line breaks as in GTP.

        Returns:
            None: No return value
        Raises:
            OSError: If configuring or flushing a stream fails
            ValueError: If a stream is closed
        '''
        # Disable CR translation before reading and always write LF regardless of the OS
        for stream in (self.reader, self.writer):
            if isinstance(stream, TextIOWrapper):
                stream.reconfigure(newline='\n')

    @staticmethod
    def _preprocess_command(line: str) -> str:
        '''Removes control characters and comments from a GTP input line.

        Args:
            line (str): Input line terminated by LF, with CR preserved
        Returns:
            str: Preprocessed input; empty for blank or comment-only lines
        '''
        # Keep HT and LF and remove other ASCII control characters (including CR) and DEL
        line = ''.join(
            char for char in line if char in '\t\n' or (ord(char) >= 32 and ord(char) != 127))

        # Remove everything from the first comment mark to the end of the line
        line = line.split('#', 1)[0]

        # Convert HT to spaces and strip surrounding spaces and the trailing LF
        return line.replace('\t', ' ').strip(' \n')

    @staticmethod
    def _parse_command_id(command: str) -> Tuple[str, str]:
        '''Extracts a valid command ID and the rest from a preprocessed input.

        Args:
            command (str): Input with control characters and comments removed and HT converted
        Returns:
            Tuple[str, str]: Original ID text (empty if omitted) and the input without the ID
        Raises:
            GTPCommandError: If a numeric ID candidate has invalid characters or range
        '''
        # Split only on SPACE; names with signs or decimals stay part of the command
        token, _, remaining = command.partition(' ')
        if not token.isdecimal():
            return '', command

        # Detect and reject non-ASCII digits; keep leading zeros of valid IDs
        parse_gtp_int(token)
        return token, remaining.lstrip(' ')

    def run(self) -> None:
        '''Runs the engine in GTP mode.

        Returns:
            None: No return value
        '''
        # Read input separately so worker failures are seen even without input
        input_thread = Thread(target=self._read_commands, daemon=True)

        try:
            # Configure the stream newlines before starting the input thread
            self._configure_streams()
            input_thread.start()

            while not self.writer.closed:
                event, command = self._events.get()

                # On unrecoverable errors, close the session without running pending commands
                if event == 'fatal' or self._fatal_error is not None:
                    break

                # On EOF, let the last regular command finish and stop continuous analysis
                if event == 'eof':
                    break

                # Ignore comment lines; only an empty line without a comment stops analysis
                has_comment = '#' in command
                command = self._preprocess_command(command)

                if not command:
                    if not has_comment:
                        self._stop_analysis()

                    if self._fatal_error is not None:
                        break

                    continue

                # Finish the previous response before running the next command
                if self.thread is not None:
                    self._request_stop()
                    self.thread.join()
                    self._analysis_thread = None

                    if self._fatal_error is not None:
                        break

                LOGGER.debug('GTP command: %s', command)
                number = ''

                try:
                    # Do not fix the response ID until the ID is validated
                    number, command = self._parse_command_id(command)

                    # Reject a missing command and Unicode whitespace around the ID or in the name
                    command_name = command.partition(' ')[0]
                    if not command_name or any(char.isspace() for char in command_name):
                        raise GTPCommandError('syntax error')
                except GTPCommandError as error:
                    # Report the error after earlier responses and move on without running it
                    response = f'?{number} {error}\n\n'
                    LOGGER.debug('GTP response: %s', response)
                    self.writer.write(response)
                    self.writer.flush()
                    continue

                # Identify the quit command from the shared table and send its response explicitly
                command_name = self._normalize_command_name(command_name)
                command_entry = self._get_supported_commands().get(command_name)

                if command_entry is not None and command_entry[1] is None:
                    self.thread = None
                    self.writer.write(f'={number}\n\n')
                    self.writer.flush()
                    break

                self.terminated = False
                self._analysis_stopped.clear()
                self.thread = Thread(target=self._perform, args=(number, command))

                # Record whether it is continuous analysis before starting so early empty lines work
                self._analysis_thread = (
                    self.thread if command_entry is not None and command_entry[2] else None)

                self.thread.start()
        except Exception as error:
            LOGGER.exception('GTP session failed')
            self._fatal_error = error
        except (KeyboardInterrupt, SystemExit) as error:
            # Propagate termination requests to the caller after cleanup
            self._fatal_error = error
            raise
        finally:
            # readline on an arbitrary TextIO cannot be interrupted, so use a daemon thread
            self._input_stopped.set()
            self._request_stop()

            if self.thread is not None and self.thread.ident is not None:
                self.thread.join()

            self._analysis_thread = None

            # Stop the search on normal exit; avoid further native calls after internal errors
            if self._fatal_error is None and self.player is not None:
                try:
                    self.player.stop_evaluation()
                except Exception as error:
                    LOGGER.exception('GTP cleanup failed')
                    self._fatal_error = error
                except (KeyboardInterrupt, SystemExit) as error:
                    self._fatal_error = error

            # If no response can be sent, close the output to signal EOF to the controller
            if self._fatal_error is not None and not self.writer.closed:
                try:
                    self.writer.close()
                except Exception:
                    LOGGER.exception('GTP connection close failed')

        # Treat termination requests raised in workers as termination of the main loop
        if isinstance(self._fatal_error, (KeyboardInterrupt, SystemExit)):
            raise self._fatal_error

    def _request_stop(self) -> None:
        '''Requests the worker to stop and releases continuous analysis interval waits.

        Returns:
            None: No return value
        '''
        self.terminated = True
        self._analysis_stopped.set()

    def _wait_analysis_interval(self, deadline: float) -> bool:
        '''Waits until the output time and returns whether it was reached without a stop.

        Args:
            deadline (float): Output time based on monotonic() (seconds)
        Returns:
            bool: True if output may proceed; False if a stop was requested
        '''
        if self.terminated:
            return False

        stopped = self._analysis_stopped.wait(max(deadline - monotonic(), 0.0))

        return not stopped and not self.terminated

    def _stop_analysis(self) -> None:
        '''Stops the running continuous analysis on an empty line and waits for its response.

        Returns:
            None: No return value
        '''
        # Do nothing for finished analysis or repeated empty lines
        analysis_thread = self._analysis_thread
        self._analysis_thread = None

        if analysis_thread is None or not analysis_thread.is_alive():
            return

        # Wait for the current interval; the worker sends the end of the response
        self._request_stop()
        analysis_thread.join()
        self.thread = None

        # Stop the search regardless of ponder; avoid further calls after internal errors
        if self._fatal_error is None and self.player is not None:
            self.player.stop_evaluation()

    def _read_commands(self) -> None:
        '''Forwards input lines and end of input to the main loop.

        Returns:
            None: No return value
        '''
        try:
            while not self._input_stopped.is_set():
                command = self.reader.readline()
                if self._input_stopped.is_set():
                    return

                self._events.put(('command' if command else 'eof', command))

                if not command:
                    return
        except Exception as error:
            LOGGER.exception('GTP input failed')
            self._fail_session(error)
        except (KeyboardInterrupt, SystemExit) as error:
            self._fail_session(error)

    def _fail_session(self, error: BaseException) -> None:
        '''Reports an unrecoverable error to the main loop.

        Args:
            error (BaseException): Exception that ends the session
        Returns:
            None: No return value
        '''
        # Store the error separately from the analysis stop and wake the main loop
        self._fatal_error = error
        self._request_stop()
        self._events.put(('fatal', ''))

    def _display_move(self, pos: Tuple[int, int], color: int) -> None:
        '''Displays a move, disabling only the display on failures or timeouts.

        Args:
            pos (Tuple[int, int]): Move position
            color (int): Move color
        Returns:
            None: No return value
        '''
        self._update_display(lambda display: display.play(pos, color))

    def _sync_display(self) -> None:
        '''Resynchronizes the display from the actual initial board and the move history.

        Returns:
            None: No return value
        '''
        self._update_display(
            lambda display: display.synchronize(self.size, self._initial_board, self.moves))

    def _update_display(self, action: Callable[[Display], None]) -> None:
        '''Shared helper for update suppression and disabling the display on failures.

        Args:
            action (Callable[[Display], None]): Update to run on the display connection
        Returns:
            None: No return value
        '''
        display = self.display
        if display is None or self._display_updates_suspended:
            return
        try:
            action(display)
        except OSError:
            # Also handle TimeoutError here, keeping the updated game state and succeeding
            LOGGER.exception('Display connection failed')
            self.display = None

            try:
                display.close()
            except OSError:
                LOGGER.exception('Display close failed')

    def _get_timelimit(self, color: int) -> float:
        '''Computes the thinking time from the color's clock, bounded by the setting.

        In byo-yomi, the time is the remaining time divided by the remaining stones minus 1s.
        In main time or without byo-yomi, it is 5% of the remaining time minus 30 seconds.
        Both are clamped between 0 seconds and self.timelimit.
        Without a time limit or without a reported remaining time, self.timelimit is used.

        Args:
            color (int): Color for which to compute the thinking time
        Returns:
            float: Thinking time bounded by self.timelimit (seconds)
        '''
        # With a positive byo-yomi time and 0 stones, treat the clock as unlimited
        if self.byo_yomi_time > 0 and self.byo_yomi_stones == 0:
            return self.timelimit

        # Get the reported remaining time and stones from the color's clock
        index = 0 if color == COLOR_BLACK else 1
        remain_time = self.remain_times[index]
        remain_stones = self.remain_stones[index]

        # Without time information, use the default thinking time limit
        if remain_time < 0:
            return self.timelimit

        # In byo-yomi, divide the time by the stones with a 1s margin and the limit
        if remain_stones > 0:
            return min(self.timelimit, max(remain_time / remain_stones - 1.0, 0.0))

        # In main time or without byo-yomi, use 5% of the time left after a 30s margin
        return max(min(self.timelimit, (remain_time - 30) * 0.05), 0.0)

    def _get_player_settings(self) -> Dict[str, Any]:
        '''Creates the arguments for constructing a Player from the current game settings.

        Returns:
            Dict[str, Any]: Keyword arguments for the Player constructor
        '''
        return {
            'processor': self.processor,
            'threads': self.threads,
            'width': self.size,
            'height': self.size,
            'komi': self.komi,
            'rule': self.rule,
            'superko': self.superko,
            'pucb_constant_init': self.pucb_constant_init,
            'pucb_constant_base': self.pucb_constant_base,
            'pucb_min_visits_rate': self.pucb_min_visits_rate,
            'max_visits': self.max_visits,
        }

    def _is_reusable_player(self, player: Player | None) -> bool:
        '''Determines whether the Player can be reused with the current game settings.

        Args:
            player (Player | None): Player to check
        Returns:
            bool: True if this engine created the Player with the same settings
        '''
        if player is None or self._created_player is None:
            return False

        created_player, settings = self._created_player

        return player is created_player and settings == self._get_player_settings()

    def _create_player(self) -> Player:
        '''Reuses the idle Player or creates a new one.

        Returns:
            Player: Player at the initial position
        '''
        # The idle Player is already reset to an empty board; reuse it if settings match
        idle_player = self._idle_player
        self._idle_player = None

        if idle_player is not None and self._is_reusable_player(idle_player):
            LOGGER.debug('Reuse player')
            return idle_player

        # Drop a non-reusable Player first so old and new search trees do not coexist
        idle_player = None
        self._created_player = None

        LOGGER.debug(
            'Create player: '
            'width=%d, height=%d, komi=%.1f, rule=%d, superko=%s',
            self.size, self.size, self.komi, self.rule, self.superko)

        # Remember it with its settings so reuse can be decided later
        settings = self._get_player_settings()
        player = Player(**settings)
        self._created_player = (player, settings)

        return player

    def _random_move(
        self,
        color: int | None = None,
        timelimit: float | None = None,
        callback: Callable[[List[Candidate]], None] | None = None,
        interval: float | None = None,
    ) -> Candidate:
        '''Plays a random move based on the policy.
        Args:
            color (int | None): Color to play (the current turn if None)
            timelimit (float | None): Explicit thinking time; the usual default if None
            callback (Callable | None): Receiver of interim candidates
            interval (float | None): Interim report interval (seconds); no reports if None
        Returns:
            Candidate: Candidate move
        '''
        # Create the player object if it does not exist
        if self.player is None:
            self.player = self._create_player()

        # Get candidates for the given color without changing the move count or board
        search_color = self.player.get_color() if color is None else color
        LOGGER.debug('Random: color=%s', gtp_color_to_string(search_color))

        # Collect time and interim report options as extra arguments for random search
        options: Dict[str, Any] = {}

        if timelimit is not None:
            options['timelimit'] = max(timelimit, 0.0)

        if callback is not None and interval is not None and interval > 0:
            options.update(callback=callback, interval=interval)

        candidate = self.player.get_random_candidate(color=color, **options)

        # Return candidate move
        return candidate

    def _evaluate(
        self,
        color: int | None = None,
        visits: int | None = None,
        extends: int | None = None,
        timelimit: float | None = None,
        callback: Callable[[List[Candidate]], None] | None = None,
        interval: float | None = None,
        stop_event: Event | None = None,
    ) -> List[Candidate]:
        '''Evaluates the board.
        Args:
            color (int | None): Color to play (the current turn if None)
            visits (int | None): Target number of visits
            extends (int | None): Maximum re-searches (the engine setting if unspecified)
            timelimit (float | None): Thinking time; takes precedence over self.timelimit.
                If unspecified, it is computed from the clock and self.timelimit.
            callback (Callable | None): Receiver of interim candidates
            interval (float | None): Interim report interval (seconds), independent of the time.
                No interim reports if None
            stop_event (Event | None): Event that stops the search when set; unused if None
        Returns:
            List[Candidate]: List of candidate moves
        '''
        # Create the player object if it does not exist
        if self.player is None:
            self.player = self._create_player()

        # Use the current turn for time allocation and logs if no color is given
        search_color = self.player.get_color() if color is None else color

        # Set number of visits
        if visits is None:
            rand = (1 - self.randomness / 2) + (np.random.rand() * self.randomness)
            visits = max(int(self.visits * rand), 1)

        # Set the maximum number of re-searches
        if extends is None:
            extends = self.extends

        # If unspecified, compute the thinking time from the clock and the limit
        if timelimit is None:
            timelimit = self._get_timelimit(search_color)

        # Prefer the explicit time and apply a lower bound of 0 seconds
        timelimit = max(timelimit, 0.0)

        # Evaluate the board
        LOGGER.debug(
            'Evaluate: color=%s, visits=%d, timelimit=%.1f',
            gtp_color_to_string(search_color), visits, timelimit)

        # Prepare extra keyword arguments for reporting candidates during the search
        options: Dict[str, Any] = {}

        # Enable interim reports only with a callback and a positive interval
        if callback is not None and interval is not None and interval > 0:
            options.update(callback=callback, interval=interval)

        # Pass the stop event to the player for searches ended by stop requests
        if stop_event is not None:
            options['stop_event'] = stop_event

        # Pass visits, time limit and search conditions to the player and get candidates
        candidates = self.player.evaluate(
            visits=visits,
            extends=extends,
            criterion=self.criterion,
            timelimit=timelimit,
            temperature=self.temperature,
            ponder=self.ponder,
            # Use the player's current turn if no color is given
            color=color, **options)

        # Return the list of candidates
        return candidates

    def _is_after_opponent_pass(self, color: int) -> bool:
        '''Determines whether the last move was a pass by the opponent of the given color.
        Args:
            color (int): Color to move next
        Returns:
            bool: True if the last move was a pass by the opponent
        '''
        # Without a move history it is not right after an opponent pass
        if not self.moves:
            return False

        # Check whether the last move was a pass by the opponent's color
        return self.moves[-1] == (MOVE_PASS, get_opposite_color(color))

    def _get_move(
        self,
        candidates: List[Candidate],
        pass_check: bool = True,
    ) -> Tuple[Tuple[int, int] | None, float, np.ndarray]:
        '''Returns the move position.
        The candidates are assumed to be sorted by priority.
        Returns None as the position when resigning.
        Under JP rules right after an opponent pass, if the win rate difference between
        the pass and the planned move is within pass_threshold, pass without resigning.
        Args:
            candidates (List[Candidate]): List of candidate moves
            pass_check (bool): True to prefer passing right after an opponent pass
        Returns:
            Tuple[Tuple[int, int] | None, float, np.ndarray]: Position, score, territories
        '''
        # Check the player object
        if self.player is None:
            raise GoException('Game has not started yet')

        # Check number of candidate moves
        if len(candidates) == 0:
            raise GoException('No candidates')

        # Get the candidate with the highest MCTS priority
        candidate = candidates[0]

        # Under JP rules right after an opponent pass, prefer a pass within the threshold
        if (pass_check and self.rule == RULE_JP
                and self._is_after_opponent_pass(candidate.color)):
            # Look for the pass candidate in the candidate list
            pass_candidate = next((c for c in candidates if c.pos == MOVE_PASS), None)

            # Replace the move with a pass if the win rate difference is within the threshold
            if (pass_candidate is not None
                    and candidate.win_chance - pass_candidate.win_chance
                    <= self.pass_threshold):
                candidate = pass_candidate

        pos = candidate.pos

        # Under COM rules, capture remaining dead stones when pass is selected
        if self.rule == RULE_COM and pos == MOVE_PASS:
            pos = self.player.get_cleanup_position(candidate.color)

        score = candidate.score
        territories = candidate.territories
        win_chance = candidate.win_chance

        # For a pass, return the score already calculated from predicted territories
        if pos == MOVE_PASS:
            return pos, score, territories

        # Do not resign if turn is less than specified
        if self.player.turn < self.resign_turn:
            return pos, score, territories

        # Do not resign if score difference is less than threshold
        if abs(score) < self.resign_score:
            return pos, score, territories

        # Resign if win chance is less than threshold (stop search if pondering)
        if win_chance < self.resign_threshold:
            self.player.stop_evaluation()
            return None, score, territories

        # If not resigning, return move coordinates
        return pos, score, territories

    def _perform(self, number: str, command: str) -> None:
        '''Execute command.
        Args:
            number (str): Command number
            command (str): Command
        Returns:
            None: No return value.
        '''
        first_response = True

        def send(message: str, stat: bool = True) -> None:
            '''Sends responses, sharing the header state between interim and final output.

            Args:
                message (str): Part of the response to send now
                stat (bool): True for a success response
            Returns:
                None: No return value
            '''
            nonlocal first_response

            # Once a success response has started, it cannot turn into a failure
            if not first_response and not stat:
                raise RuntimeError('GTP command failed after response started')

            # Add the header only to the first send and send interim output immediately
            header = ''

            if first_response:
                first_response = False
                mark = '=' if stat else '?'
                header = f'{mark}{number} '

            response = f'{header}{message}'
            LOGGER.debug('GTP response: %s', response)
            self.writer.write(response)
            self.writer.flush()

        while True:
            try:
                # Interim output is also sent from the command thread
                stat, message, cont = self._perform_command(command, response_callback=send)

                # After analysis stops, send only the header and the end without more info
                if cont and self.terminated:
                    message = ''

                send(message, stat)

                # If not continuing, output newline and exit loop
                if not cont or self.terminated:
                    self.writer.write('\n\n')
                    self.writer.flush()
                    break
            except Exception as error:
                LOGGER.exception('GTP command failed: %s', command)
                self._fail_session(error)
                return
            except (KeyboardInterrupt, SystemExit) as error:
                self._fail_session(error)
                return

    @staticmethod
    def _normalize_command_name(name: str) -> str:
        '''Normalizes a command name for lookup.

        Args:
            name (str): Command name as entered
        Returns:
            str: Lowercase name with hyphens converted to underscores
        '''
        return name.lower().replace('-', '_')

    def _get_supported_commands(self) -> Dict[str, Tuple[str, str | None, bool, bool]]:
        '''Builds the command table shared by execution, lookup and listing.

        Returns:
            Dict[str, Tuple[str, str | None, bool, bool]]: Maps lookup names to public name,
                method name, whether it is continuous analysis and whether it streams output.
                Entries without a method name are handled as quit by run().
        '''
        # Register commands handled by the main loop (quit) in the same table
        commands: Dict[str, Tuple[str, str | None, bool, bool]] = {
            'quit': ('quit', None, False, False)}
        method_prefix = '_perform_command_'

        # Derive lookup names and targets from the callable methods
        for method_name in dir(self):
            if (not method_name.startswith(method_prefix) or
                    not callable(getattr(self, method_name))):
                continue

            name = method_name[len(method_prefix):]
            command_name = self._normalize_command_name(name)

            # Extension commands use a hyphen only after the prefix, as before
            if name.startswith(('lz_', 'kata_', 'cgos_')):
                public_name = name.replace('_', '-', 1)
            else:
                public_name = name

            # Finite analysis commands that play a move are not stopped by empty lines
            continuous_analysis = command_name in ('lz_analyze', 'kata_analyze', 'cgos_analyze')
            streaming_response = command_name in (
                'lz_genmove_analyze', 'kata_genmove_analyze', 'cgos_genmove_analyze')
            commands[command_name] = (
                public_name, method_name, continuous_analysis, streaming_response)

        return commands

    def _perform_command(
        self,
        command: str,
        response_callback: Callable[[str], None] | None = None,
    ) -> Tuple[bool, str, bool]:
        '''Executes a command.
        Args:
            command (str): Command string (including arguments)
            response_callback (Callable | None): Receiver of interim output; None for final only
        Returns:
            Tuple[bool, str, bool]: (True on success, message, True to continue)
        '''
        # Split the command string on whitespace
        tokens = [s for s in command.split() if len(s) != 0]

        # Return a syntax error if there is no command name
        if not tokens:
            return (False, 'syntax error', False)

        # Normalize the name with the shared rule and look up its target
        command_name = self._normalize_command_name(tokens[0])
        args = tokens[1:]
        command_entry = self._get_supported_commands().get(command_name)

        # Return the standard error message for unknown commands
        if command_entry is None:
            return (False, 'unknown command', False)

        # run() handles quitting; return an empty success response here
        _, method_name, _, streaming_response = command_entry
        if method_name is None:
            return (True, '', False)

        # Convert only recoverable command errors to failures; propagate internal errors
        try:
            if streaming_response and response_callback is not None:
                return getattr(self, method_name)(args, response_callback=response_callback)
            return getattr(self, method_name)(args)
        except GTPCommandError as e:
            return (False, str(e), False)

    def _perform_command_protocol_version(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the protocol_version GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return (True, '2', False)

    def _perform_command_name(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the name GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return (True, self.client_name, False)

    def _perform_command_version(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the version GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return (True, self.client_version, False)

    def _perform_command_known_command(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Returns whether the command name is in the command table.

        Args:
            args (List[str]): Arguments including the command name to look up
        Returns:
            Tuple[bool, str, bool]: Success, whether it is known, continuation
        '''
        if len(args) < 1:
            return (False, 'syntax error', False)

        # Look up with the same normalization and table as execution
        command_name = self._normalize_command_name(args[0])
        known = command_name in self._get_supported_commands()

        return (True, 'true' if known else 'false', False)

    def _perform_command_list_commands(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Returns the public names of all supported commands.

        Args:
            args (List[str]): Command arguments (unused)
        Returns:
            Tuple[bool, str, bool]: Success, newline-separated command list, continuation
        '''
        # Collect unique public names from the table and sort them
        commands = {name for name, _, _, _ in self._get_supported_commands().values()}

        return (True, '\n'.join(sorted(commands)), False)

    def _perform_command_boardsize(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Validates and sets the board size argument.

        Sizes from 2 to MODEL_BOARD_SIZE are supported. Creating a Player starts the game,
        after which changing to another size is rejected until clear_board.
        The same applies after analysis before the first move or after undoing all moves.
        Specifying the same size succeeds and keeps the board, history and search state.

        Args:
            args (List[str]): Arguments including the board size
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if len(args) < 1:
            return (False, 'syntax error', False)

        # Validate the number format and the supported size before updating state
        size = parse_gtp_int(args[0])
        if not 2 <= size <= MODEL_BOARD_SIZE:
            return (False, 'unacceptable size', False)

        # Keep the existing Player's board; changing the size requires clear_board first
        if size != self.size and self.player is not None:
            return (False, 'can not change boardsize after the game starts', False)

        # For the same size, do not send boardsize to the display and keep the board
        if size != self.size:
            self.size = size
            self._sync_display()
        return (True, '', False)

    def _perform_command_clear_board(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Resets the board, the move history and the handicap information.

        Destroying a search tree can take minutes, so if settings are unchanged the Player
        is reset to an empty board and reused for the next game.

        Args:
            args (List[str]): Command arguments (unused)
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if self.player is not None:
            self.player.stop_evaluation()

            if self._is_reusable_player(self.player):
                # Reset the search tree nodes for reuse and keep the Player idle until the next game
                self.player.initialize()
                self._idle_player = self.player
            else:
                # If settings changed, release it here so the next move does not pay the cost
                self._created_player = None

        self.player = None
        self.moves.clear()
        self.handicap = 0
        self._initial_board = None
        self._initial_color = COLOR_BLACK
        self._sync_display()

        return (True, '', False)

    def _perform_command_komi(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Validates and sets the komi argument.

        Args:
            args (List[str]): Arguments including the komi
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if len(args) < 1:
            return (False, 'syntax error', False)

        new_komi = parse_gtp_float(args[0])
        if abs(new_komi) > MAX_INITIAL_KOMI:
            raise GTPCommandError('unacceptable komi')

        if new_komi == self.komi:
            return (True, '', False)

        self.komi = new_komi

        return (True, '', False)

    def _set_handicap(self, handicap: int) -> None:
        '''Places handicap stones and remembers their number on success.

        Args:
            handicap (int): Number of fixed handicap stones
        Returns:
            None: No return value
        '''
        # Create the player object if it does not exist
        if self.player is None:
            self.player = self._create_player()

        # Placing handicap stones does not use the move history or move count
        self.player.set_handicap(handicap)
        self.handicap = handicap

        # Keep the actual initial position and restore it on undo like SGF setups
        self._initial_board = self.player.get_board()
        self._initial_color = self.player.get_color()
        self._sync_display()

    def _validate_fixed_handicap(self, handicap: int) -> List[Tuple[int, int]]:
        '''Validates the fixed handicap conditions and all stone positions.

        Args:
            handicap (int): Number of fixed handicap stones
        Returns:
            List[Tuple[int, int]]: Validated stone positions
        Raises:
            GTPCommandError: If the stone count is invalid or the board is not empty
            GoException: If generating or test-placing the positions fails
        '''
        # Check the stone count limit for the board size specific to fixed handicap
        _validate_handicap_count(self.size, handicap)

        # Copy the board and check emptiness by its stones, not by history or move count
        board = Board(self.size, self.size) if self.player is None else self.player.get_board()
        if np.any(board.get_colors() != COLOR_EMPTY):
            raise GTPCommandError('board not empty')

        # Report inconsistent generated positions as an internal error
        positions = get_handicap_positions(self.size, self.size, handicap)
        if (len(positions) != handicap or len(set(positions)) != handicap or
                any(not is_valid_position(pos, self.size, self.size) for pos in positions)):
            raise GoException('Invalid fixed handicap positions')

        # Try all placements on the copy so validation does not change the real board
        for pos in positions:
            board.play(pos, COLOR_BLACK)

        return positions

    def _perform_command_fixed_handicap(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Executes the fixed_handicap command.
        Args:
            args (List[str]): List of arguments
        Returns:
            Tuple[bool, str, bool]: (True on success, message, True to continue)
        '''
        # Check the arguments
        if len(args) < 1:
            return (False, 'syntax error', False)

        handicap = parse_gtp_int(args[0])

        # Validate everything and prepare the response before changing the board
        positions = self._validate_fixed_handicap(handicap)
        response = ' '.join(
            gtp_position_to_string(pos, self.size, self.size) for pos in positions)

        # Apply the fixed stones and remember the actual initial board and turn
        self._set_handicap(handicap)

        return (True, response, False)

    def _perform_command_play(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Executes the play command.
        Args:
            args (List[str]): List of arguments
        Returns:
            Tuple[bool, str, bool]: (True on success, message, True to continue)
        '''
        # Check the arguments
        if len(args) < 2:
            return (False, 'syntax error', False)

        color = gtp_string_to_color(args[0])

        if color is None:
            return (False, 'syntax error', False)

        pos = gtp_string_to_position(args[1], self.size, self.size)

        if pos is None:
            return (False, 'syntax error', False)

        # Create player object if not present
        if self.player is None:
            self.player = self._create_player()

        # If not pass, check if move is legal and position is valid
        if (is_valid_position(pos, self.size, self.size)
                and not self.player.get_board().is_enabled(pos, color)):
            return (False, 'illegal move', False)

        # Propagate native exceptions since recovery cannot be guaranteed
        self.player.play(pos, color)
        self.moves.append((pos, color))

        # Update the display
        self._display_move(pos, color)

        # Output log
        if LOGGER.isEnabledFor(logging.DEBUG):
            colors = self.player.get_board().get_colors()
            LOGGER.debug(
                'Played: color=%s, pos=%s\n%s',
                gtp_color_to_string(color), pos,
                get_array_string(colors, pos=pos))

        return (True, '', False)

    def _perform_command_undo(self, args: List[str],) -> Tuple[bool, str, bool]:
        '''Undoes the last move.

        Args:
            args (List[str]): Command arguments (unused)
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if self.player is None:
            return (False, 'cannot undo', False)
        elif self.moves == []:
            return (False, 'cannot undo', False)

        # Keep the current move history until the rebuild succeeds
        remaining_moves = self.moves[:-1]
        self.player.initialize(self._initial_board, self._initial_color)

        for pos, color in remaining_moves:
            self.player.play(pos, color)

        self.moves = remaining_moves
        self._sync_display()

        return (True, '', False)

    def _perform_command_genmove(
        self,
        args: List[str],
        play: bool = True,
    ) -> Tuple[bool, str, bool]:
        '''Executes the genmove command.
        Args:
            args (List[str]): List of arguments
            play (bool): True to play the move
        Returns:
            Tuple[bool, str, bool]: (True on success, message, True to continue)
        '''
        # Validate the required color before creating a player
        if not args or (color := gtp_string_to_color(args[0])) is None:
            raise GTPCommandError('syntax error')

        if self.player is None:
            self.player = self._create_player()

        # Calculate move
        if len(self.moves) < self.initial_turn:
            candidates = [self._random_move(color)]
        else:
            candidates = self._evaluate(color)

        # Get move coordinates
        pos, score, territories = self._get_move(candidates)

        # If resigning or not advancing the board, return response
        if pos is None or not play:
            return (True, gtp_position_to_string(pos, self.size, self.size), False)

        # Move to the next board
        self.player.play(pos, color)
        self.moves.append((pos, color))

        self._display_move(pos, color)

        # Output log
        if LOGGER.isEnabledFor(logging.DEBUG):
            colors = self.player.get_board().get_colors()
            LOGGER.debug(
                'Played: color=%s, pos=%s, score=%.1f\n%s',
                gtp_color_to_string(color), pos, score,
                get_array_string(colors, territories.argmax(axis=0) - 1, pos=pos))

        # Return string representing move coordinates
        return (True, gtp_position_to_string(pos, self.size, self.size), False)

    def _perform_command_reg_genmove(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the reg_genmove GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return self._perform_command_genmove(args, play=False)

    def _perform_command_lz_genmove_analyze(
        self,
        args: List[str],
        analyze_func: Callable[
            [List[Candidate], np.ndarray, float, int, int, bool, bool], str,
        ] = lz_candidates_to_string,
        play: bool = True,
        response_callback: Callable[[str], None] | None = None,
    ) -> Tuple[bool, str, bool]:
        '''Runs analysis with a move, or continuous analysis.

        The interval is clamped to at least 100 ms; omitted or 0 means no interim output.
        Continuous analysis then searches until stopped and returns one final line.
        Args:
            args (List[str]): List of arguments
            analyze_func (Callable): Analysis function
            play (bool): True to play the move
            response_callback (Callable | None): Sends interim output for analysis with a move
        Returns:
            Tuple[bool, str, bool]: (True on success, message, True to continue)
        '''
        # Finish the common argument parsing before changing state or responding
        color, interval, rootinfo, ownership = _parse_analysis_args(args)

        # Do not start a new search if continuous analysis was stopped during validation
        if not play and (self.terminated or self._analysis_stopped.is_set()):
            return (True, '', False)

        # Get the player and the default color after validation
        if self.player is None:
            self.player = self._create_player()

        # Use the player's current turn if the color is omitted
        if color is None:
            color = self.player.get_color()

        # Start responding after validation and set up interim output for this command
        callback = None

        if play and response_callback is not None:
            response_callback('\n')

        if play and response_callback is not None and interval is not None:

            def report(candidates: List[Candidate]) -> None:
                '''Sends the current candidates in analysis format without moving or resigning.

                Args:
                    candidates (List[Candidate]): Current candidate moves
                Returns:
                    None: No return value
                '''
                assert response_callback is not None
                ordered = sorted(
                    candidates,
                    key=lambda cand: cand.visits if self.criterion == 'visits'
                    else cand.win_chance_lcb,
                    reverse=True)
                best = ordered[0]
                line = analyze_func(
                    ordered, best.territories, best.score,
                    self.size, self.size, rootinfo, ownership)
                response_callback(line + '\n')

            callback = report

        # Get the candidates; the output interval does not override the thinking time
        if play:
            if len(self.moves) < self.initial_turn:
                if response_callback is None:
                    candidates = [self._random_move(color)]
                else:
                    candidates = [self._random_move(
                        color, timelimit=self._get_timelimit(color),
                        callback=callback, interval=interval)]
            else:
                if callback is None:
                    candidates = self._evaluate(color)
                else:
                    candidates = self._evaluate(color, callback=callback, interval=interval)
        elif interval is None:
            # Without interim output, search without breaks until stopped
            candidates = self._evaluate(
                color, visits=ANALYSIS_VISITS, extends=0, timelimit=ANALYSIS_TIMELIMIT,
                stop_event=self._analysis_stopped)

            # If the search ends early (e.g. visit limit), wait for the stop before output
            self._analysis_stopped.wait()
        else:
            # Keep the output interval even if the search ends early (e.g. visit limit)
            deadline = monotonic() + interval
            candidates = self._evaluate(
                color, visits=ANALYSIS_VISITS, extends=0, timelimit=interval)
            if not self._wait_analysis_interval(deadline):
                return (True, '', False)

        # Get the position, score and territories from the candidates (None when resigning)
        # Analysis-only commands do not prefer passing after an opponent pass
        pos, score, territories = self._get_move(candidates, pass_check=play)

        # Create analysis result string
        analyze_line = analyze_func(
            candidates, territories, score, self.size, self.size, rootinfo, ownership)

        # Analysis-only commands do not play; return the analysis and continuation
        # Continuous analysis without interim output has stopped; return the final result
        if not play:
            return (True, f'\n{analyze_line}', interval is not None)

        # If not resigning, advance the board
        if pos is not None:
            self.player.play(pos, color)
            self.moves.append((pos, color))
            self._display_move(pos, color)

        # Convert the move, including pass and resign, to its GTP string
        gtp_pos = gtp_position_to_string(pos, self.size, self.size)

        # Return the analysis and the play line, finishing this command
        prefix = '' if response_callback is not None else '\n'
        return (True, f'{prefix}{analyze_line}\nplay {gtp_pos}', False)

    def _perform_command_lz_analyze(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the lz_analyze GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return self._perform_command_lz_genmove_analyze(args, play=False)

    def _perform_command_kata_genmove_analyze(
        self, args: List[str], play: bool = True,
        response_callback: Callable[[str], None] | None = None,
    ) -> Tuple[bool, str, bool]:
        '''Returns interim information and the move in the KataGo format.

        Args:
            args (List[str]): Arguments of the analysis command
            play (bool): True to play the move
            response_callback (Callable | None): Receiver of interim responses
        Returns:
            Tuple[bool, str, bool]: Success, final information, continuation
        '''
        return self._perform_command_lz_genmove_analyze(
            args, kata_candidates_to_string, play=play, response_callback=response_callback)

    def _perform_command_kata_analyze(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the kata_analyze GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return self._perform_command_kata_genmove_analyze(args, play=False)

    def _perform_command_cgos_genmove_analyze(
        self, args: List[str], play: bool = True,
        response_callback: Callable[[str], None] | None = None,
    ) -> Tuple[bool, str, bool]:
        '''Returns interim information and the move in the CGOS format.

        Args:
            args (List[str]): Arguments of the analysis command
            play (bool): True to play the move
            response_callback (Callable | None): Receiver of interim responses
        Returns:
            Tuple[bool, str, bool]: Success, final information, continuation
        '''
        return self._perform_command_lz_genmove_analyze(
            args, cgos_candidates_to_string, play=play, response_callback=response_callback)

    def _perform_command_cgos_gameover(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Receives the CGOS game over notice and stops pondering.

        The board and move history are kept until the next clear_board.

        Args:
            args (List[str]): Arguments including the result (unused)
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        # Prevent the finished game's search tree from growing until the next game
        if self.player is not None:
            self.player.stop_evaluation()

        return (True, '', False)

    def _perform_command_cgos_analyze(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the cgos_analyze GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return self._perform_command_cgos_genmove_analyze(args, play=False)

    def _perform_command_showboard(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the showboard GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        return (True, '\n' + str(self), False)

    def _perform_command_time_settings(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Validates all time settings arguments and initializes both clocks.

        Args:
            args (List[str]): Main time, byo-yomi time and byo-yomi stones
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if len(args) < 3:
            return (False, 'syntax error', False)

        # Do not change the settings or clocks until all arguments are validated
        main_time = parse_gtp_int(args[0])
        byo_yomi_time = parse_gtp_int(args[1])
        byo_yomi_stones = parse_gtp_int(args[2])

        # Set the initial remaining time and stones
        remain_time = main_time
        remain_stones = 0

        # With no main time and byo-yomi enabled, start in the byo-yomi period
        if main_time == 0 and byo_yomi_time > 0 and byo_yomi_stones > 0:
            remain_time = byo_yomi_time
            remain_stones = byo_yomi_stones

        # Reset both colors' time and stones without carrying over the previous period
        self.byo_yomi_time = byo_yomi_time
        self.byo_yomi_stones = byo_yomi_stones
        self.remain_times[:] = [remain_time, remain_time]
        self.remain_stones[:] = [remain_stones, remain_stones]

        return (True, '', False)

    def _perform_command_time_left(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Validates all arguments and updates the remaining time and stones of the color.

        Args:
            args (List[str]): Color, remaining time and remaining stones
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if len(args) < 3:
            return (False, 'syntax error', False)

        color = gtp_string_to_color(args[0])

        if color is None:
            raise GTPCommandError('syntax error')

        remain_time = parse_gtp_int(args[1])
        remain_stones = parse_gtp_int(args[2])

        # Store 0 stones in main time, or the stones left in the byo-yomi period
        index = 0 if color == COLOR_BLACK else 1
        self.remain_times[index] = remain_time
        self.remain_stones[index] = remain_stones

        return (True, '', False)

    @staticmethod
    def _get_stone_groups(colors: np.ndarray) -> List[List[Tuple[int, int]]]:
        '''Collects orthogonally connected stones of the same color into groups.

        Args:
            colors (np.ndarray): 2D array of the stone colors on the board
        Returns:
            List[List[Tuple[int, int]]]: Positions per group, ordered top-down, left-right
        '''
        height, width = colors.shape
        visited = np.zeros((height, width), dtype=bool)
        groups: List[List[Tuple[int, int]]] = []

        # Scan the board in row order and extract groups from unvisited stones
        for y, x in np.ndindex(height, width):
            color = colors[y, x]
            if color == COLOR_EMPTY or visited[y, x]:
                continue

            group: List[Tuple[int, int]] = []
            stack = [(x, y)]
            visited[y, x] = True

            # Follow only adjacent stones of the same color, collecting each once
            while stack:
                px, py = stack.pop()
                group.append((px, py))
                for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                    if (is_valid_position((nx, ny), width, height) and
                            not visited[ny, nx] and colors[ny, nx] == color):
                        visited[ny, nx] = True
                        stack.append((nx, ny))

            # Sort positions within a group in row order regardless of search order
            group.sort(key=lambda pos: (pos[1], pos[0]))
            groups.append(group)

        return groups

    def _perform_command_final_status_list(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Lists stones with the given final status, one group per line.

        Groups whose stones are all predicted as opponent territory are dead; others alive.
        Seki is not distinguished from alive, so it is included in alive; seki returns empty.

        Args:
            args (List[str]): Arguments containing alive, dead or seki
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if len(args) < 1 or args[0] not in ('alive', 'dead', 'seki'):
            return (False, 'syntax error', False)

        # Without a player there are no stones; seki is never reported separately
        status = args[0]
        if self.player is None or status == 'seki':
            return (True, '', False)

        board = self.player.get_board()
        colors = board.get_colors()
        territories = self.player.get_predicted_territories()
        texts: List[str] = []

        # Assign the same status to the whole group even if predictions are mixed
        for group in self._get_stone_groups(colors):
            x, y = group[0]
            color = colors[y, x]
            is_dead = all(territories[py, px] == -color for px, py in group)
            group_status = 'dead' if is_dead else 'alive'
            if group_status != status:
                continue

            # Put each group on one line without wrapping by stone count
            texts.append(' '.join(
                gtp_position_to_string(pos, self.size, self.size) for pos in group))

        return (True, '\n'.join(texts), False)

    def _perform_command_final_score(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Returns the predicted final score in GTP result notation.

        Args:
            args (List[str]): Command arguments (unused)
        Returns:
            Tuple[bool, str, bool]: Success, response text, continuation
        '''
        if self.player is None:
            return (False, 'cannot score', False)

        score = self.player.get_predicted_score()

        # Report cannot score without a valid score; return a draw for zero
        if not math.isfinite(score):
            return (False, 'cannot score', False)

        if score == 0.0:
            return (True, '0', False)

        # Return the winner and margin in plain decimals without rounding small margins to 0
        winner = 'B' if score > 0 else 'W'
        margin = np.format_float_positional(abs(score), unique=True, trim='-')
        return (True, f'{winner}+{margin}', False)

    def _perform_command_gogui_analyze_commands(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the gogui_analyze_commands GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        commands = [
            'bwboard/Analyze Territories/gogui_analyze_territory',
            'string/Analyze Value/gogui_analyze_value',
            'string/Name/name',
            'string/Version/version',
            'string/Protocol Version/protocol_version',
            'varc/Reg GenMove/reg_genmove %c',
            'string/Final Score/final_score',
        ]

        return (True, '\n'.join(sorted(commands)), False)

    def _perform_command_gogui_analyze_territory(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the gogui_analyze_territory GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        if self.player is None:
            return (False, 'game has not started yet', False)

        lines = [
            ' '.join(('N', 'B', 'W')[w] for w in v)
            for v in self.player.get_predicted_territories()]

        return (True, '\n' + '\n'.join(lines), False)

    def _perform_command_gogui_analyze_value(self, args: List[str]) -> Tuple[bool, str, bool]:
        '''Handle the gogui_analyze_value GTP command.
        Args:
            args (List[str]): Command arguments
        Returns:
            Tuple[bool, str, bool]: Result of the operation.
        '''
        if self.player is None:
            return (False, 'game has not started yet', False)

        value = self.player.get_pass_candidate().value

        return (True, '{:.4f}'.format(value), False)

    def __str__(self) -> str:
        '''Return a readable string representation.
        Returns:
            str: Result of the operation.
        '''
        if self.player is not None:
            board = self.player.get_board()
            captured_black = self.player.get_captured(COLOR_BLACK)
            captured_white = self.player.get_captured(COLOR_WHITE)
        else:
            board = Board(self.size, self.size)
            captured_black = 0
            captured_white = 0

        colors = board.get_colors()
        chars = [
            gtp_position_to_string((i, i), self.size, self.size) for i in range(self.size)]

        def mark(x: int, y: int, c: int) -> str:
            '''Format a stone and its captured count for board display.
            Args:
                x (int): X coordinate
                y (int): Y coordinate
                c (int): Stone color
            Returns:
                str: Result of the operation.
            '''
            if c == COLOR_BLACK:
                return 'X'
            elif c == COLOR_WHITE:
                return 'O'
            elif (x - 3) % 6 == 0 and (y - 3) % 6 == 0:
                return '+'
            else:
                return '.'

        texts = ['   ' + ' '.join(chars[x][0] for x in range(self.size))]

        for y in range(self.size):
            lnum = '{:>2s} '.format(chars[y][1:])
            rnum = ' {:<2s}'.format(chars[y][1:])
            line = ' '.join(mark(x, y, colors[y, x]) for x in range(self.size))
            texts.append(lnum + line + rnum)

        texts[-2] += f'    WHITE (O) has captured {captured_black} stones'
        texts[-1] += f'    BLACK (X) has captured {captured_white} stones'

        texts.append('   ' + ' '.join(chars[x][0] for x in range(self.size)))

        return '\n'.join(texts)
