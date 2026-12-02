import argparse
import math
import struct
from typing import Sequence

from .config import (MODEL_BOARD_SIZE, MODEL_INPUT_PACK_SIZE, MODEL_OUTPUT_SIZE,
                     MODEL_VALUE_SCALE, RULE_CH, RULE_COM, RULE_JP)

INT32_MAX = (1 << 31) - 1
INT32_MIN = -(1 << 31)
MAX_INITIAL_KOMI = (INT32_MAX // MODEL_VALUE_SCALE - 1) * 10 - MODEL_BOARD_SIZE**2
MAX_TIMELIMIT = (INT32_MAX - 1024) / 1000.0


def normalize_int(name: str, value: int, minimum: int = 0) -> int:
    '''Validates a 32-bit integer setting and clamps it to the minimum.
    Args:
        name (str): Setting name
        value (int): Setting value before adjustment
        minimum (int): Lower bound after adjustment
    Returns:
        int: Setting value clamped to at least the minimum
    '''
    # Prevent implicit conversion of booleans or floats and out-of-range native integers
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an int32 integer.')
    if not INT32_MIN <= value <= INT32_MAX:
        raise ValueError(f'{name} must be an int32 integer.')
    return max(value, minimum)


def finite_float(name: str, value: float) -> float:
    '''Returns a number that stays finite when converted to float32.
    Args:
        name (str): Setting name
        value (float): Setting value (integers are allowed)
    Returns:
        float: Original value that is also finite as float32
    '''
    # Validate the type before conversion and overflow after it
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be finite as a float32 value.')
    try:
        result = float(struct.unpack('f', struct.pack('f', value))[0])
    except (OverflowError, struct.error):
        raise ValueError(f'{name} must be finite as a float32 value.') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite as a float32 value.')
    return float(value)


def normalize_float(name: str, value: float, minimum: float = 0.0) -> float:
    '''Clamps a finite real setting to the minimum.
    Args:
        name (str): Setting name
        value (float): Setting value before adjustment
        minimum (float): Lower bound after adjustment
    Returns:
        float: Finite value clamped to at least the minimum
    '''
    return max(finite_float(name, value), minimum)


def validate_board_size(width: int, height: int) -> None:
    '''Validates an external board size before allocating arrays.
    Args:
        width (int): Width of the board
        height (int): Height of the board
    '''
    # Dimensions change the game, so reject out-of-range values instead of clamping
    for name, value in (('width', width), ('height', height)):
        normalize_int(name, value)
        if not 2 <= value <= MODEL_BOARD_SIZE:
            raise ValueError(f'{name} must be between 2 and {MODEL_BOARD_SIZE}.')


def validate_game_settings(width: int, height: int, komi: float, rule: int) -> None:
    '''Validates the board size, the initial komi and the rule.
    Args:
        width (int): Width of the board
        height (int): Height of the board
        komi (float): Initial komi
        rule (int): Win/loss determination rule
    '''
    # Leave room for komi adjustments under Japanese rules
    validate_board_size(width, height)
    if abs(finite_float('komi', komi)) > MAX_INITIAL_KOMI:
        raise ValueError('komi is outside the supported finite range.')
    normalize_int('rule', rule)
    if rule not in (RULE_CH, RULE_JP, RULE_COM):
        raise ValueError('Unknown game rule.')


def normalize_pucb_base(value: float) -> float:
    '''Validates the PUCB base as finite and replaces 0 or less with 1.
    Args:
        value (float): PUCB base
    Returns:
        float: Positive PUCB base
    '''
    result = finite_float('pucb_constant_base', value)
    native_value = struct.unpack('f', struct.pack('f', result))[0]
    return result if native_value > 0.0 else 1.0


def normalize_timelimit(value: float) -> float:
    '''Clamps a wait time to a range that converts safely to integer milliseconds.
    Args:
        value (float): Wait time (seconds)
    Returns:
        float: Non-negative number of seconds representable by the wait
    '''
    return min(normalize_float('timelimit', value), MAX_TIMELIMIT)


def validate_inference_sizes(device_count: int, batch_size: int, threads_per_gpu: int) -> None:
    '''Validates that the adjusted inference settings do not overflow integers.
    Args:
        device_count (int): Number of execution devices
        batch_size (int): Batch size of 1 or more
        threads_per_gpu (int): Threads per device, 1 or more
    '''
    # Reject configurations without devices or overflowing buffers and pending limits
    if device_count < 1:
        raise ValueError('gpus must contain at least one available device.')
    if device_count * threads_per_gpu > INT32_MAX:
        raise ValueError('Inference thread count exceeds int32 range.')
    if batch_size * max(MODEL_INPUT_PACK_SIZE, MODEL_OUTPUT_SIZE) > INT32_MAX:
        raise ValueError('batch_size is too large for inference buffers.')
    if batch_size * device_count * threads_per_gpu * 5 > INT32_MAX:
        raise ValueError('Evaluation queue size exceeds int32 range.')


def validate_device_ids(gpus: Sequence[int], available_gpus: Sequence[int]) -> None:
    '''Rejects device settings that cannot be adjusted before creation.
    Args:
        gpus (Sequence[int]): Device indices to use
        available_gpus (Sequence[int]): Available device indices
    '''
    if not gpus:
        raise ValueError('gpus must contain at least one available device.')
    for gpu in gpus:
        if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu not in available_gpus:
            raise ValueError(f'Unavailable device ID: {gpu}.')


def normalize_options(args: argparse.Namespace) -> None:
    '''Adjusts and validates the common startup settings.
    Args:
        args (argparse.Namespace): Startup settings of each script
    '''
    # Fix the integer settings of each script before starting the loop
    positive_names = (
        'threads', 'threads_per_gpu', 'batch_size', 'max_visits', 'workers',
        'size', 'iterations', 'search_width',
    )
    for name in positive_names + ('visits', 'extends', 'min_turn', 'initial_turn', 'cache_size'):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, normalize_int(name, value, 1 if name in positive_names else 0))

    # Clamp the temperature and non-negative real settings to common lower bounds
    for name in ('temperature', 'initial_temperature', 'noise', 'initial_noise',
                 'pucb_constant_init', 'pucb_min_visits_rate', 'min_score'):
        if hasattr(args, name):
            minimum = 1e-3 if name in ('temperature', 'initial_temperature') else 0.0
            setattr(args, name, normalize_float(name, getattr(args, name), minimum))
    for name in ('resign', 'ratio', 'initial_ratio', 'confidence', 'randomness'):
        if hasattr(args, name):
            maximum = 2.0 if name == 'randomness' else 1.0
            setattr(args, name, min(normalize_float(name, getattr(args, name)), maximum))

    # Validate game settings and inference size calculations before creation
    if hasattr(args, 'pucb_constant_base'):
        args.pucb_constant_base = normalize_pucb_base(args.pucb_constant_base)
    if hasattr(args, 'timelimit'):
        args.timelimit = normalize_timelimit(args.timelimit)
    if hasattr(args, 'boardsize'):
        validate_game_settings(args.boardsize, args.boardsize, args.komi, RULE_CH)
    validate_inference_sizes(len(args.gpus), args.batch_size, args.threads_per_gpu)
