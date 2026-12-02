import re
import struct
from io import IOBase, TextIOBase
from pathlib import Path
from typing import Dict, List, Tuple

from .board import Board, get_color_mark, is_valid_position
from .config import (COLOR_BLACK, COLOR_EMPTY, COLOR_WHITE, DEFAULT_SIZE,
                     MODEL_BOARD_SIZE, MOVE_PASS)
from .exception import GoException

CHARSETS = ('utf-8', 'shift-jis', 'euc-jp', 'iso-2022-jp')


def _read_text(file: str | Path | IOBase) -> str:
    '''Read SGF text from a path or stream.
    Args:
        file (str | Path | IOBase): Input path or stream
    Returns:
        str: Result of the operation.
    '''
    if isinstance(file, IOBase):
        binary = file.read()
    else:
        binary = Path(file).read_bytes()

    if isinstance(binary, str):
        return binary

    text = None

    for charset in CHARSETS:
        try:
            text = binary.decode(charset)
        except BaseException:
            pass

    if text is None:
        raise GoException('unsupported charset')

    return text


def _parse_point(coord: str, size: int) -> Tuple[int, int]:
    '''Validates and converts an on-board SGF coordinate.

    Args:
        coord (str): SGF coordinate
        size (int): Board size
    Returns:
        Tuple[int, int]: Position on the board
    Raises:
        GoException: If the coordinate format or range is invalid
    '''
    if re.fullmatch(r'[a-zA-Z]{2}', coord) is None:
        raise GoException('invalid point coordinate')

    x, y = (ord(c) - ord('a') if c.islower() else ord(c) - ord('A') + 26 for c in coord)

    if not is_valid_position((x, y), size, size):
        raise GoException('point outside board')

    return (x, y)


def _parse_setup(node: Dict[str, List[str]], size: int) -> Dict[Tuple[int, int], int]:
    '''Expands the setup properties of a node and checks for duplicates and conflicts.

    Args:
        node (Dict[str, List[str]]): Properties with all their values
        size (int): Board size
    Returns:
        Dict[Tuple[int, int], int]: Setup positions and colors; COLOR_EMPTY for removal
    Raises:
        GoException: If a setup position or the player to move is invalid
    '''
    positions: Dict[Tuple[int, int], int] = {}

    for name, color in (('ab', COLOR_BLACK), ('aw', COLOR_WHITE), ('ae', COLOR_EMPTY)):
        for value in node.get(name, []):
            try:
                # A rectangle is given by its top-left and bottom-right points (not a single point)
                if ':' in value:
                    first, last = value.split(':')
                    left, top = _parse_point(first, size)
                    right, bottom = _parse_point(last, size)

                    if left > right or top > bottom or (left, top) == (right, bottom):
                        raise GoException('invalid point rectangle')

                    points = [(x, y) for y in range(top, bottom + 1)
                              for x in range(left, right + 1)]
                else:
                    points = [_parse_point(value, size)]

                for pos in points:
                    if pos in positions:
                        raise GoException('duplicate or conflicting setup point')

                    positions[pos] = color
            except (GoException, ValueError) as error:
                raise GoException(f'{name.upper()}[{value}]: {error}') from error

    # PL must be a single B or W and cannot be combined with a move
    if 'pl' in node and node['pl'][0] not in ('B', 'W'):
        raise GoException(f'invalid PL[{node["pl"][0]}]')

    if any(name in node for name in ('ab', 'aw', 'ae', 'pl')):
        if 'b' in node or 'w' in node:
            raise GoException('setup and move properties cannot appear in the same node')

    return positions


def _parse_move(
    node: Dict[str, str], size: int, number: int
) -> Tuple[Tuple[int, int], int, str | None] | None:
    '''Strictly validates and converts the move of a node.

    Args:
        node (Dict[str, str]): Properties of the node
        size (int): Board size
        number (int): Move number if the node has a move (1-based)
    Returns:
        Tuple[Tuple[int, int], int, str | None] | None: Position, color, comment; None if no move
    Raises:
        GoException: If the move is invalid
    '''
    # A node cannot contain both a black and a white move
    if 'b' in node and 'w' in node:
        raise GoException(f'Move {number}: B and W cannot appear in the same node')

    if 'b' not in node and 'w' not in node:
        return None

    mark = 'b' if 'b' in node else 'w'
    coord = node[mark]
    color = COLOR_BLACK if mark == 'b' else COLOR_WHITE

    # Accept only an empty value and the legacy 'tt' (19x19 or smaller) as a pass
    if coord == '' or (coord == 'tt' and size <= 19):
        pos = MOVE_PASS
    else:
        try:
            pos = _parse_point(coord, size)
        except GoException as error:
            raise GoException(f'Move {number} {mark.upper()}[{coord}]: {error}') from error

    return (pos, color, node.get('c'))


def _parse_text_strict(text: str) -> List[Dict[str, List[str]]]:
    '''Validates the SGF syntax and moves and returns the main line of the first game.

    Args:
        text (str): SGF text
    Returns:
        List[Dict[str, List[str]]]: Nodes of the first game, taking the first variation each time
    Raises:
        GoException: If the syntax, board size or a move is invalid
    '''
    # Share the read position among the parsers and collect only main-line nodes
    index = 0
    nodes: List[Dict[str, List[str]]] = []
    property_pattern = re.compile(r'[A-Z]+')

    def skip_space() -> None:
        '''Skips whitespace between syntax elements.

        Returns:
            None: No return value
        '''
        nonlocal index
        # Skip whitespace and newlines outside values as separators
        while index < len(text) and text[index].isspace():
            index += 1

    def parse_node() -> Dict[str, List[str]]:
        '''Reads all properties of a node starting with a semicolon.

        Returns:
            Dict[str, List[str]]: Property names and all their values
        Raises:
            GoException: If the property syntax or the number of values is invalid
        '''
        nonlocal index

        # Consume the semicolon and prepare the properties of this node
        index += 1
        node: Dict[str, List[str]] = {}
        skip_space()

        # Parse properties until the next node or a game tree parenthesis appears
        while index < len(text) and text[index] not in ';()':
            # Check the identifier and the start of a value, rejecting duplicate properties
            match = property_pattern.match(text, index)

            if match is None:
                raise GoException(f'invalid property at character {index + 1}')

            # Read SGF identifiers in upper case and store them in lower case
            name = match.group().lower()
            index += len(name)
            skip_space()

            if name in node or index >= len(text) or text[index] != '[':
                raise GoException(f'invalid property {name.upper()}')

            # Keep the values in each bracket of this property as a list of strings
            values: List[str] = []

            # Collect consecutive values such as AB[aa][bb] into the same property list
            while index < len(text) and text[index] == '[':
                index += 1
                value: List[str] = []

                # Read up to the closing bracket, treating parentheses and semicolons as text
                while index < len(text) and text[index] != ']':
                    char = text[index]
                    index += 1

                    # The character after a backslash is part of the value, even a closing bracket
                    if char == '\\':
                        if index >= len(text):
                            raise GoException(f'unclosed property {name.upper()}')
                        char = text[index]
                        index += 1

                        # Remove escaped line breaks regardless of the platform's newline style
                        if char in '\r\n':
                            if (index < len(text) and text[index] in '\r\n'
                                    and text[index] != char):
                                index += 1
                            continue
                    value.append(char)

                # A value that ends without a closing bracket is an incomplete property
                if index >= len(text):
                    raise GoException(f'unclosed property {name.upper()}')

                # Consume the closing bracket and move on to the next value or property
                index += 1
                values.append(''.join(value))
                skip_space()

            # Moves and settings take a single value; unknown list properties are still checked
            if name in ('b', 'w', 'sz', 'km', 'ha', 'gm', 'pl') and len(values) != 1:
                raise GoException(f'{name.upper()} requires a single value')

            # Keep all values, not just the first, for later processing such as setup
            node[name] = values

        return node

    def parse_tree(size: int | None, number: int, collect: bool) -> None:
        '''Reads a game tree, collecting the main line and validating variations.

        Args:
            size (int | None): Board size of the parent; None for the game root
            number (int): Number of moves before this tree
            collect (bool): True to collect nodes into the main line
        Returns:
            None: No return value
        Raises:
            GoException: If the game tree or its content is invalid
        '''
        nonlocal index

        # Consume the opening parenthesis and ensure the tree has at least one node
        index += 1
        skip_space()

        if index >= len(text) or text[index] != ';':
            raise GoException('game tree requires a node')

        # Fix the board size at the root and use the same range in all variations
        while index < len(text) and text[index] == ';':
            node = parse_node()
            if size is None:
                # Validate the root SZ format and that the size is representable in SGF
                raw_size = node.get('sz', [str(DEFAULT_SIZE)])[0]

                if re.fullmatch(r'[+-]?[0-9]+', raw_size) is None:
                    raise GoException(f'invalid SZ[{raw_size}]')

                try:
                    size = int(raw_size)
                except ValueError as error:
                    raise GoException(f'invalid SZ[{raw_size}]') from error

                if not 1 <= size <= 52:
                    raise GoException(f'unsupported SZ[{raw_size}]')

                # Treat a missing GM as Go and reject records of other games
                game = node.get('gm', ['1'])[0]

                if game != '1':
                    raise GoException(f'unsupported GM[{game}]')
            elif 'sz' in node or 'gm' in node:
                # The board size and game type cannot change in later nodes
                raise GoException('SZ and GM are only allowed in the root node')

            # Report setup after the first move as unsupported, even in variations
            if number > 0 and any(name in node for name in ('ab', 'aw', 'ae', 'pl')):
                raise GoException('setup after the first move is not supported')

            # Validate setup range, duplicates and conflicts, and mixing setup with moves
            _parse_setup(node, size)

            # Count only nodes with a black or white move; setup-only nodes do not count
            if _parse_move({name: values[0] for name, values in node.items()},
                           size, number + 1) is not None:
                number += 1

            # Variations are validated, but only the main line is returned
            if collect:
                nodes.append(node)

        # The first variation is the main line; the others are validated to the end
        first_child = True

        while index < len(text) and text[index] == '(':
            # Each variation gets the parent's move count, not that of other variations
            parse_tree(size, number, collect and first_child)
            first_child = False

        # After all nodes and variations, check the closing parenthesis of this tree
        if index >= len(text) or text[index] != ')':
            raise GoException('unclosed or invalid game tree')

        index += 1
        skip_space()

    # Also check the syntax of later games in the collection and reject trailing text
    skip_space()
    first_tree = True

    try:
        while index < len(text) and text[index] == '(':
            # Validate each game with its own size and move count; collect only the first
            parse_tree(None, 0, first_tree)
            first_tree = False
    except RecursionError as error:
        # Report recursion limits from deeply nested variations as a record error
        raise GoException('SGF game tree is too deeply nested') from error

    # Reject input without any game or with unparsable trailing text
    if first_tree or index != len(text):
        raise GoException(f'invalid SGF at character {index + 1}')

    return nodes


def _parse_text(text: str, strict: bool = False) -> List[Dict[str, str]]:
    '''Converts SGF text into a list of nodes.

    Args:
        text (str): SGF text
        strict (bool): True to strictly validate the syntax and moves
    Returns:
        List[Dict[str, str]]: List of node properties
    '''
    if strict:
        return [{name: values[0] for name, values in node.items()}
                for node in _parse_text_strict(text)]

    # Outside strict mode, keep the original loading method used for training data
    values_list: List[Dict[str, str]] = []
    index = 0
    state = 0
    name = ''
    value = ''
    escape = False

    while index < len(text) and state == 0:
        if text[index] == '(':
            state = 1
        index += 1

    while state > 0:
        if state == 1 and text[index] == ')':
            state = 0
        elif state == 1 and text[index] == ';':
            values_list.append({})
            name = ''
            value = ''
        elif state == 1 and text[index] == '[':
            state = 2
        elif state == 1 and not text[index].isspace():
            name += text[index]
        elif state == 2 and not escape and text[index] == ']':
            values_list[-1][name.lower()] = value
            name = ''
            value = ''
            state = 1
        elif state == 2 and not escape and text[index] == '\\':
            escape = True
        elif state == 2:
            value += text[index]
            escape = False

        index += 1

    return values_list


def _escape_value(value: str) -> str:
    '''Escape SGF property delimiters and backslashes.
    Args:
        value (str): Property value
    Returns:
        str: Result of the operation.
    '''
    return value.replace('\\', '\\\\').replace(']', '\\]')


class Properties(dict[str, str]):
    '''Case-insensitive SGF property dictionary.
    '''
    def get(self, key: str, default: str = '') -> str:  # type: ignore
        '''Get a property using a case-insensitive key.
        Args:
            key (str): Property key
            default (str): Value for an absent key
        Returns:
            str: Result of the operation.
        '''
        return self[key.lower()] if key.lower() in self else default

    def __getitem__(self, key: str) -> str:
        '''Read a property using a case-insensitive key.
        Args:
            key (str): Property key
        Returns:
            str: Result of the operation.
        '''
        return super().__getitem__(key.lower())

    def __setitem__(self, key: str, value: str) -> None:
        '''Set a property using a case-insensitive key.
        Args:
            key (str): Property key
            value (str): Property value
        Returns:
            None: No return value.
        '''
        super().__setitem__(key.lower(), value)

    def __delitem__(self, key: str) -> None:
        '''Delete a property using a case-insensitive key.
        Args:
            key (str): Property key
        Returns:
            None: No return value.
        '''
        return super().__delitem__(str(key).lower())

    def __contains__(self, key: object) -> bool:
        '''Check whether a case-insensitive property key exists.
        Args:
            key (object): Property key
        Returns:
            bool: Result of the operation.
        '''
        return super().__contains__(str(key).lower())

    def update(self, values: Dict[str, str]) -> None:  # type: ignore
        '''Merge property values using case-insensitive keys.
        Args:
            values (Dict[str, str]): Properties to merge
        Returns:
            None: No return value.
        '''
        for k, v in values.items():
            self[k] = v


class Record(object):
    '''Class for converting SGF game record data.'''

    def __init__(
        self, file: str | Path | TextIOBase | None = None, strict: bool = False
    ) -> None:
        '''Initializes a game record object.
        Args:
            file (str | Path | TextIOBase | None): Input file
            strict (bool): True to strictly validate the syntax and moves
        Returns:
            None: No return value
        Raises:
            GoException: If the record is invalid in strict mode
            OSError: If reading the file fails
        '''
        self.properties = Properties()
        self.moves: List[Tuple[Tuple[int, int], int, str | None]] = []
        self.initial_stones: List[Tuple[Tuple[int, int], int]] = []
        self.initial_color = COLOR_BLACK
        self._strict = strict

        if file is not None:
            self._parse(_read_text(file), strict=strict)

    @property
    def size(self) -> int:
        '''Return the board size stored in the SGF properties.
        Returns:
            int: Result of the operation.
        '''
        return int(self.properties.get('sz', str(DEFAULT_SIZE)))

    def _parse(self, text: str, strict: bool = False) -> None:
        '''Parses SGF text and sets the properties and the move history.

        Args:
            text (str): SGF text
            strict (bool): True to strictly validate the syntax and moves
        Returns:
            None: No return value
        Raises:
            GoException: If the record is invalid in strict mode
        '''
        # Clear previous properties, moves and setup, and record the parse mode
        self.properties.clear()
        self.moves.clear()
        self.initial_stones.clear()
        self.initial_color = COLOR_BLACK
        self._strict = strict

        # Strict mode keeps all values and stores the setup separately from moves
        if strict:
            nodes = _parse_text_strict(text)

            # Store the first value of each root property and use the default size without SZ
            self.properties.update({name: values[0] for name, values in nodes[0].items()})
            if 'sz' not in self.properties:
                self.properties['sz'] = str(DEFAULT_SIZE)

            # Treat a missing HA as 0 and validate its format, value and handicap count
            raw_handicap = self.properties.get('ha', '0')

            try:
                if re.fullmatch(r'[+-]?[0-9]+', raw_handicap) is None:
                    raise ValueError('invalid handicap')

                handicap = int(raw_handicap)

                if handicap < 0 or handicap == 1:
                    raise ValueError('invalid handicap')
            except ValueError as error:
                raise GoException(f'invalid HA[{raw_handicap}]') from error

            # Without PL, white moves first in handicap games and black otherwise
            self.initial_color = COLOR_WHITE if handicap >= 2 else COLOR_BLACK

            # Keep the setup as a color per position to handle overwrites and removals
            stones: Dict[Tuple[int, int], int] = {}

            for node in nodes:
                # Apply overwrites and removals from each node in order to build the final setup
                for pos, color in _parse_setup(node, self.size).items():
                    if color == COLOR_EMPTY:
                        stones.pop(pos, None)
                    else:
                        stones[pos] = color

                # A PL before the first move takes precedence over the default turn
                if 'pl' in node:
                    self.initial_color = COLOR_BLACK if node['pl'][0] == 'B' else COLOR_WHITE

                # Add only nodes with a black or white move to the history, with comments
                move = _parse_move({name: values[0] for name, values in node.items()},
                                   self.size, len(self.moves) + 1)

                if move is not None:
                    self.moves.append(move)

            # Handicap games need black setup stones; fixed positions are not derived from HA
            if handicap >= 2 and COLOR_BLACK not in stones.values():
                raise GoException(f'HA[{raw_handicap}] requires explicit black setup stones')

            # Store setup stones sorted by row then column; skip the non-strict processing
            self.initial_stones = sorted(stones.items(), key=lambda item: item[0][::-1])

            return

        # Non-strict mode keeps the original loading used for training
        values = _parse_text(text)
        self.properties.update(values[0])

        # Set the board size used for coordinates even if it is omitted
        if 'sz' not in self.properties:
            self.properties['sz'] = str(DEFAULT_SIZE)

        # As before, start after the root and skip nodes without moves
        for v in values[1:]:
            if 'b' in v:
                color = COLOR_BLACK
                coord = v['b']
            elif 'w' in v:
                color = COLOR_WHITE
                coord = v['w']
            else:
                continue

            # Convert two-letter coordinates to x and y; treat anything else as a pass
            if len(coord) == 2:
                pos = (ord(coord[0]) - 97, ord(coord[1]) - 97)
            else:
                pos = MOVE_PASS

            # Non-strict mode keeps the compatible behavior of treating off-board points as passes
            if not is_valid_position(pos, self.size, self.size):
                pos = MOVE_PASS

            # Attach the node's comment to the move, or None if absent
            if 'c' in v:
                message = v['c']
            else:
                message = None

            self.moves.append((pos, color, message))

    def dump(self, file: str | Path | IOBase) -> None:
        '''Write data to game record file.
        Args:
            file (str | Path | IOBase): Output file
        Returns:
            None: No return value.
        '''
        if isinstance(file, IOBase):
            file.write(self.dumps())
        elif isinstance(file, Path):
            file.write_text(self.dumps())
        else:
            Path(str(file)).write_text(self.dumps())

    def dumps(self) -> str:
        '''Returns the string representing the game record.
        Returns:
            str: String representing the game record
        '''
        # Copy the properties to keep the original and set GM, FF and SZ
        props: Dict[str, str] = {}
        props.update(self.properties)
        props['gm'] = '1'
        props['ff'] = '4'
        props['sz'] = str(self.size)

        # In strict mode, write the initial position in one root to avoid duplicate moves
        setup_text = ''

        if self._strict:
            # Drop the original setup, turn and moves and write them from the stored state
            for name in ('ab', 'aw', 'ae', 'pl', 'b', 'w'):
                props.pop(name, None)

            # Split setup stones by color and convert points to SGF letters a-z and A-Z
            for name, color in (('AB', COLOR_BLACK), ('AW', COLOR_WHITE)):
                points = [''.join(chr(ord('a') + p) if p < 26 else chr(ord('A') + p - 26)
                                  for p in pos)
                          for pos, stone_color in self.initial_stones if stone_color == color]

                # Group setup stones of the same color as values of a single AB or AW property
                if points:
                    setup_text += name + ''.join(f'[{point}]' for point in points)

            # Write the initial turn explicitly so a reload starts with the same player
            setup_text += 'PL[B]' if self.initial_color == COLOR_BLACK else 'PL[W]'

        # Write properties sorted by name in upper case; strict mode escapes special chars
        props_text = ''.join(f'{k.upper()}[{_escape_value(v) if self._strict else v}]'
                             for k, v in sorted(props.items()))

        # Start the game tree and root node and write the properties and initial position
        text = f'(;{props_text}{setup_text}'

        # Write moves in order, using B or W for the color of each node
        for pos, color, message in self.moves:
            c = 'B' if color == COLOR_BLACK else 'W'

            # Convert on-board points to two letters and write passes as empty values
            if is_valid_position(pos, self.size, self.size):
                p = struct.pack('BB', 97 + pos[0], 97 + pos[1]).decode('utf-8')
            else:
                p = ''

            # Start a new node with a semicolon and add this move
            text += f';{c}[{p}]'

            # Attach the comment to the same node with special characters escaped
            if message is not None:
                text += f'C[{_escape_value(message)}]'

        # Close the game tree and return the SGF text
        text += ')'

        return text

    def create_initial_board(self) -> Board:
        '''Builds the initial board without moves and without captures.

        Returns:
            Board: Validated initial board
        Raises:
            GoException: If the size is unsupported or the setup cannot be reproduced
        '''
        if not 2 <= self.size <= MODEL_BOARD_SIZE:
            raise GoException(f'unsupported initial board size: {self.size}')

        board = Board(self.size, self.size)

        if not self._strict:
            if 'ha' in self.properties:
                board.set_handicap(int(self.properties['ha']))
            return board

        # Place stones by color and reject setups whose stones would be captured
        for color in (COLOR_BLACK, COLOR_WHITE):
            for pos, stone_color in self.initial_stones:
                if stone_color == color and board.play(pos, color)[2] != 0:
                    raise GoException('initial setup would capture stones')

        expected = dict(self.initial_stones)

        for y in range(self.size):
            for x in range(self.size):
                if board.get_color((x, y)) != expected.get((x, y), COLOR_EMPTY):
                    raise GoException('initial setup does not match the specified stones')

        return board

    def create_board(self) -> Board:
        '''Creates a board object.
        Returns:
            Board: Board object
        '''
        board = self.create_initial_board()

        for pos, color, _ in self.moves:
            board.play(pos, color)

        return board

    def __str__(self) -> str:
        '''Return a readable string representation.
        Returns:
            str: Result of the operation.
        '''
        text = ['komi: {}'.format(self.properties.get('km', 'N/A')),
                'player[X]: {}'.format(self.properties.get('pb', 'N/A')),
                'player[O]: {}'.format(self.properties.get('pw', 'N/A')),
                'result: {}'.format(self.properties.get('re', 'N/A')),
                'points:']
        text.extend([f'  {get_color_mark(c)}{p} : {m}' for p, c, m in self.moves])

        return "\n".join(text)
