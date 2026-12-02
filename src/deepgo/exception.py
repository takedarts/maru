class GoException(Exception):
    '''Exception class for Go game progression'''


class GTPCommandError(Exception):
    '''Exception reported as a GTP failure response without changing any state.

    Args:
        message (str): Message used in the GTP failure response
    '''
