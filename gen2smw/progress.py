"""What the converter is doing and how much work is left, for the page to show.

Work is in seconds as measured in a browser. The page corrects it by how long the finished part really took.
"""

import logging

progress = logging.getLogger(__name__)


def listening(seconds):
    """The emulator plays one voice from start to end."""
    return 0.06 * seconds


def making(held):
    """A loop is looked for from every start that the sound chip can hold, each time along the whole note."""
    return 0.15 * held * min(held, 5)


def report(left, text, *numbers):
    """`left` is None while the amount of work isn't known yet."""
    progress.info(text, *numbers, extra={'left': left})
