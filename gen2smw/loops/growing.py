"""Let labeled phrases go on to the first note that isn't the same everywhere they're played."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace

from gen2smw.loops.steps import Loop, Parts, Step, common_start, ticks_in


@dataclass(frozen=True)
class _Play:
    """A place where a labeled phrase is played."""

    loop: Loop
    start: int  # ticks
    end: int
    before: Parts
    after: Parts


def grow_phrases(channels: list[Parts], bar: int) -> list[Parts]:
    """Move the steps next to a phrase into it, if they're the same everywhere.

    A phrase that starts or ends inside a bar can grow to the bar line. It only goes back over one for at
    least half a bar.
    """
    channels = _grow(channels, bar, forward=True)
    channels = _grow(channels, bar, forward=False)
    return _grow(channels, bar, forward=False, extra=bar, fewest=bar // 2)


def _grow(channels: list[Parts], bar: int, forward: bool, extra: int = 0, fewest: int = 0) -> list[Parts]:
    """`extra` is how far phrases can grow over the bar line, and `fewest` by how much at least, both in ticks."""
    neighbors: dict[Parts, list[Parts]] = defaultdict(list)
    for parts in channels:
        for play in _plays(parts, 0):
            room = extra + (-play.end if forward else play.start) % bar
            neighbors[play.loop.body].append(_steps_beside(play, room, forward))
    shared = {body: common_start(runs) for body, runs in neighbors.items() if len(runs) > 1}
    shared = {body: steps for body, steps in shared.items() if steps and ticks_in(steps) >= fewest}
    return [_with_moved(parts, shared, forward) for parts in channels]


def _plays(parts: Parts, start: int) -> Iterator[_Play]:
    """Every place where a phrase is played, also inside other loops."""
    for i, part in enumerate(parts):
        end = start + ticks_in((part,))
        if isinstance(part, Loop):
            if part.is_phrase:
                yield _Play(part, start, end, parts[:i], parts[i + 1:])
            yield from _plays(part.body, start)
        start = end


def _steps_beside(play: _Play, room: int, forward: bool) -> tuple[Step, ...]:
    """The steps after a phrase, or before it, that fit into some ticks, the closest first."""
    steps: list[Step] = []
    if play.loop.times > 1:
        return ()
    for part in play.after if forward else reversed(play.before):
        if isinstance(part, Loop) or part.ticks > room or play.loop.moved and not part.can_move:
            break
        room -= part.ticks
        steps.append(part.moved(-play.loop.moved))
    return tuple(steps)


def _with_moved(parts: Parts, shared: dict[Parts, Parts], forward: bool) -> Parts:
    """The same steps, but the shared ones are in the phrases next to them. `shared` has the closest first."""
    kept: list[Step | Loop] = []
    moved = 0
    for part in parts if forward else reversed(parts):
        if moved:
            moved -= 1
        elif isinstance(part, Loop):
            steps = shared.get(part.body, ()) if part.is_phrase else ()
            moved = len(steps)
            body = _with_moved(part.body, shared, forward)
            kept.append(replace(part, body=body + steps if forward else steps[::-1] + body))
        else:
            kept.append(part)
    return tuple(kept if forward else reversed(kept))
