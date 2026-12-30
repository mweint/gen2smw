from __future__ import annotations

import numpy as np

from gen2smw.song_file.driver_time import COMMANDS, GOES_ON, NOTE, RUN_CODE, busy_times


def test_the_driver_is_busy_where_notes_and_commands_are() -> None:
    [(times, loop)] = busy_times(["l16 c / @30 v200 d r=6 $EE$40 ^=6"], {})
    assert loop == 12 and len(times) == 36
    np.testing.assert_allclose(times[[0, 12, 24, 30]], [NOTE, NOTE + COMMANDS["@"] + COMMANDS["v"], 0, COMMANDS["$EE"]])


def test_loops_and_phrases_take_time_as_often_as_they_are_played() -> None:
    first, second = busy_times(["l16 [[c [d]2]]2 (1)[e r]2", "l16 (1)3"], {})
    assert [len(times) for times, _ in (first, second)] == [10 * 12, 6 * 12]
    assert [np.flatnonzero(times >= NOTE).tolist() for times, _ in (first, second)] == [
        [0, 12, 24, 36, 48, 60, 72, 96], [0, 24, 48]]


def test_a_vibrato_takes_time_on_every_tick_until_it_is_turned_off() -> None:
    [(times, _)] = busy_times(["l16 $DE$04$0C$78 c $DF d"], {})
    assert (times[1:12] == GOES_ON["$DE"]).all() and not times[13:].any()


def test_a_code_takes_time_whenever_a_note_starts() -> None:
    [(times, _)] = busy_times(["l16 (!800,-1) c d (!800,8) e"], {"800": "$F4$09"})
    code = RUN_CODE + COMMANDS["$F4"]
    np.testing.assert_allclose(times[[0, 12, 24]], [COMMANDS["(!"] + NOTE + code, NOTE + code, COMMANDS["(!"] + NOTE])
