import numpy as np

from gen2smw import volume


def played(changes, size):
    """Driver Divide16, L_0FDB and L_1075: update now; snap on the last tick."""
    commands = {}
    for change in changes:
        commands.setdefault(change.at, []).append(change)
    current, delta, left, goal = 0, 0, 0, 0
    out = []
    for at in range(size):
        for change in commands.get(at, ()):
            if change.ticks:
                left, goal = change.ticks, change.volume
                delta = int((goal - (current >> 8)) * 256 / left)
            else:
                current = change.volume << 8
        if left:
            left -= 1
            current = current + delta if left else goal << 8
        out.append(volume.REGISTERS[current >> 8])
    return np.array(out)


def _off(changes, curve, gain=1):
    return abs(20 * np.log10(played(changes, len(curve)) / (gain * curve))).max()


def test_fades_start_where_the_last_one_ended():
    curve = 30 * np.exp(.8 * np.sin(np.arange(100) / 11))
    changes = volume._commands(volume._levels(30, curve, 1))
    assert 2 < len(changes) < 8 and _off(changes, curve) <= volume.CHANGE + .1


def test_one_volume_when_nobody_hears_the_difference():
    curve = np.linspace(10, 17, 40)
    changes = volume._commands(volume._levels(13, curve, 1))
    assert len(changes) == 1 and _off(changes, curve) <= volume.CHANGE


def test_quiet_note_does_not_jump_between_coarse_registers():
    curve = 1.5 * np.exp(.2 * np.sin(np.arange(60)))
    assert len(volume._commands(volume._levels(1.5, curve, 1))) == 1


def test_rise_is_one_gentle_fade():
    curve = np.linspace(2, 7, 40) ** 2
    changes = volume._commands(volume._levels(25, curve, 1))
    assert len(changes) == 2 and changes[1].ticks > 1 and _off(changes, curve) <= volume.CHANGE + .1
