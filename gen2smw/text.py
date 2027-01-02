"""Spell complete notes, then label recurring phrases without moving their commands."""

from collections import Counter, defaultdict
from itertools import pairwise, groupby

from .beat import Beat, DRIVER_TICK
from .lengths import LONGEST, PLAIN, SPLIT_FROM, TRIPLETS, WHOLE, sounding
from .instruments.record import Bank
from .reading.ym2612 import Speakers
from .reading.vgm import RATE, Tags
from .volume import MASTER

LETTERS = 'c c+ d d+ e f f+ g g+ a a+ b'.split()
PAN = {Speakers.RIGHT: 0, Speakers.BOTH: 10, Speakers.LEFT: 20}
FIRST = 30  # first custom instrument
NO_RELEASE = '(!1,0)'
LENGTHS = PLAIN | TRIPLETS


def _length(ticks):
    whole, rest = divmod(ticks, WHOLE)
    words = ['1'] * whole
    if rest in LENGTHS:
        words.append(LENGTHS[rest])
    elif rest and rest % min(PLAIN) == 0:
        while rest:
            length = max(n for n in PLAIN if n <= rest)
            words.append(PLAIN[length])
            rest -= length
    elif rest:
        words.append(f'={rest}')
    return '^'.join(words)


def _name(number, item):
    kind = 'drum' if item.tuning.hz == 1 else 'bass' if item.tuning.hz < 131 else 'tone'  # C below middle C
    return f'{kind}{number + 1}'


def _settings(state, key, value):
    if state.get(key) != value:
        state[key] = value
        return [value]
    return []


def _moves(moves, boundaries):
    """The driver reads and advances $DD only after the first tick of each tie."""
    edges = sorted({*boundaries, *(b.at for b in moves)})
    for bend, limit in zip(moves, [*(b.at for b in moves[1:]), edges[-1]]):
        # A single register change takes one step on the first available tick.
        end = min(limit, bend.at + max(2, bend.ticks))
        start, steps = None, 0
        for at, until in pairwise(edges):
            if not bend.at <= at < end:
                continue
            span = min(until, end) - at
            if span > 1 and start is None:
                start = at
            # Music.cpp splits lengths >=128 every 96 ticks. The tie with
            # $DD is written separately so the command follows its first length.
            if start == at and until - at > LONGEST:
                steps += min(span, LONGEST) - 1
                at += LONGEST
                span = max(0, span - LONGEST)
            if span:
                ties = (span - 1) // LONGEST if until - at >= SPLIT_FROM else 0
                steps += span - 1 - ties
        yield (bend.at if start is None else start), (bend, steps)


def _note(n, pitch, volume, beat, state, seam, tempos=(), releases=()):
    """Commands at the same tick share a tie. Presets only occur on attacks."""
    commands = defaultdict(list)
    for pos, command in tempos:
        if n.start <= pos < n.end:
            commands[pos - n.start].append(command)
    commands[0] += _settings(state, '@', f'@{FIRST + n.instrument}')
    if releases:
        commands[0] += _settings(state, 'release', releases[n.instrument])
    vib = '$DF' if not pitch.vibrato else '$DE$%02X$%02X$%02X' % (pitch.wait, *pitch.vibrato)
    # A zero-speed vibrato keeps the driver's fractional pitch updates active on ties.
    if len(pitch.bends) > 1 and not pitch.vibrato:
        vib = '$DE$00$00$01'
    commands[0] += _settings(state, 'vibrato', vib)
    for t, side in n.part.sides:
        at = beat.ticks(n.start, (t - n.part.source.start) / RATE)
        if at < n.ticks:
            commands[at] += _settings(state, 'y', f'y{PAN[side]}')
    tremolo = volume[0].tremolo
    if tremolo or 'tremolo' in state:
        commands[0] += _settings(state, 'tremolo', '$E5$%02X$%02X$%02X' % tremolo if tremolo else '$FD')
    for change in volume:
        value = f'v{change.volume}'
        if change.ticks:
            commands[change.at].append(f'$E8${change.ticks:02X}${change.volume:02X}')
            state['v'] = value
        else:
            commands[change.at] += _settings(state, 'v', value)
    initial, *moves = pitch.bends
    previous = initial.key
    if seam is not None and 0 < seam < n.ticks:
        commands[seam].insert(0, '/')
    words = []
    # SubC_1 clears the driver's legato latch. Only the original attack may
    # prime it; enabling legato on a tie lets the next named pitch key on.
    last = max(commands)
    gate = n.gate
    release = None
    if moves or last + sounding(n.ticks - last, gate) != n.sounds:
        # q gates the final driver length, not the logical note. Spell its
        # already chosen release with a final two-tick q7 tie, then a rest.
        gate = 7
        # An explicit q prevents AddmusicK from merging this final tie into
        # the preceding length and moving its release one tick earlier.
        if n.sounds > 1:
            commands[n.sounds - 1].append('q7f')
        release = min(n.ticks, n.sounds + 1)
        commands[release]
    commands[0] += _settings(state, 'q', f'q{gate}f')
    bends = dict(_moves(moves, [*(at for at in commands if at < n.sounds), n.sounds]))
    short = {at for (at, (b, steps)), a in zip(bends.items(), pitch.bends)
             if a.key != b.key and not steps}
    if short:
        commands[0].append('$F4$01')
        # Close on the first tie after the last named pitch. A section jump
        # can skip other channels' commands at its very last tick.
        commands[max(short) + 1].append('$F4$01')
    boundaries = sorted({*commands, *bends, n.ticks})
    for at, until in pairwise(boundaries):
        words.extend(commands[at])
        bend, steps = bends.get(at, (None, 0))
        slide = ''
        symbol = 'r' if release is not None and at >= n.sounds else '^'
        duration = until - at
        if not at:
            words += _settings(state, 'fraction', f'$EE${initial.fraction:02X}')
            words += _settings(state, 'octave', f'o{initial.key // 12 - 1}')
            symbol = LETTERS[initial.key % 12]
        if bend:
            words += _settings(state, 'fraction', f'$EE${bend.fraction:02X}')
            octave, letter = bend.key // 12 - 1, LETTERS[bend.key % 12]
            if at in short:
                words += _settings(state, 'octave', f'o{octave}')
                symbol = letter
            elif bend.key != previous:
                up = octave - int(state['octave'][1:])
                slide = f'$DD$00${steps:02X}' + '>' * up + '<' * -up + letter
                state['octave'] = f'o{octave}'
            previous = bend.key
        if slide:
            first = min(duration, LONGEST)
            length = LENGTHS.get(first, f'={first}')  # $DD attaches to a single driver length
            words.append(symbol + length + ' ' + slide)
            if duration > first:
                words.append('^' + _length(duration - first))
        else:
            words.append(symbol + _length(duration))
    words.extend(commands[n.ticks])
    return ' '.join(words)


def _rest(start, end, tempos):
    words = []
    for pos, command in tempos:
        if start <= pos < end:
            if pos > start:
                words.append('r' + _length(pos - start))
            words.append(command)
            start = pos
    words.append('r' + _length(end - start))
    return ' '.join(words)


def _phrases(line, beat, end, pitches, volumes, tempos, releases=()):
    """A phrase starts at the first attack of its bar, even when the preceding note rings across it."""
    seam = beat.loop.start if beat.loop else None
    # The channel comes back to the seam with the settings of the song's end, so what follows declares its own.
    # Tremolo is off until something turns it on.
    unknown = {'tremolo': None} if any(volumes[n][0].tremolo for n in line) else {}
    position, bar, words, state = 0, None, [], {'release': NO_RELEASE}
    for n in line:
        if seam is not None and position <= seam <= n.start:
            if position < seam:
                words.append(_rest(position, seam, tempos))
            if words:
                yield ' '.join(words)
            yield '/'
            position, words, state, seam = seam, [], dict(unknown), None
        if position < n.start:
            words.append(_rest(position, n.start, tempos))
        if words and n.start // beat.bar != bar:
            yield ' '.join(words)
            words = []
            # Octave and q are compiler state. Calling a labelled bar doesn't
            # parse its directives again, so the next bar declares both.
            for key in ('octave', 'q'):
                state.pop(key, None)
        bar = n.start // beat.bar
        across = seam - n.start if seam is not None else None
        words.append(_note(n, pitches[n], volumes[n], beat, state, across, tempos, releases))
        position = n.end
        if seam is not None and seam < position:
            state, seam = dict(unknown), None
    if seam is not None and position <= seam:
        if position < seam:
            words.append(_rest(position, seam, tempos))
        words.append('/')
        position = seam
    if position < end:
        words.append(_rest(position, end, tempos))
    yield ' '.join(words)


def _runs(lines):
    """A repeated sequence of whole bars is one phrase. The slash stays outside all brackets."""
    starts = defaultdict(list)
    for line in lines:
        for i, bar in enumerate(line):
            if '/' not in bar:
                starts[bar].append((line, i))
    for line in lines:
        i = 0
        phrases = []
        while i < len(line):
            size = 1
            for other, j in starts[line[i]]:
                if other is line and j == i:
                    continue
                limit = min(len(line) - i, len(other) - j)
                if other is line:
                    limit = min(limit, abs(i - j))
                if limit <= size:
                    continue
                count = 1
                while count < limit and '/' not in line[i + count] and line[i + count] == other[j + count]:
                    count += 1
                size = max(size, count)
            phrases.append('\n'.join(line[i:i + size]))
            i += size
        yield phrases


def _releases(bank):
    """A remote command turns a key-off into the chip's fade, and another turns the envelope back on for the next note."""
    rates = sorted({item.release for item in bank.instruments} - {0})
    labels = {rate: label for label, rate in enumerate(rates, 2)}
    lines = ['(!1)[$F4$09]', *(f'(!{label})[$FA$01${0xA0 | rate:02X}]' for rate, label in labels.items())] if rates else []
    return lines, [f'(!{labels[item.release]},3) (!1,-1)' if item.release else NO_RELEASE for item in bank.instruments] if rates else []


def _loops(channels, first=1):
    channels = list(_runs(channels))
    counts = Counter(p for line in channels for p in line if '/' not in p)
    labels = {}  # remote commands have the numbers before the first
    for i, line in enumerate(channels):
        yield f'\n#{i}'
        for phrase, copies in groupby(line):
            times = len(list(copies))
            if counts[phrase] == 1 or '/' in phrase:
                yield phrase
            elif phrase in labels:
                yield f'({labels[phrase]}){times}'
            else:
                labels[phrase] = len(labels) + first
                yield f'({labels[phrase]})[ {phrase} ]{times}'


def _block(title, lines):
    return [title, '{', *('    ' + line for line in lines), '}', '']


def _credits(tags):
    """AddmusicK counts 32 bytes per SPC field. Keep whole names or words."""
    fields = []
    for key in ('title', 'game', 'author'):
        raw = getattr(tags, key)
        if key == 'author':
            raw = raw.replace(';', ',')
        value = ''.join(c if c.isalnum() or c in " .,!?&()+-_/':" else ' ' for c in raw)
        value = ' '.join(value.split())
        while len(value.encode()) > 32:
            if key == 'author':
                cut = max(value.rfind(mark) for mark in (',', '&', '/', ' and '))
                value = value[:cut].rstrip() if cut >= 0 else ''
            else:
                value = value.rpartition(' ')[0]
        if value:
            fields.append(f'#{key} "{value}"')
    return _block('#spc', fields) if fields else []


def write(name, beat: Beat, bank: Bank, lines, volumes, pitches, tags=Tags()):
    names = [_name(i, item) for i, item in enumerate(bank.instruments)]
    samples = {word: item.sample.data for word, item in zip(names, bank.instruments)}
    instruments = []
    for number, (word, item) in enumerate(zip(names, bank.instruments), FIRST):
        high, low = divmod(item.tuning.multiplier, 256)
        attack, sustain = item.sample.adsr
        instruments.append(f'"{word}.brr" ${attack:02X} ${sustain:02X} $B8 ${high:02X} ${low:02X} ; @{number}')
    end = beat.loop.stop if beat.loop else max(line[-1].end for line in lines)
    changes = dict(beat.changes)
    if beat.loop and changes and beat.at(beat.loop.start) != beat.at(end):
        changes[beat.loop.start] = beat.at(beat.loop.start)
    tempos = [(pos, f't{round(DRIVER_TICK / tick) - 1}') for pos, tick in sorted(changes.items())]
    remote, releases = _releases(bank)
    channels = [list(_phrases(line, beat, end, pitches, volumes, tempos if i == 0 else (), releases))
                for i, line in enumerate(lines)]
    text = ['#amk 2', '', *_credits(tags), f'#path "{name}"', '', *([] if beat.loop else ['?', '']),
            *_block('#samples', ['#optimized', *(f'"{word}.brr"' for word in names)]),
            *_block('#instruments', instruments),
            f'w{MASTER} t{beat.tempo}', '$F4$02', *remote, *_loops(channels, len(remote) + 1)]
    return '\n'.join(text) + '\n', samples
