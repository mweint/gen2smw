"""Convert a Genesis log to a song, or a browser upload to a zip archive."""

import io
import logging
import zipfile
from typing import NamedTuple

from . import beat, channels, lengths, pitch, volume, text
from .instruments.record import record
from .reading import vgm
from .reading.song import read_song


progress = logging.getLogger(__name__)  # each step says what it does; the page shows it


class Port(NamedTuple):
    text: str
    samples: dict[str, bytes]


def make_port(log: vgm.Log, name: str) -> Port:
    song = read_song(log)
    timing = beat.place(song)
    bank = record(song)
    progress.info("Writing the song")
    assigned = channels.assign(timing, bank)
    written = lengths.lengths(assigned, timing, bank)
    levels = volume.volumes(written, bank, timing)
    notes = pitch.pitches(written, bank, timing)
    return Port(*text.write(name, timing, bank, written, levels, notes, log.tags))


def convert(file, name: str) -> bytes:
    """Keep the upload name as a single path component in both AddmusicK and the archive."""
    name = ''.join(c if c.isalnum() or c in ' -_.' else '_' for c in name).strip(' .') or 'song'
    port = make_port(vgm.read(file.to_bytes()), name)
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f'{name}.txt', port.text)
        for sample, data in port.samples.items():
            archive.writestr(f'{name}/{sample}.brr', data)
    return out.getvalue()
