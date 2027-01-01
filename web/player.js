const player = document.getElementById("player");
const play = document.getElementById("play");
const versions = player.querySelectorAll("[aria-pressed]");
const position = document.getElementById("position");
const time = document.getElementById("time");
let audio, buffers, source, started, frame;
let version = 0;

export function clock(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

function seek(seconds) {
  position.value = seconds;
  time.textContent = clock(seconds) + " / " + clock(position.max);
}

function update() {
  seek(audio.currentTime - started);
  frame = requestAnimationFrame(update);
}

function pause() {
  if (!source) return;
  cancelAnimationFrame(frame);
  source.onended = null;
  source.stop();
  source = null;
  play.textContent = "Play";
}

// Each version uses the same clock and duration. Replace just the playing sound.
function start(seconds) {
  pause();
  audio ??= new AudioContext();
  audio.resume();
  source = audio.createBufferSource();
  source.buffer = buffers[version];
  source.connect(audio.destination);
  source.onended = () => {
    pause();
    seek(0);
  };
  started = audio.currentTime - seconds;
  source.start(0, seconds);
  play.textContent = "Pause";
  update();
}

function select(index) {
  versions[version].setAttribute("aria-pressed", "false");
  version = index;
  versions[version].setAttribute("aria-pressed", "true");
  if (source) start(audio.currentTime - started);
}

versions.forEach((button, index) => button.onclick = () => select(index));
play.onclick = () => source ? pause() : start(position.valueAsNumber);
position.oninput = () => source ? start(position.valueAsNumber) : seek(position.valueAsNumber);

export function hidePlayer() {
  pause();
  buffers = null;
  player.hidden = true;
}

function loudness(track) {
  let power = 0;
  for (const channel of track) for (const sample of channel) power += sample * sample;
  return Math.sqrt(power / track[0].length);
}

// Play both as loud as the quieter one. Otherwise the louder one seems to sound better.
export function showPlayer(tracks, sampleRate) {
  const levels = tracks.map(loudness);
  const quietest = Math.min(...levels);
  buffers = tracks.map((track, version) => {
    const [left, right] = track.map(channel => channel.map(sample => sample * quietest / levels[version]));
    const buffer = new AudioBuffer({ numberOfChannels: 2, length: left.length, sampleRate });
    buffer.copyToChannel(left, 0);
    buffer.copyToChannel(right, 1);
    return buffer;
  });
  versions[1].disabled = buffers.length < 2; // the port can't always be played
  select(0);
  position.max = buffers[0].duration;
  seek(0);
  player.hidden = false;
}
