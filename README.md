# HAM QRM Remover

Live noise and interference removal for received HF voice (SSB/AM): audio
from the radio goes into a sound card, cleaned audio comes out of your
speakers or headphones.

![HAM QRM Remover main window](assets/main_window.png)

## What it removes

| Disturbance | Stage |
|---|---|
| Electrical clicks, ignition pulses, short static spikes | **Impulse blanker**: detects what speech cannot predict and re-synthesises those samples |
| Lightning crashes | **Static crash limiter**: ducks bursts that are louder than recent speech and spectrally flat |
| Mains-synchronous buzz (50/60/100/120 Hz pulsed noise from power supplies, LED drivers, dimmers) | **Buzz gate**: learns the period and burst shape, flattens the bursts before noise reduction |
| Hiss, atmospheric and steady electrical noise | **Noise reduction** (MMSE log-spectral amplitude) |
| Carriers, whistles, switching-supply tones | **Auto notch** (needs about 1.5 s to lock on) |
| Everything outside the voice passband | Adjustable low/high cut |

After the cleaning there is a small **tone control** (contour and treble) and
an output gain, to make the result easier on the ear.

## Signal path

```
input -> impulse blanker -> buzz gate -> [ passband x crash limiter x noise reduction x auto notch ]
      -> tone (contour, treble) -> output gain -> output
```

- The blanker and the buzz gate work first, on the wideband signal: filtering
  smears an impulse and makes it much harder to remove.
- The passband, noise reduction and notch are applied together in one
  spectral mask. The noise estimate only looks at the bins inside the passband.
- Tone comes after the noise reduction, so it does not boost the noise that
  was just removed. The output gain is last, so one control sets the final
  level (the output is hard-clipped at full scale).

The controls in the window are numbered in the same order (1 Interference,
2 Passband, 3 Noise reduction, 4 Tone, 5 Output). Each has a small pictogram
that follows the setting live and dims while its feature is off.

## Download

Ready-made binaries are attached to every
[GitHub Release](https://github.com/dacrhu/ham-qrm-remover/releases):

- **Linux**: `HAM_QRM_Remover-x86_64.AppImage` (`chmod +x`, then run; needs glibc 2.39 or newer)
- **Windows**: `HAM_QRM_Remover-windows-x86_64.zip` (unzip, run `ham-qrm-remover.exe`)
- **macOS** (Apple Silicon): `HAM_QRM_Remover-macos-arm64.zip` (ad-hoc signed, so the
  first launch needs right-click, Open)

The Windows and macOS builds are only smoke-tested in CI, not on real hardware yet.

## Install from source

Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/ham-qrm-remover
```

On Linux PortAudio must be installed (Fedora: `portaudio`, Debian/Ubuntu:
`libportaudio2`); `pactl` enables picking PipeWire sources and sinks by name.

Windows and macOS should work the same way (`.venv\Scripts\...` on Windows;
the `sounddevice` package ships PortAudio there), but **have not been tested
yet**. macOS will ask for microphone permission.

## Use

1. Choose **Radio audio in** and **Listen on**, then press **Start**.
   Do not listen on a device that feeds back into the input.
2. Keep the input peak below 0 dBFS; around -10 dBFS is a good level.
3. Noise profile: tune so that only noise is heard (between transmissions),
   press **Learn noise**. The profile is stored and reused. Untick **Use
   learned profile** to go back to the continuous estimate, which learns the
   noise from the live signal on its own.
4. **Space** toggles bypass, for comparison with the original. **N** plays only
   what is being removed; if you can follow the speech there, the filtering
   is too strong.

Tone (similar to the *contour* control of many transceivers):

- **Contour** is a peak (+) or dip (-) of up to 24 dB; **frequency** (300-3000 Hz)
  and **width** (0.25-3 octaves) say where it works. Useful to lift
  consonants around 1.5-2.5 kHz or to pull down a boomy low end.
- **Treble** is a high shelf of up to 24 dB above about 1.5 kHz.
- While any of them is not 0 dB, the spectrum shows where and how much it
  works: an amber gain strip at the top and a shaded band for the contour.
- Strong boosts can overload the output; lower the **Output gain** then.
  The tone controls are not applied in the *removed noise only* monitor.

Tuning: more **Depth** removes more noise but sounds more processed. If
voices crackle, raise the blanker threshold.

The radio's own noise blanker works on the wideband signal and handles
impulses better than anything after the SSB filter can; use both.

## Recordings

```bash
.venv/bin/ham-qrm-remover process in.wav out.wav --learn 2 --depth 18
```

`--learn 2` takes the noise profile from the first two seconds.
`--list-devices` prints the available sound devices.

## Development

```bash
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
```

## License

[MIT](LICENSE)
