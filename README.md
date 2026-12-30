# HAM QRM Remover

Live noise and interference removal for received HF voice (SSB/AM): audio
from the radio goes into a sound card, cleaned audio comes out of your
speakers or headphones.

![HAM QRM Remover main window](assets/main_window.png)

## What it removes

| Disturbance | Stage |
|---|---|
| Electrical clicks, ignition pulses, short static spikes | **Impulse blanker**: detects what speech cannot predict and re-synthesises those samples |
| Irregular bursts of short pulses, smeared by the SSB filter | **Impulse blanker** at threshold 5 or lower: also turns down what towers over the level around it |
| Lightning crashes | **Static crash limiter**: ducks bursts that are louder than recent speech and spectrally flat |
| Mains-synchronous buzz (50/60/100/120 Hz pulsed noise from power supplies, LED drivers, dimmers) | **Buzz gate**: learns the period and burst shape, flattens the bursts before noise reduction |
| Hiss, atmospheric and steady electrical noise | **Noise reduction** (MMSE log-spectral amplitude) |
| Carriers, whistles, switching-supply tones | **Auto notch** (needs about 1.5 s to lock on) |
| Everything outside the passband | Adjustable low/high cut, down to 50 Hz wide |
| Fading (QSB): the speech level swinging up and down | **Anti-fading leveler** (optional, no fading period to set) |

After the cleaning there is a small **tone control** (contour and treble), the
optional **anti-fading leveler** and an output gain, to make the result easier
on the ear.

## Signal path

```
input -> impulse blanker -> buzz gate -> [ crash limiter x noise reduction x auto notch
      x leveler x tone (contour, treble) ] -> passband -> output gain -> output
```

- The blanker and the buzz gate work first, on the wideband signal: filtering
  smears an impulse and makes it much harder to remove.
- Noise reduction, notch, leveler and tone are applied together in one
  spectral mask. The passband is a separate, steep filter after it (the mask
  is too coarse for a narrow one); it adds about 43 ms of delay, or
  85 ms when the cuts are linked (the sharp filter).
- The leveler measures the cleaned speech, so noise does not move it, and
  comes before the tone controls.
- Tone comes after the noise reduction, so it does not boost the noise that
  was just removed. The output gain is last, so one control sets the final
  level (the output is hard-clipped at full scale).

## The window

Along the top: **Start**, **Reset filters**, **Audio devices**, the devices in
use and the version. Below it the spectrum and the six sections, with the
**Level** meter on the right.

- The sections are numbered along the signal path, left to right. Every
  switch and slider has a small pictogram that follows its setting live and
  dims while its feature is off. A section has its own colour, which its
  switches and slider fills share.
- Sliders are vertical, with a scale; **double-click** one to reset it to its
  default. A slider that starts from zero (contour, treble, output gain) fills
  from the zero mark.
- **Level** shows the peak level of the audio coming in from the radio (IN)
  and going out to the speakers (OUT), with peak hold and a clip lamp
  (click it to clear). Aim at about -10 dBFS on IN, out of the red zone.
- **Reset filters** turns every filter off and sets every slider to its default.
- **Audio devices** opens the choice of input and output device and a *Rescan*
  button. It is set once, so only a one-line summary stays on screen. A
  problem (for example a device that cannot be opened) shows in red in its place.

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

1. Press **Audio devices** and choose **Radio audio in** and **Listen on**
   (once; the choice is remembered), then press **Start**.
   Do not listen on a device that feeds back into the input.
2. Keep the input peak below 0 dBFS; around -10 dBFS is a good level.
3. Noise profile: tune so that only noise is heard (between transmissions),
   press **Learn noise**; the button fills up while it listens (2 s). The
   profile is stored and reused. Switch off **Use profile** to go back to the
   continuous estimate, which learns the noise from the live signal on its
   own. **Follows level** scales the profile with the current noise level.
4. **Space** toggles bypass, for comparison with the original. **N** plays only
   what is being removed; if you can follow the speech there, the filtering
   is too strong.

Passband: **Low cut** and **High cut** can be closed to 50 Hz, the width of
one FT8 signal (10 Hz steps; the mouse wheel moves one step). Switch on
**Link** to lock the width: the two cuts then move together, the filter turns
sharp (30 Hz edges instead of 45 Hz, about 80 dB down instead of 60 dB), and **Shift**
slides the whole band up or down (its value is the centre frequency). Switch
**Auto notch** off when listening to a narrow digital signal, it may take the
tones for carriers.

Tone (similar to the *contour* control of many transceivers):

- **Contour** is a peak (+) or dip (-) of up to 24 dB; **frequency** (300-3000 Hz)
  and **width** (0.25-3 octaves) say where it works. Useful to lift
  consonants around 1.5-2.5 kHz or to pull down a boomy low end.
- **Treble** is a high shelf of up to 24 dB above about 1.5 kHz.
- While any of them is not 0 dB, the spectrum shows where and how much it
  works: an amber gain strip at the top and a shaded band for the contour.
- Strong boosts can overload the output; lower the **Output gain** then.
  The tone controls are not applied in the *removed noise only* monitor.

Anti-fading leveler (QSB): it rides the volume the way an operator does with
the volume knob. The station is heard at its usual level (its best level so
far, which is forgotten only very slowly, and after 30 s of silence, or when
you switch the leveler on, it starts afresh); when it sinks, the leveler adds as much as it sank,
and takes it back when the signal returns. It never cuts, so the overall
loudness stays where it was. No fading period needs to be set.

- It follows the *peak* speech level (averaged over about 80 ms), which rises
  quickly and falls slowly (up to about 3 dB per second after a short hold), so
  syllables and short pauses do not move it, only a fade does. After a pause
  the first seconds follow faster, because the fade went on during the pause.
- It only moves while speech is clearly above the noise (after noise
  reduction), so it stays put in short pauses. In a longer pause (over 1.5 s)
  the gain eases back to zero, so the hiss is not pumped up between the overs;
  it is back within a fraction of a second when speech returns. The boost is
  limited to 24 dB. Speech buried in the noise is not lifted, but a weak
  band (speech only a few dB over the noise) is fine: the hiss comes up with
  the speech, as it would with the volume knob.
- **Strength** is how much of the correction is applied (100 % = fully,
  0 % = nothing). The **Gain** bar next to it shows what the leveler adds right
  now, so you can watch it work. The lamp beside the switch blinks amber while
  the leveler is still learning the station's usual level (a few seconds of
  speech), then turns green. `QRM_LEVELER_DEBUG=1` prints what it sees, twice
  a second, to the terminal. Very fast fades (several dB per second) are
  followed with a lag.

Tuning: more **Depth** removes more noise but sounds more processed. If
voices crackle, raise the blanker threshold.

Against bursts of pulses (a rattle the radio's noise blanker can reduce) set
the blanker **Threshold** to 5 or lower: about 4 is a good start. The lower it
is, the more the pulses are turned down, and the more speech is affected.
Above 5 this limiter is off.

The radio's own noise blanker works on the wideband signal and handles
impulses better than anything after the SSB filter can; use both.

## Updates

At startup the program asks GitHub, in the background, whether a newer
[release](https://github.com/dacrhu/ham-qrm-remover/releases) exists, and says
so with a notice and in the version label at the top right (click it for
*About*). Nothing is sent but the request itself, and any failure (offline,
no answer) is silent. Untick *Check for a newer version at startup* in *About*
to turn it off.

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
