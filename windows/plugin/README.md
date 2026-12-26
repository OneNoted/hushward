# Hushward VST3 plugin

Removes background noise from a microphone inside any 64-bit Windows VST3 host,
such as Elgato Wave Link. It runs on the CPU and does not use the GPU. Audio
never leaves your computer.

The plugin, its window and its audio engine are written in
[Blood](https://github.com/anomalyco/blood). The noise removal is NVIDIA's
[Real-time RE-USE](https://huggingface.co/nvidia/Real-time_RE-USE) model.

**Non-commercial use only.** NVIDIA released the model under the
[NSCLv1 licence](https://github.com/NVlabs/HMAR/blob/main/LICENSE), which does
not allow commercial use.

## Install

You need Windows 10 or 11 and a processor with AVX2 (Intel from 2013, AMD from
2015).

1. Download
   [Hushward-VST3.zip](https://github.com/OneNoted/hushward/releases/latest/download/Hushward-VST3.zip)
   and unpack it.
2. Copy the `Hushward.vst3` folder to `C:\Program Files\Common Files\VST3`.
3. Restart Wave Link, or rescan plugins in your host.
4. Add Hushward as the first effect on your microphone. Turn other noise
   removers off.

The first start downloads the model (54 MB) from NVIDIA. Until it is ready, your
microphone passes through unchanged.

If the download fails, the line at the bottom of the window says why, and
Hushward tries again every 30 seconds. `log.txt` has the details, in
`%LOCALAPPDATA%\hushward`. Wave Link keeps its own copy of that folder, under
`%LOCALAPPDATA%\Packages\<Wave Link>\LocalCache\Local\hushward`.

You can also download
[the model](https://huggingface.co/nvidia/Real-time_RE-USE/resolve/4c0c186272ca853cd18d832fc5c28777b62f32d1/model.safetensors)
yourself and save it as `%LOCALAPPDATA%\hushward\realtime.safetensors`.

## Use

- **Strength** mixes the cleaned sound with the original.
- **Best** is the default and adds about 60 ms of delay, plus your host's buffer.
  **Light** uses less CPU and adds 4 ms less, but lets more heavy breathing
  through. The window shows the exact delay.
- The switch at the top right turns Hushward off without changing the delay.

The line at the bottom shows what the plugin is doing and how much of one CPU
core it uses. If your PC is too busy, Hushward lets the original sound through
for that moment, and switches to a smaller version of the model if it keeps
happening.

## Build

You need Linux with the latest release of Blood, `clang` and `zig`. Run
`./build-windows.sh`. The plugin lands in `dist/Hushward.vst3`.

```sh
blood test --release
blood build hushward.plugin --emit cdylib -o Hushward.so
```

The second command builds the plugin for Linux without its window, which is
enough for [pluginval](https://github.com/Tracktion/pluginval).

## Licences

Hushward is [MIT](../../LICENSE). The model is not included here and has its own
non-commercial licence, above. VST is a registered trademark of Steinberg Media
Technologies GmbH.
