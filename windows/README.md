# Hushward for Windows

Removes background noise from your microphone in real time, on an NVIDIA GPU.
It runs NVIDIA's own [RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE)
speech model at full precision. Audio never leaves your computer.

To use Hushward inside Elgato Wave Link or another VST3 host instead, see the
[plugin](plugin/README.md).

## Use

You need Windows 10 or 11, an RTX 20-series or newer GPU with a current driver,
and [VB-CABLE](https://vb-audio.com/Cable/) (free). Windows has no way to add a
virtual microphone without a driver, and VB-CABLE is that driver.

1. Install VB-CABLE and restart.
2. Run `hushward.exe`. The first run downloads the model (39 MB).
3. In Discord, Teams, OBS and so on, pick **CABLE Output** as the microphone.

Close the window or press Ctrl-C to stop.

```
hushward devices                      list microphones, outputs and GPUs
hushward check                        measure this GPU
hushward clean noisy.wav clean.wav    clean a recording
hushward --input "USB" --load 0.4     choose a microphone, use less of the GPU
```

At start it measures the GPU and picks the best preset that fits in `--load`
(0.7 by default). To choose yourself: `--rate 48000 --context 500 --hop 60`.

## Speed

Time per 40 ms of audio. The 5070 column is an **estimate**: the same 5090
limited to 48 of its 170 shader modules with CUDA MPS. A real 5070 has 46, at
lower clocks, with less cache and memory bandwidth.

| Preset | RTX 5090 | About a 5070 |
|---|---:|---:|
| 48 kHz, 1000 ms context | 23 ms | too slow |
| 48 kHz, 500 ms context | 15 ms | 35 ms |
| 24 kHz, 500 ms context | 10 ms | 19 ms |
| 16 kHz, 500 ms context | 9 ms | 15 ms |

Microphone to virtual cable measured 145 to 165 ms on Linux and under Wine.

## Build

Run `cargo build --release` in this folder on Windows. No CUDA toolkit is needed: the compiled GPU
code is in `kernels/model.ptx`. After changing `kernels/model.cu`, run
`kernels/build.sh` with `nvcc` installed.

`cargo test --release -- --include-ignored` also checks the output against
NVIDIA's code on your GPU. `tools/reference.py` made that reference.

## Licences

Hushward is [MIT](../LICENSE). The model is [OpenMDW-1.1](../licenses/OpenMDW-1.1.txt)
and is downloaded from NVIDIA, not included here.
