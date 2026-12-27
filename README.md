# Karaoke Engine (`karaoke-engine`)

Real-time **Apple Music Sing**-style AI vocal separation & vocal level control backend for **Tidal Desktop (TidaLuna)** on Windows.

## Highlights

- **Automatic, Visible Downloads**: Everything is fetched on demand for this PC only: the Windows ML accelerator package for the hardware present (TensorRT-RTX on NVIDIA RTX, OpenVINO on Intel, QNN on Snapdragon X...), the AI models, and the FP16 models only when a GPU/NPU backend exists. Each download shows a small native progress window in the bottom-right corner (closing it hides it; the download keeps going). Console modes (`--self-test`, `--benchmark`) only log.
- **Hardware-Aware Acceleration (Windows ML)**: Runs on the fastest backend this PC has, with no CUDA or driver setup:
  - DirectML (any DirectX 12 GPU) and CPU are always available.
  - Windows ML downloads certified vendor EPs in the background on PCs with the hardware: **NVIDIA TensorRT-RTX** (RTX GPUs), **Intel OpenVINO** (Core Ultra NPU, Arc/iGPU, CPU), **Qualcomm QNN** (Snapdragon X NPU, `win-arm64` build), **AMD VitisAI** (Ryzen AI NPU).
  - On first use (and after a hardware, EP or model change), every backend runs one denoised KARA_2 chunk. Results are checked against CPU FP32 (must be ≤ −30 dB error) and saved to `%LOCALAPPDATA%\karaoke-engine\accelerator.json`. The fastest wins; an NPU within 1.5x of the fastest (and under 1 s) is preferred, to keep the GPU free and save power.
  - GPU/NPU backends use the FP16 models (`*.fp16.onnx`, fetched from the `models-fp16` release when published; FP32 otherwise). Set `KARAOKE_USE_FP16=0` to force FP32, `KARAOKE_NO_EP_DOWNLOAD=1` to skip vendor EP downloads.
  - RTX 4060, one denoised chunk (5.9 s of audio): TensorRT-RTX FP16 85 ms, DirectML FP16 123 ms, OpenVINO CPU 1.5 s.
- **Two Studio AI Models + Zero-Latency DSP Mode**:
  - **Karaoke (`UVR_MDXNET_KARA_2.onnx`)**: Removes lead vocals while preserving backing harmonies (`~50x` real-time on RTX 4060).
  - **Instrumental (`UVR-MDX-NET-Inst_HQ_3.onnx`)**: Removes all vocals for a pure instrumental stem (`~38x` real-time on RTX 4060).
  - **DSP**: Instant zero-VRAM Mid-Side spectral vocal suppression.
- **3-Stem Mixer (Moises-style, 100% local)**: Lead Vocals, Backing/Chorus and Instrumental, each with its own level, derived from the two models with no extra download:
  - `K = KARA_2(mix)` (instrumental + backing), `I = Inst_HQ_3(mix)` (instrumental)
  - **Lead = mix − K**, **Backing = K − I**, **Instrumental = I** (the three always sum back to the original mix)
  - **Lazy second pass**: `Inst_HQ_3` only runs when Backing and Instrumental are set to different levels. Once a track needs it, the pass is completed and cached.
- **Stem Denoise (on by default)**: MDX-Net models emit a faint hiss floor (~-70 dBFS, strongest at 8-14 kHz) even on silent input, audible as static in quiet passages. Each chunk is run on `x` and `-x` (as one batch-2 inference call) and combined as `(f(x) - f(-x)) / 2` (UVR's denoise), which cancels it. Costs about 1.3x inference; toggle with `config.denoise`. Denoised stems are cached under a separate key (`<hash>dn`).
- **Smooth Gradual Crossfades & Vocal Melt**: Keeps original Tidal audio playing cleanly while preparing uncached tracks, then performs a 650 ms cosine crossfade and a 1.15 s gradual vocal fade-out into the AI stem.
- **Persistent Zero-Copy Disk Cache (`KRK1`)**: Caches separated PCM16 stems in `%LOCALAPPDATA%\karaoke-engine\cache\` (configurable LRU quota, default `2 GB`) so replayed songs switch in `< 20 ms` with `0%` GPU load.
- **Silent Background Daemon + Auto-Startup**: Runs invisibly in the background on `ws://127.0.0.1:5445/control` and automatically registers in Windows Startup (`HKCU\...\Run`) on first launch. The entry runs `%LOCALAPPDATA%\karaoke-engine\startup.ps1`, which starts the engine with a hidden window.

---

## Quick Start (End Users)

1. Download **`karaoke-engine-win-x64.zip`** (Lite — auto-downloads AI models on first use) or **`karaoke-engine-win-x64-full-models.zip`** (Full Offline — includes both `.onnx` models pre-bundled) from [**GitHub Releases**](https://github.com/itzzexcel/karaoke-engine/releases/latest).
2. Extract the folder anywhere and double-click **`karaoke-engine.exe`**.
   - It runs silently in the background, registers itself to start with Windows automatically, and listens on `ws://127.0.0.1:5445/control`.
3. Open **Tidal Desktop** with the `@itzzexcel/karaoke` TidaLuna plugin enabled, click the microphone icon in the player bar, and adjust the **Level (`0% – 100%`)**.

---

## Command-Line Flags

| Flag | Description |
| :--- | :--- |
| *(no flags)* | Runs silently in the background and registers Windows auto-startup on first run |
| `--show-console` | Keeps the console window visible with live log output |
| `--no-startup` | Runs without registering in Windows Startup |
| `--install-startup` | Registers `karaoke-engine.exe` in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` and exits |
| `--uninstall-startup` | Removes `karaoke-engine.exe` from Windows Startup and exits |
| `--prefetch-models` | Downloads both `UVR_MDXNET_KARA_2.onnx` and `UVR-MDX-NET-Inst_HQ_3.onnx` into `%LOCALAPPDATA%\karaoke-engine\models` |
| `--self-test` | Runs automated FFT, DSP, ONNX zero-GC benchmark on the selected backend, denoise silence check, `KRK1` disk cache and stem-mixer verification |
| `--benchmark` | Re-runs the per-PC backend benchmark (after a driver or hardware change), prints the ranking and saves it |

---

## Building & Packaging Releases

Run the included PowerShell script to build a **self-contained Windows x64 release** (no `.NET 9` installation required on user machines):

```powershell
# Lite ZIP (~35 MB, downloads AI models on demand) + Full ZIP (~155 MB, includes both ONNX models)
.\publish-release.ps1 -IncludeModels
```

For Snapdragon X PCs, build the native ARM64 release (the QNN NPU backend cannot load into an emulated x64 process):

```powershell
.\publish-release.ps1 -Arch arm64
```

To publish the FP16 models the engine fetches, run `Scripts\convert_fp16.py` and upload `UVR_MDXNET_KARA_2.fp16.onnx` and `UVR-MDX-NET-Inst_HQ_3.fp16.onnx` to a release tagged `models-fp16`.

Output archives are written to:
- `dist\karaoke-engine-win-x64.zip`
- `dist\karaoke-engine-win-x64-full-models.zip`

---

## WebSocket Protocol (`/control`, API v2)

`config` accepts `stemGains` (each `0..1`) and `denoise` (bool, default `true`) next to the existing fields:

```json
{ "type": "config", "mode": "stems", "stemGains": { "lead": 0.15, "backing": 1, "instrumental": 1 } }
```

`mode` is `stems` or `dsp`. The legacy `karaoke` / `instrumental` modes are still accepted and mapped onto the mixer (`karaoke` = lead at `vocalGain`; `instrumental` = lead and backing at `vocalGain`).

`status` adds `apiVersion: 2`, `stemGains`, `instRequested` (the lazy Inst_HQ_3 pass is active for the track) and `instSeparatedPct`. `separatedPct` still reports the KARA_2 pass.
