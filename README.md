# Public-Appendix

Appendix for the ES710 project report, containing the simulation testbench, live measurement/visualization APIs, and the CIR-based trilateration implementation.

## Cloning with Submodules

To clone this repository together with its submodules (`Baenkeren` and `Project_API`):

```bash
git clone --recurse-submodules https://github.com/ES710-Viggos-Vovser/Public-Appendix.git
```

If you have already cloned the repository without submodules, initialize them with:

```bash
git submodule update --init --recursive
```

## Submodules

### `Baenkeren` — Sionna Ray-Tracing Testbench
[`Baenkeren`](https://github.com/ES710-Viggos-Vovser/Baenkeren) is the project's virtual propagation simulator and testbench built on NVIDIA Sionna RT.

**What it provides:**
- **3D Room Scenes & Definitions:** Blender-exported room meshes (`Test_scene/`, `Updated_scene/`, `Room_extended/`) and a centralized `RoomDefinition` (`Room_definition.py`) specifying geometry, obstacles, anchor coordinates, carrier frequency, and material properties.
- **Single- and Multi-TX Ray Tracing (`Bench.py`):** Exposes the `Baenkeren` interface class for placing one or multiple transmitters (`set_pos`, `sample_random_positions`) and running batched ray tracing in a single call.
- **Channel & Path Outputs:** Generates sampled UWB Channel Impulse Responses (`get_cir`, `get_cir_noise` with configurable AWGN/phase), sorted multipath taps (`get_tau_alpha`), raw Sionna `Paths` objects (`get_paths`), channel estimates (`get_H_est`, `get_H_noise`), and Line-of-Sight (LOS) masks (`get_los`).
- **Dataset Generation & Validation:** Includes parallel dataset generation scripts (`generate_data.py`, `generate_data_parallel.py`) and predefined validation points (`validation_points.json`).

### `Project_API` — Live MQTT CIR & 3D Plotter API
[`Project_API`](https://github.com/ES710-Viggos-Vovser/Project_API) provides lightweight Python interfaces for streaming live UWB hardware measurements and visualizing results in real time.

**What it provides:**
- **Live CIR & Trilateration Stream (`cir_api.py`):** Connects to the project MQTT broker in a background thread and exposes:
  - `get_cir(align=True, wait=2.0)` — returns the latest `(4, 300)` `complex64` CIR array across all anchors, optionally aligned in the frequency domain with fractional-sample precision so the first-path index matches the measured Time-of-Flight (ToF).
  - `get_trilat(wait=2.0)` — returns the latest `[x, y, z]` position estimate published on `computed/trilat/position`.
- **Real-Time 3D Plotter Client (`plotter_api.py`):** Sends live 3D coordinates (`send_xyz`) and CIR waveforms (`send_cir`) as JSON payloads over UDP to the 3D Plotter dashboard.

## Trilateration (`Trilateration/trilat.py`)

`Trilateration/trilat.py` implements 3D UWB transmitter localization directly from 4-channel complex CIR measurements:
1. **Trimmed Rayleigh CFAR (`detect_leading_edge`):** Estimates the noise floor from the CIR tail window while trimming upper-tail outliers (late multipath taps), computes a Rayleigh CFAR threshold for a target false-alarm probability (`pfa`), confirms the leading edge over consecutive samples, and refines the arrival index via first-local-peak Constant Fraction Discrimination (CFD) with sub-sample linear interpolation.
2. **3D Position Estimation (`cir_trilateration`):** Converts the four sub-sample arrival indices into ToF distances and solves a bounded Trust-Region Reflective (`trf`) nonlinear least-squares problem to estimate `[x, y, z]`.
3. **Residual Filtering (`get_best_residuals`):** Utility for computing Euclidean localization residuals against ground-truth positions and selecting the `n_best` lowest-error estimates per measurement point.
