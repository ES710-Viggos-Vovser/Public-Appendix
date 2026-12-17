# Public-Appendix

Appendix for the ES710 project report containing the virtual propagation testbench, live hardware APIs, trilateration baseline, and localization models.

## Repository Overview

- **`Baenkeren/`** — Sionna RT ray-tracing testbench (`Bench.py`, `Scene.py`, `Room_definition.py`) with 3D room scenes (`Test_scene/`, `Updated_scene/`, `Room_extended/`) for simulating single- and multi-TX UWB CIRs, path taps, and datasets (`generate_data.py`, `generate_data_parallel.py`).
- **`Project_API/`** — Lightweight Python APIs for live UWB measurements over MQTT (`cir_api.py`: fractional-sample ToF-aligned `get_cir` and `get_trilat`) and real-time 3D visualization over UDP (`plotter_api.py`: `send_xyz`, `send_cir`).
- **`Trilateration/`** — CIR-based 3D trilateration (`trilat.py`) using trimmed Rayleigh CFAR leading-edge detection with first-peak CFD/sub-sample interpolation and bounded `trf` nonlinear least-squares to estimate `[x, y, z]`.
- **`Feature_engineering/`** — Feature-based localization pipeline with PDP/delay feature extraction (`feature_extraction.py`), an MLP error estimator evaluated on real field points (`Test_FE_field_points.py`, `model/`), and a parallel DIRECT optimizer baseline (`Optimizer_real_pos.py`).
- **`featureless_cnn/`** — Featureless 2D CNN/CNN-GRU position error corrector (`featureless_cnn_model_def`, `featureless_cnn_model.pth`) and closed-loop evaluation script on real CIR measurements (`featurless_cnn_eval_real_testset`).
- **`multi-sampling/`** — 1D ResNet position corrector (`multiSamplemodel_def.py`, `multiSample_cir_position_corrector_1d_8h.pth`) that combines one measured CIR with seven simulated neighborhood CIRs in a closed-loop evaluator (`multiSample_closed_loop_testeren.py`).
- **`Testeren/`** — Real-world evaluation dataset (`Test_set.pickle`) storing ground-truth positions (`P`), trilateration initial guesses (`P_0`), and 4-anchor complex CIRs (`CIR`) for benchmarking the localization methods.
