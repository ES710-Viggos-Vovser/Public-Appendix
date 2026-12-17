"""
CIR-based 3D Trilateration
==========================

Estimates the 3D position of an Ultra-Wideband (UWB) transmitter from complex
Channel Impulse Responses (CIRs) measured across four spatially separated
receivers (anchors).

Pipeline
--------
1. **Noise estimation (Trimmed Rayleigh CFAR):** Estimates the Rayleigh scale
   parameter from a designated noise-only tail window of each CIR magnitude
   profile, trimming the upper tail to remain robust against stray late
   multipath taps.
2. **Leading-edge detection:** Applies a Constant False-Alarm Rate (CFAR)
   threshold with consecutive-sample confirmation to locate the first-path
   arrival, followed by first-local-peak Constant Fraction Discrimination (CFD)
   and sub-sample linear interpolation.
3. **Range conversion:** Converts each receiver's sub-sample arrival index to
   Time-of-Flight (ToF) and physical distance using the speed of light.
4. **3D trilateration:** Solves a bounded nonlinear least-squares problem
   (Trust Region Reflective) minimizing the difference between predicted and
   measured anchor-to-transmitter distances.
"""

import numpy as np
from scipy.optimize import least_squares

# Default anchor (receiver) coordinates in meters: (x, y, z)
DEFAULT_RECEIVER_POSITIONS = (
    (0.01, 0.01, 2.20),
    (0.30, 4.20, 2.12),
    (5.30, 1.60, 2.08),
    (3.06, 2.93, 2.37),
)

# Speed of light in vacuum [m/s]
SPEED_OF_LIGHT = 299792458.0


def detect_leading_edge(
    magnitude,
    noise_window=(200, 250),
    pfa=3e-5,
    consecutive_samples=2,
    cfd_fraction=0.05,
    trim_fraction=0.1,
):
    """
    Estimate the leading-edge arrival sample of a 1D CIR magnitude profile.

    Uses a trimmed Rayleigh CFAR noise estimator on ``noise_window`` followed by
    consecutive-sample confirmation, first-local-peak Constant Fraction
    Discrimination (CFD), and sub-sample linear interpolation.

    Parameters
    ----------
    magnitude : array_like, shape (N,)
        Magnitude (|CIR|) of a single receiver channel.
    noise_window : tuple of (int, int), optional
        Sample index slice ``(start, end)`` assumed to contain only receiver
        noise (late tail of the CIR). Default is ``(200, 250)``.
    pfa : float, optional
        Target per-sample Rayleigh false-alarm probability in ``(0, 1)``.
        Default is ``3e-5``.
    consecutive_samples : int, optional
        Minimum number of consecutive samples required above the CFAR threshold
        to confirm a valid leading edge. Default is ``2``.
    cfd_fraction : float, optional
        Fraction of the first local peak used for Constant Fraction
        Discrimination in ``[0, 1)``. Set to ``0`` to disable CFD and use only
        the CFAR threshold. Default is ``0.05``.
    trim_fraction : float, optional
        Upper fraction of ``noise_window`` samples discarded before estimating
        the Rayleigh scale parameter, guarding against stray late multipath
        components. Must be in ``[0, 0.5)``. Default is ``0.1``.

    Returns
    -------
    arrival_sample : float
        Estimated (sub-sample) leading-edge arrival index.
    """
    magnitude = np.asarray(magnitude, dtype=float)
    n_samples = magnitude.shape[0]
    noise_start, noise_end = noise_window

    # Validate inputs before computing statistics
    if not (0 <= noise_start < noise_end <= n_samples):
        raise ValueError(
            f"noise_window {noise_window} out of bounds for CIR length {n_samples}"
        )
    if not (0.0 < pfa < 1.0):
        raise ValueError("pfa must be between 0 and 1")
    if consecutive_samples < 1:
        raise ValueError("consecutive_samples must be at least 1")
    if not (0.0 <= cfd_fraction < 1.0):
        raise ValueError("cfd_fraction must be in [0, 1)")
    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0, 0.5)")

    eps = np.finfo(float).eps

    # ------------------------------------------------------------------
    # 1. Trimmed Rayleigh noise estimation on the noise-only tail window
    # ------------------------------------------------------------------
    # Complex AWGN has Rayleigh-distributed magnitude |h| ~ Rayleigh(sigma_r).
    # Trimming the top `trim_fraction` of samples prevents late multipath taps
    # from inflating the noise estimate; `rayleigh_corr` corrects the resulting
    # downward bias using the exact truncated Rayleigh second moment.
    noise = magnitude[noise_start:noise_end]
    n_noise = noise.shape[0]
    n_trim = int(np.floor(n_noise * trim_fraction))
    n_keep = max(1, n_noise - n_trim)

    if n_trim > 0 and n_keep < n_noise:
        noise_kept = np.sort(noise)[:n_keep]
        q = n_keep / n_noise
        # Exact conditional expectation E[X^2 / (2*sigma^2) | X <= x_q] for Rayleigh
        rayleigh_corr = 1.0 + ((1.0 - q) * np.log(1.0 - q)) / q
        sigma_r = np.sqrt(np.mean(noise_kept ** 2) / (2.0 * rayleigh_corr))
    else:
        sigma_r = np.sqrt(np.mean(noise ** 2) / 2.0)

    # Guard against degenerate zero-valued trimmed windows
    if sigma_r <= eps:
        sigma_r = np.sqrt(np.mean(noise ** 2) / 2.0)

    # Rayleigh CFAR threshold satisfying P(|h| > T) = exp(-T^2 / (2*sigma_r^2)) = pfa
    threshold = sigma_r * np.sqrt(-2.0 * np.log(pfa))

    # ------------------------------------------------------------------
    # 2. Leading-edge detection (search prior to noise window, up to peak)
    # ------------------------------------------------------------------
    search_end = noise_start if noise_start > 0 else n_samples
    signal = magnitude[:search_end]
    peak_idx = int(np.argmax(signal))
    peak_val = signal[peak_idx]

    if peak_val <= eps:
        return 0.0

    # Restrict search to samples up to and including the global peak
    search = signal[: peak_idx + 1]
    above_threshold = search > threshold

    # Require `consecutive_samples` adjacent samples above threshold via moving sum
    if len(above_threshold) >= consecutive_samples:
        window = np.ones(consecutive_samples, dtype=int)
        consecutive_count = np.convolve(
            above_threshold.astype(int),
            window,
            mode="valid",
        )
        indices = np.where(consecutive_count == consecutive_samples)[0]
    else:
        indices = np.array([], dtype=int)

    if len(indices) > 0:
        edge_start = int(indices[0])
    else:
        # Fallback if no consecutive run is found: walk backward from the global peak
        edge_start = peak_idx
        while edge_start > 0 and signal[edge_start - 1] > threshold:
            edge_start -= 1

    # ------------------------------------------------------------------
    # 3. First-peak CFD and sub-sample linear interpolation
    # ------------------------------------------------------------------
    # Climb from `edge_start` to the first local maximum (the direct/first path
    # peak rather than a potentially stronger later multipath peak), then find
    # where the rising edge crosses `max(threshold, cfd_fraction * first_peak)`.
    if cfd_fraction > 0.0:
        first_peak_idx = edge_start
        while (
            first_peak_idx + 1 < len(signal)
            and signal[first_peak_idx + 1] >= signal[first_peak_idx]
        ):
            first_peak_idx += 1

        ref_threshold = max(threshold, cfd_fraction * signal[first_peak_idx])
        edge_idx = first_peak_idx
        while edge_idx > 0 and signal[edge_idx - 1] >= ref_threshold:
            edge_idx -= 1
    else:
        ref_threshold = threshold
        edge_idx = edge_start

    # Linearly interpolate between (edge_idx - 1) and edge_idx for sub-sample precision
    if edge_idx > 0 and signal[edge_idx] > signal[edge_idx - 1]:
        frac = (ref_threshold - signal[edge_idx - 1]) / (
            signal[edge_idx] - signal[edge_idx - 1]
        )
        return float((edge_idx - 1) + np.clip(frac, 0.0, 1.0))

    return float(edge_idx)


def cir_trilateration(
    cir,
    receiver_positions=DEFAULT_RECEIVER_POSITIONS,
    fs=1e9,
    noise_window=(200, 250),
    pfa=3e-5,
    consecutive_samples=2,
    cfd_fraction=0.05,
):
    """
    Estimate 3D transmitter position from 4-channel complex CIR measurements.

    Parameters
    ----------
    cir : array_like, shape (4, N)
        Complex CIR measurements, one row per receiver anchor.
    receiver_positions : array_like, shape (4, 3), optional
        Known 3D anchor coordinates ``(x, y, z)`` in meters.
    fs : float, optional
        CIR sampling frequency in Hz. Default is ``1e9`` (1 GHz).
    noise_window : tuple of (int, int), optional
        Sample index slice ``(start, end)`` used for noise estimation.
    pfa : float, optional
        Target per-sample Rayleigh false-alarm probability for CFAR detection.
    consecutive_samples : int, optional
        Number of consecutive samples required above the CFAR threshold.
    cfd_fraction : float, optional
        First-peak Constant Fraction Discriminator ratio in ``[0, 1)``.

    Returns
    -------
    position : ndarray, shape (3,)
        Estimated 3D transmitter coordinates ``[x, y, z]`` in meters.
    """
    cir = np.asarray(cir)
    receiver_positions = np.asarray(receiver_positions, dtype=float)

    if cir.ndim != 2 or cir.shape[0] != 4:
        raise ValueError("CIR must have shape (4, N)")
    if receiver_positions.shape != (4, 3):
        raise ValueError("Receiver positions must have shape (4, 3)")
    if not np.iscomplexobj(cir):
        raise ValueError("CIR must contain complex values")

    # ------------------------------------------------------------------
    # 1. Estimate first-path arrival time for each of the 4 anchors
    # ------------------------------------------------------------------
    magnitude = np.abs(cir)
    arrival_times = np.empty(4, dtype=float)

    for i in range(4):
        arrival_sample = detect_leading_edge(
            magnitude[i],
            noise_window=noise_window,
            pfa=pfa,
            consecutive_samples=consecutive_samples,
            cfd_fraction=cfd_fraction,
        )
        arrival_times[i] = arrival_sample / fs

    # ------------------------------------------------------------------
    # 2. Convert Time-of-Flight (ToF) to physical distances [m]
    # ------------------------------------------------------------------
    distances = arrival_times * SPEED_OF_LIGHT

    # ------------------------------------------------------------------
    # 3. Bounded nonlinear least-squares trilateration
    # ------------------------------------------------------------------
    def residuals(position):
        """Range residuals: ||r_i - p||_2 - d_i for each anchor i."""
        predicted_distances = np.linalg.norm(
            receiver_positions - position,
            axis=1,
        )
        return predicted_distances - distances

    # Initialize solver at the centroid of the anchor array (clamped inside bounds)
    x0 = np.mean(receiver_positions, axis=0)
    x0[0] = max(x0[0], 0.01)
    x0[2] = np.clip(x0[2], -0.99, 2.99)

    # Physical room bounds: x >= 0, y >= -3, -1 <= z <= 3 [m]
    lower_bounds = [0.0, -3.0, -1.0]
    upper_bounds = [np.inf, np.inf, 3.0]

    result = least_squares(
        residuals,
        x0,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
    )

    return result.x


def get_best_residuals(df, n_best=50):
    """
    Filter a measurement DataFrame to keep the ``n_best`` lowest-error
    trilateration estimates per unique ground-truth position.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing columns ``"P"`` (ground-truth 3D positions) and
        ``"P_0"`` (estimated 3D positions).
    n_best : int, optional
        Number of lowest-residual rows to retain per unique ground-truth point.
        Default is ``50``.

    Returns
    -------
    df_best : pandas.DataFrame
        Filtered DataFrame with an added ``"residual"`` column containing the
        Euclidean position error ``||P - P_0||_2`` in meters.
    """
    df = df.copy()

    # Compute Euclidean localization error for each measurement
    df["residual"] = [
        np.linalg.norm(np.asarray(p) - np.asarray(p0))
        for p, p0 in zip(df["P"], df["P_0"])
    ]

    # Create a hashable key for grouping by unique ground-truth 3D coordinates
    df["_point_key"] = df["P"].apply(
        lambda p: tuple(np.asarray(p).flatten())
    )

    # Retain the n_best measurements with smallest localization error per point
    df_best = (
        df.sort_values("residual")
          .groupby("_point_key", sort=False)
          .head(n_best)
          .drop(columns="_point_key")
          .reset_index(drop=True)
    )

    return df_best


if __name__ == "__main__":
    # Example usage with a synthetic complex CIR
    rng = np.random.default_rng(42)
    fs = 1e9
    n_samples = 300
    true_pos = np.array([2.5, 2.0, 1.0])

    # Synthesize simple delayed impulses + complex AWGN for each anchor
    anchors = np.asarray(DEFAULT_RECEIVER_POSITIONS)
    synthetic_cir = (rng.normal(0, 1e-3, (4, n_samples))
                     + 1j * rng.normal(0, 1e-3, (4, n_samples)))
    for idx, anchor in enumerate(anchors):
        dist = np.linalg.norm(anchor - true_pos)
        sample_idx = int(round((dist / SPEED_OF_LIGHT) * fs))
        if 0 <= sample_idx < n_samples:
            synthetic_cir[idx, sample_idx] += 1.0 + 0.0j

    est_pos = cir_trilateration(synthetic_cir, anchors, fs=fs)
    print(f"True position:      {true_pos}")
    print(f"Estimated position: {np.round(est_pos, 4)}")
