
"""
closed_loop_testeren.py

Closed-loop position test using a pandas pickle DataFrame with:
    P      : true/correct XYZ position
    P_0    : initial trilateration estimate
    CIR    : measured CIR recorded at P

The output is one pandas DataFrame with:
    P, CIR, P_0, P_est, T_Span

The physical H_real measurement remains fixed throughout
each closed-loop test.

Seven simulated H_sim measurements are regenerated
around the current position estimate at every step.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# ============================================================
# PROJECT IMPORTS
# ============================================================

import Baenkeren.Bench as bn
from model_def import CIRPositionCorrector1D


# ============================================================
# USER CONFIGURATION
# ============================================================

DATASET_PATH = (
    PROJECT_ROOT
    / "JonB"
    / "pytorch"
    / "testing_real_measurements"
    / "Test_set.pickle"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "JonB"
    / "models_7h"
    / "cir_position_corrector_1d_8h.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "JonB"
    / "pytorch"
    / "testing_real_measurements"
)

OUTPUT_PATH = OUTPUT_DIR / "closed_loop_test_results.pickle"


# ============================================================
# CLOSED-LOOP SETTINGS
# ============================================================

MAX_STEPS = 5

GAIN = 0.35
MAX_DELTA_STEP = 0.30
GOAL_TOLERANCE = 0.00


# ============================================================
# SIMULATED CIR SETTINGS
# ============================================================

MIN_SIM_OFFSET = 0.1
MAX_SIM_OFFSET = 0.5


# ============================================================
# CIR DIMENSIONS
# ============================================================

CIR_SIZE = 300
NUM_RX = 4
NUM_CIR_MEASUREMENTS = 8


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 90


# ============================================================
# DATASET FILTERING
# ============================================================

MAX_SAMPLES = None

POSITION_GROUP_TOLERANCE = 0.05
MAX_SAMPLES_PER_POSITION_GROUP = 30


# ============================================================
# PRINT SETTINGS
# ============================================================

PRINT_EVERY_TEST = True


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(path):
    """Load the pandas DataFrame containing P, P_0 and CIR."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset ikke fundet: {path}"
        )

    data = pd.read_pickle(path)

    required_columns = ["P", "P_0", "CIR"]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise KeyError(
            f"Datasættet mangler kolonnerne: {missing}. "
            f"Fundne kolonner: {list(data.columns)}"
        )

    if MAX_SAMPLES is not None:
        data = data.iloc[:MAX_SAMPLES].copy()

    return data


def as_position(value, column_name):
    """Convert one P/P_0 entry to a finite XYZ vector."""

    position = np.asarray(
        value,
        dtype=np.float64
    ).squeeze()

    if position.shape != (3,):
        raise ValueError(
            f"{column_name} skal have shape (3,), "
            f"men har {position.shape}. "
            f"Værdi: {value!r}"
        )

    if not np.all(np.isfinite(position)):
        raise ValueError(
            f"{column_name} indeholder NaN eller inf."
        )

    return position


def limit_samples_per_position_group(data):
    """
    Keep at most MAX_SAMPLES_PER_POSITION_GROUP rows
    from each sequential group of nearby true positions P.
    """

    if data.empty:
        return data.copy(), 0, 0

    keep_indices = []
    current_group_size = 0
    number_of_groups = 0
    skipped_samples = 0
    previous_position = None

    for row_index, value in zip(
        data.index,
        data["P"].to_numpy()
    ):

        current_position = as_position(
            value,
            "P"
        )

        starts_new_group = (
            previous_position is None
            or np.linalg.norm(
                current_position - previous_position
            ) > POSITION_GROUP_TOLERANCE
        )

        if starts_new_group:
            number_of_groups += 1
            current_group_size = 0

        if current_group_size < MAX_SAMPLES_PER_POSITION_GROUP:
            keep_indices.append(row_index)
            current_group_size += 1
        else:
            skipped_samples += 1

        previous_position = current_position

    filtered_data = data.loc[keep_indices].copy()

    return (
        filtered_data,
        number_of_groups,
        skipped_samples
    )


# ============================================================
# CIR SHAPE HANDLING
# ============================================================

def ensure_cir_shape(cir):
    """
    Convert one CIR to [taps, RX] = [300, 4].

    Supports:
        [4, 300]
        [300, 4]

    Also supports real/imaginary parts in the final dimension.
    """

    cir = np.asarray(cir)

    if cir.ndim == 3 and cir.shape[-1] == 2:
        cir = (
            cir[..., 0]
            + 1j * cir[..., 1]
        )

    cir = np.squeeze(cir)

    if cir.shape == (NUM_RX, CIR_SIZE):
        cir = cir.T

    elif cir.shape == (CIR_SIZE, NUM_RX):
        pass

    else:
        raise ValueError(
            f"Uventet CIR-shape {cir.shape}. "
            f"Forventede "
            f"({NUM_RX}, {CIR_SIZE}) eller "
            f"({CIR_SIZE}, {NUM_RX})."
        )

    if not np.all(np.isfinite(cir)):
        raise ValueError(
            "CIR indeholder NaN eller inf."
        )

    return cir


# ============================================================
# ROOM / SIMULATED CIR GENERATION
# ============================================================

def clip_to_room(position, room):
    """Clip XYZ coordinates to the room's configured boundaries."""

    position = np.asarray(
        position,
        dtype=np.float64
    ).copy()

    position[0] = np.clip(
        position[0],
        room.X_MIN,
        room.X_MAX
    )

    position[1] = np.clip(
        position[1],
        room.Y_MIN,
        room.Y_MAX
    )

    position[2] = np.clip(
        position[2],
        room.Z_BOUNDS[0],
        room.Z_BOUNDS[1]
    )

    return position


def generate_7_simulated_cirs(room, current_estimate):
    """
    Generate seven H_sim CIRs around the current position estimate.

    H_sim1:
        Generated exactly at current_estimate.

    H_sim2...H_sim7:
        Generated at six random offset positions.
    """

    current_estimate = np.asarray(
        current_estimate,
        dtype=np.float64
    )

    simulated_cirs = []

    # --------------------------------------------------------
    # H_sim1: exactly at the current estimate
    # --------------------------------------------------------

    room.set_pos(current_estimate)

    simulated_cirs.append(
        ensure_cir_shape(room.get_H_est())
    )

    # --------------------------------------------------------
    # H_sim2 ... H_sim7: random positions around estimate
    # --------------------------------------------------------

    for _ in range(6):

        direction = np.random.normal(size=3)

        direction_norm = np.linalg.norm(direction)

        while direction_norm < 1e-12:

            direction = np.random.normal(size=3)
            direction_norm = np.linalg.norm(direction)

        direction /= direction_norm

        distance = np.random.uniform(
            MIN_SIM_OFFSET,
            MAX_SIM_OFFSET
        )

        simulated_position = clip_to_room(
            current_estimate + direction * distance,
            room
        )

        room.set_pos(simulated_position)

        simulated_cirs.append(
            ensure_cir_shape(room.get_H_est())
        )

    # Restore simulator to current estimate.
    room.set_pos(current_estimate)

    if len(simulated_cirs) != 7:
        raise RuntimeError(
            f"Forventede 7 H_sim, "
            f"men genererede {len(simulated_cirs)}."
        )

    return simulated_cirs


# ============================================================
# MODEL INPUT
# ============================================================

def prepare_model_input(h_real, h_sim_list, device):
    """
    Build the same input layout as the existing 8H 1D model.

    Combined complex CIR:
        [300, 4, 8]

    After separating real/imaginary parts:
        [1, 8, 300, 8]

    Eight measurements:
        H_real, H_sim1, ..., H_sim7
    """

    h_real = ensure_cir_shape(h_real)

    if len(h_sim_list) != 7:
        raise ValueError(
            "Modellen skal modtage præcis syv H_sim."
        )

    h_sim_list = [
        ensure_cir_shape(h)
        for h in h_sim_list
    ]

    h_all = np.stack(
        [h_real] + h_sim_list,
        axis=-1
    )

    expected_shape = (
        CIR_SIZE,
        NUM_RX,
        NUM_CIR_MEASUREMENTS
    )

    if h_all.shape != expected_shape:
        raise ValueError(
            f"Samlet CIR har shape {h_all.shape}; "
            f"forventede {expected_shape}."
        )

    # [300, 4, 8] -> [300, 2, 4, 8]
    x = np.stack(
        [
            np.real(h_all),
            np.imag(h_all)
        ],
        axis=1
    )

    # [300, 2, 4, 8]
    # -> [2, 4, 300, 8]
    # -> [8, 300, 8]

    x = np.transpose(
        x,
        (1, 2, 0, 3)
    )

    x = x.reshape(
        8,
        CIR_SIZE,
        NUM_CIR_MEASUREMENTS
    )

    tensor = torch.as_tensor(
        x,
        dtype=torch.float32
    ).unsqueeze(0)

    return tensor.to(device)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_path, device):

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model ikke fundet: {model_path}"
        )

    model = CIRPositionCorrector1D()

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint["model_state_dict"]

    elif (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):

        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print(f"Model indlæst: {model_path}")
    print(f"Device: {device}")

    return model


# ============================================================
# MODEL PREDICTION
# ============================================================

@torch.no_grad()
def predict_delta_p(
    h_real,
    room,
    current_estimate,
    model,
    device
):
    """
    Predict one XYZ correction using fixed H_real
    and seven freshly generated H_sim measurements.
    """

    h_sim_list = generate_7_simulated_cirs(
        room,
        current_estimate
    )

    model_input = prepare_model_input(
        h_real,
        h_sim_list,
        device
    )

    prediction = model(model_input)

    delta_p = (
        prediction
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if (
        delta_p.shape != (3,)
        or not np.all(np.isfinite(delta_p))
    ):

        raise ValueError(
            f"Modellen returnerede ugyldig delta_p: {delta_p}"
        )

    return delta_p


# ============================================================
# ONE INDIVIDUAL CLOSED-LOOP TEST
# ============================================================

def run_single_test(
    p,
    cir,
    p_0,
    room,
    model,
    device,
    test_number
):
    """
    Run one sample from start to finish.

    H_real remains fixed because the physical CIR
    was recorded at the true position P.

    Seven H_sim measurements are regenerated around
    the current position estimate during every step.
    """

    test_start_time = time.perf_counter()

    # --------------------------------------------------------
    # Convert input data
    # --------------------------------------------------------

    p = as_position(p, "P")
    p_0 = as_position(p_0, "P_0")

    h_real = ensure_cir_shape(cir)

    # Initial estimate is the trilateration position.
    p_est = p_0.copy()

    start_error = float(
        np.linalg.norm(p - p_est)
    )

    if PRINT_EVERY_TEST:

        print(
            f"\nTest {test_number}: "
            f"startfejl={start_error:.4f} m, "
            f"P_0={np.round(p_0, 4)}"
        )

    # --------------------------------------------------------
    # Closed-loop iterations
    # --------------------------------------------------------

    steps_completed = 0

    for step in range(1, MAX_STEPS + 1):

        current_error = float(
            np.linalg.norm(p - p_est)
        )

        # Stop if the target tolerance has been reached.
        if current_error <= GOAL_TOLERANCE:
            break

        # ----------------------------------------------------
        # Predict delta_p
        # ----------------------------------------------------

        delta_p = predict_delta_p(
            h_real=h_real,
            room=room,
            current_estimate=p_est,
            model=model,
            device=device
        )

        # ----------------------------------------------------
        # Limit the size of the predicted movement
        # ----------------------------------------------------

        delta_norm = float(
            np.linalg.norm(delta_p)
        )

        if delta_norm > MAX_DELTA_STEP:

            delta_p = (
                delta_p
                * (MAX_DELTA_STEP / delta_norm)
            )

        # ----------------------------------------------------
        # Update position estimate
        # ----------------------------------------------------

        p_est = p_est + GAIN * delta_p

        # Keep estimate inside the simulator room.
        p_est = clip_to_room(
            p_est,
            room
        )

        steps_completed = step

    # --------------------------------------------------------
    # Final estimate and error
    # --------------------------------------------------------

    final_error = float(
        np.linalg.norm(p - p_est)
    )

    t_span = float(
        time.perf_counter() - test_start_time
    )

    if PRINT_EVERY_TEST:

        print(
            f"Test {test_number} færdig: "
            f"slutfejl={final_error:.4f} m, "
            f"steps={steps_completed}, "
            f"T_Span={t_span:.4f} s"
        )

    return (
        p_est,
        t_span,
        start_error,
        final_error,
        steps_completed
    )


# ============================================================
# RUN ALL TESTS AND SAVE ONE OUTPUT DATAFRAME
# ============================================================

def run_closed_loop_tests():

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------------
    # Load physical measurement dataset
    # --------------------------------------------------------

    print("Indlæser datasæt...")

    data = load_dataset(DATASET_PATH)

    original_sample_count = len(data)

    data, number_of_groups, skipped_samples = (
        limit_samples_per_position_group(data)
    )

    print(
        f"Samples indlæst fra datasættet: "
        f"{original_sample_count}"
    )

    print(
        f"Sammenhængende positionsgrupper: "
        f"{number_of_groups}"
    )

    print(
        f"Maksimalt antal tests pr. gruppe: "
        f"{MAX_SAMPLES_PER_POSITION_GROUP}"
    )

    print(
        f"Positionsgruppetolerance: "
        f"{POSITION_GROUP_TOLERANCE * 100:.1f} cm"
    )

    print(
        f"Samples sprunget over pga. gruppegrænsen: "
        f"{skipped_samples}"
    )

    print(
        f"Samples der faktisk testes: {len(data)}"
    )

    print(
        f"Kolonner: {list(data.columns)}"
    )

    # --------------------------------------------------------
    # Validate positions
    # --------------------------------------------------------

    P = np.vstack([
        as_position(value, "P")
        for value in data["P"].to_numpy()
    ])

    P_0 = np.vstack([
        as_position(value, "P_0")
        for value in data["P_0"].to_numpy()
    ])

    if P.shape[1] != 3 or P_0.shape[1] != 3:

        raise ValueError(
            f"P og P_0 skal begge have tre koordinater. "
            f"Fik P={P.shape}, P_0={P_0.shape}."
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        MODEL_PATH,
        device
    )

    # --------------------------------------------------------
    # Initialize Sionna room
    # --------------------------------------------------------

    print("\nInitialiserer Sionna-room...")

    room = bn.SionnaRoom()
    room.setup_room()

    # --------------------------------------------------------
    # Run tests
    # --------------------------------------------------------

    output_rows = []

    for i in range(len(data)):

        cir_original = data["CIR"].iloc[i]

        try:

            (
                p_est,
                t_span,
                start_error,
                final_error,
                steps_completed
            ) = run_single_test(
                p=P[i],
                cir=cir_original,
                p_0=P_0[i],
                room=room,
                model=model,
                device=device,
                test_number=i + 1
            )

            # Preserve the five requested output columns.
            output_rows.append({

                "P": np.asarray(
                    data["P"].iloc[i]
                ),

                "CIR": np.asarray(
                    cir_original
                ),

                "P_0": np.asarray(
                    data["P_0"].iloc[i]
                ),

                "P_est": p_est,

                "T_Span": t_span,

            })

        except Exception as exc:

            print(
                f"\nFEJL i test {i + 1}: "
                f"{type(exc).__name__}: {exc}"
            )

            raise

    # --------------------------------------------------------
    # Create one output DataFrame
    # --------------------------------------------------------

    result_df = pd.DataFrame(
        output_rows,
        columns=[
            "P",
            "CIR",
            "P_0",
            "P_est",
            "T_Span"
        ]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_pickle(
        OUTPUT_PATH
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    final_errors = np.linalg.norm(
        np.vstack(
            result_df["P"].to_numpy()
        )
        -
        np.vstack(
            result_df["P_est"].to_numpy()
        ),
        axis=1
    )

    initial_errors = np.linalg.norm(
        P - P_0,
        axis=1
    )

    print("\n" + "=" * 65)
    print("CLOSED-LOOP TEST FÆRDIG")
    print("=" * 65)

    print(
        f"Samples gennemført:          "
        f"{len(result_df)}"
    )

    print(
        f"Gennemsnitlig startfejl:     "
        f"{np.mean(initial_errors):.4f} m"
    )

    print(
        f"Gennemsnitlig slutfejl:      "
        f"{np.mean(final_errors):.4f} m"
    )

    print(
        f"Median slutfejl:             "
        f"{np.median(final_errors):.4f} m"
    )

    print(
        f"Gennemsnitlig forbedring:    "
        f"{np.mean(initial_errors - final_errors):+.4f} m"
    )

    print(
        f"Gennemsnitlig T_Span:        "
        f"{result_df['T_Span'].mean():.4f} s"
    )

    print(
        f"\nResultater gemt i:\n{OUTPUT_PATH}"
    )

    print("\nOutputkolonner:")
    print(list(result_df.columns))


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    run_closed_loop_tests()
