"""
Scene.py
========

Generisk Sionna-lag: opsætter scenen ud fra en ``RoomDefinition``, flytter
TX/RX'er, løser stier og udregner kanalen. Intet her er rum-specifikt - det
ligger i Room_definition.py.

Dataflow::

    solve_paths()  ->  Paths (Sionna)
    paths_to_tau_alpha()  ->  tau, alpha, valid   [num_tx, num_rx, P]
    sample_cir()  ->  h                           [num_tx, num_rx, N]
"""
from typing import NamedTuple

import numpy as np
import sionna.rt as sn

from .Room_definition import DEFAULT_ROOM, RX_POS, RoomDefinition  # noqa: F401  (RX_POS re-eksporteres)

try:
    import torch
    _DEV = torch.device("cuda") if torch.cuda.is_available() else None
except ImportError:                                   # ingen torch -> numpy-stien
    torch = None
    _DEV = None
 

# ----------------------------------------------------------------------
# Konstanter
# ----------------------------------------------------------------------
W = 499.2e6          # bandbredde
TP = 1 / W           # chip-periode ≈ 2,0032 ns (standarden angiver Tp ≈ 2 ns)
BETA = 0.5
FS = 998.4e6         # tap-gitter (samplingfrekvens)

PATH_SOLVER_KWARGS = dict(
    max_depth=5,
    samples_per_src=10**4,
    max_num_paths_per_src=10**5,
    specular_reflection=True,
    diffraction=True,
    refraction=True,
    diffuse_reflection=True,
    edge_diffraction=True,
    los=True,
)


class PathTaps(NamedTuple):
    """Kanalen til ét TX som (tau, alpha) pr. modtager. Alle felter har shape [num_rx, P].

    tau   : sti-forsinkelser i sekunder, sorteret stigende. NaN hvor ``valid`` er False.
    alpha : komplekse stigevinninger. 0 hvor ``valid`` er False.
    valid : bool, om sti-pladsen er en rigtig sti (rækkerne er paddet til samme P).
    """
    tau: np.ndarray
    alpha: np.ndarray
    valid: np.ndarray


# ----------------------------------------------------------------------
# Scene og enheder
# ----------------------------------------------------------------------
def init_scene(rx_pos=RX_POS, room: RoomDefinition = DEFAULT_ROOM):
    """Indlæs scenen, sæt materialer og opret start-TX samt modtagere."""
    scene = sn.load_scene(str(room.scene_file), merge_shapes=False)
    scene.frequency = room.frequency

    scene.tx_array = sn.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = sn.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    set_tx_positions(scene, [room.default_tx_position])
    set_rx_positions(scene, rx_pos)

    for name, coeff in room.material_scattering.items():
        scene.get(name).scattering_coefficient = coeff
    for m in scene.radio_materials.values():
        m.scattering_pattern = sn.LambertianPattern()

    return scene


def _tx_name(i):
    return "tx" if i == 0 else f"tx+{i}"       # TX 0 hedder stadig "tx" som før


def _rx_name(i):
    return f"rx+{i}"


def _sync_devices(scene, devices, name_of, make, positions):
    """Sørg for at scenen har præcis ``len(positions)`` enheder på de givne positioner.
    Eksisterende enheder genbruges (billigt), manglende oprettes, overskydende fjernes."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    wanted = {name_of(i): p for i, p in enumerate(positions)}
    for name in list(devices):
        if name not in wanted:
            scene.remove(name)
    for name, p in wanted.items():
        p = [float(v) for v in p]
        if name in devices:
            devices[name].position = p
        else:
            scene.add(make(name, p))


def set_tx_positions(scene, positions):
    """Sæt ét eller flere TX'er (``positions``: [x,y,z] eller (M,3))."""
    _sync_devices(scene, scene.transmitters, _tx_name,
                  lambda n, p: sn.Transmitter(n, position=p, orientation=[0, 0, 0]), positions)


def set_rx_positions(scene, positions):
    """Sæt modtagerne (``positions``: (R,3)). Antallet af RX'er følger ``positions``."""
    _sync_devices(scene, scene.receivers, _rx_name,
                  lambda n, p: sn.Receiver(n, position=p, orientation=[0, 0, 0]), positions)


def update_tx_pos(scene, tx_pos):
    """Flyt transmitter(e). Accepterer [x,y,z] (som før) eller en liste/array (M,3)."""
    set_tx_positions(scene, tx_pos)


def update_rx_pos(scene, rx_pos):
    """Flyt modtagerne til nye positioner."""
    set_rx_positions(scene, rx_pos)


# ----------------------------------------------------------------------
# Stier
# ----------------------------------------------------------------------
def solve_paths(scene):
    """Kør ray-tracing for alle TX/RX'er i scenen. Returnerer Sionnas ``Paths``."""
    path_solver = sn.PathSolver()
    path_solver.loop_mode = "evaluated"
    scene.radio_materials["itu_brick"].thickness = 0.8 # Assumed we basically need to pass 3 meters of brick if we want to noclipp


    return path_solver(scene, **PATH_SOLVER_KWARGS)


def paths_to_tau_alpha(paths):
    """Træk (tau, alpha, valid) ud af ``Paths``. Alle har shape [num_tx, num_rx, P].

    Stierne er sorteret efter forsinkelse (ugyldige sidst) og P er trimmet til det
    største antal gyldige stier. Ugyldige pladser har alpha=0 og tau=NaN."""
    a, tau = paths.cir(normalize_delays=False, out_type="numpy")
    alpha = a[:, 0, :, 0, :, 0]                       # [num_rx, num_tx, P]
    tau = tau.reshape(alpha.shape)
    valid = paths.valid.numpy().reshape(alpha.shape)

    # -> [num_tx, num_rx, P]
    alpha, tau, valid = (np.swapaxes(x, 0, 1) for x in (alpha, tau, valid))

    order = np.argsort(np.where(valid, tau, np.inf), axis=-1, kind="stable")
    alpha, tau, valid = (np.take_along_axis(x, order, axis=-1) for x in (alpha, tau, valid))

    p_max = int(valid.sum(axis=-1).max()) if valid.size else 0
    alpha, tau, valid = alpha[..., :p_max], tau[..., :p_max], valid[..., :p_max]

    tau = np.where(valid, tau.astype(np.float64), np.nan)
    alpha = np.where(valid, alpha.astype(np.complex128), 0.0)
    return tau, alpha, valid


def get_los_matrix(scene):
    """bool-array [num_tx, num_rx]: er der line of sight mellem TX og RX?"""
    path_solver = sn.PathSolver()
    path_solver.loop_mode = "evaluated"
    paths = path_solver(scene, max_depth=0, los=True)   # kun den direkte sti
    valid = np.asarray(paths.valid)                      # [num_rx, num_tx, num_paths]
    return valid.any(axis=-1).T


def get_los(scene):
    """Som før: tuple af bool pr. RX. Ved flere TX'er: liste af tuples (én pr. TX)."""
    rows = [tuple(bool(x) for x in row) for row in get_los_matrix(scene)]
    return rows[0] if len(rows) == 1 else rows


# ----------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------
def uwb_pulse(t, Tp=TP, beta=BETA):
    """Autokorrelation af 802.15.4 RRC-pulsen = raised cosine, p(0) = 1.  (numpy, uændret)"""
    x = np.asarray(t) / Tp
    den = 1 - (2 * beta * x) ** 2
    sing = np.isclose(den, 0, atol=1e-9)                       # t = ±Tp/(2β): 0/0
    p = np.sinc(x) * np.cos(np.pi * beta * x) / np.where(sing, 1.0, den)
    return np.where(sing, (np.pi / 4) * np.sinc(1 / (2 * beta)), p)
 
 
def _uwb_pulse_torch(x, beta, thr):
    """Samme puls som uwb_pulse, men x = t/Tp er allerede et torch-tensor."""
    den = 1 - (2 * beta * x) ** 2
    sing = den.abs() < thr
    p = torch.sinc(x) * torch.cos(torch.pi * beta * x) / torch.where(sing, torch.ones_like(den), den)
    lim = (np.pi / 4) * float(np.sinc(1 / (2 * beta)))
    return torch.where(sing, torch.full_like(p, lim), p)
 
 
# ----------------------------------------------------------------------
# GPU-implementering
# ----------------------------------------------------------------------
def _sample_cir_torch(tau, alpha, valid, n_samples, normalise, leading_edge,
                      le_index, max_elems, dtype):
    dev = _DEV
    if dtype is None:
        dtype = torch.float32
    # float32: pulsens 0/0-punkt rammes ikke præcist -> bredere tærskel
    thr = 1e-3 if dtype == torch.float32 else 1e-9
 
    def T(x, dt):
        if torch.is_tensor(x):
            return x.to(device=dev, dtype=dt)
        return torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
 
    valid = T(valid, torch.bool)
    tau = T(tau, torch.float64)
    alpha = T(alpha, torch.complex128)
    tau = torch.where(valid, tau, torch.zeros_like(tau))               # fjern NaN
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
 
    if leading_edge:
        # forskydningen laves i float64, så præcisionen bevares
        tau_first = torch.where(valid, tau, torch.full_like(tau, float("inf"))).amin(dim=-1, keepdim=True)
        tau_first = torch.where(torch.isfinite(tau_first), tau_first, torch.zeros_like(tau_first))
        tau = tau - tau_first + le_index / FS
 
    tau_s = (tau * FS).to(dtype)                                       # forsinkelse i samples
    a = torch.stack([alpha.real, alpha.imag], dim=-2).to(dtype)        # [..., 2, P]
 
    lead = tau_s.shape[:-1]
    n_paths = tau_s.shape[-1]
    l = torch.arange(n_samples, device=dev, dtype=dtype)               # sample-indeks
    Tp_s = TP * FS                                                     # Tp i samples
    h = torch.zeros(lead + (2, n_samples), dtype=dtype, device=dev)
 
    chunk = max(1, int(max_elems // max(1, int(np.prod(lead)) * n_samples)))
    for s in range(0, n_paths, chunk):
        x = (l - tau_s[..., s:s + chunk, None]) / Tp_s                 # [..., Pc, N]
        h += a[..., s:s + chunk] @ _uwb_pulse_torch(x, BETA, thr)      # [...,2,Pc] @ [...,Pc,N]
 
    hc = torch.complex(h[..., 0, :], h[..., 1, :])
    if normalise:
        c = (hc.real ** 2 + hc.imag ** 2).sum(dim=-1, keepdim=True)
        hc = torch.where(c > 0, hc / torch.sqrt(c).clamp_min(1e-30), torch.zeros_like(hc))
    return hc.cpu().numpy().astype(np.complex128)
 
 
# ----------------------------------------------------------------------
# Original numpy-implementering (reference + fallback)
# ----------------------------------------------------------------------
def _sample_cir_numpy(tau, alpha, valid, n_samples=300, normalise=True,
                      leading_edge=False, le_index=50, max_elems=10_000_000):
    valid = np.asarray(valid, dtype=bool)
    tau = np.where(valid, np.asarray(tau, dtype=np.float64), 0.0)       # fjern NaN
    alpha = np.where(valid, np.asarray(alpha, dtype=np.complex128), 0.0)
 
    if leading_edge:
        tau_first = np.min(np.where(valid, tau, np.inf), axis=-1, keepdims=True)
        tau_first = np.where(np.isfinite(tau_first), tau_first, 0.0)    # link uden stier
        tau = tau - tau_first + le_index / FS                           # første sti -> sample le_index
 
    t_axis = np.arange(n_samples) / FS
    lead = tau.shape[:-1]
    n_paths = tau.shape[-1]
    h = np.zeros(lead + (n_samples,), dtype=np.complex128)
 
    chunk = max(1, int(max_elems // max(1, int(np.prod(lead)) * n_samples)))
    for s in range(0, n_paths, chunk):
        t = tau[..., s:s + chunk]
        a = alpha[..., s:s + chunk]
        h += np.sum(a[..., None] * uwb_pulse(t_axis - t[..., None]), axis=-2)
 
    if normalise:
        c = np.sum(np.abs(h) ** 2, axis=-1, keepdims=True)
        h = np.divide(h, np.sqrt(c), out=np.zeros_like(h), where=c > 0)
    return h
 
 
# ----------------------------------------------------------------------
# Offentlig funktion (samme signatur som før + use_gpu/dtype)
# ----------------------------------------------------------------------
def sample_cir(tau, alpha, valid, n_samples=300, normalise=True,
               leading_edge=False, le_index=50, max_elems=100_000_000,
               use_gpu=True, dtype=None):
    """Sample kanalen på tap-gitteret: h[l] = sum_i alpha_i * pulse(l/FS - tau_i).
 
    tau/alpha/valid : [..., P] (typisk [num_tx, num_rx, P])
    Returnerer       : [..., n_samples], komplekst (numpy complex128).
 
    normalise    : energi 1 pr. link
    leading_edge : forskyd hvert link så første gyldige sti lander på sample ``le_index``
    max_elems    : øvre grænse for midlertidig hukommelse pr. bid (GPU: 100M float32 ~ 400 MB pr. temp.)
    use_gpu      : False tvinger numpy-stien
    dtype        : torch.float32 (hurtig, default) eller torch.float64 (præcis men langsom på GPU)
    """
    if use_gpu and _DEV is not None:
        return _sample_cir_torch(tau, alpha, valid, n_samples, normalise,
                                 leading_edge, le_index, max_elems, dtype)
    return _sample_cir_numpy(tau, alpha, valid, n_samples, normalise,
                             leading_edge, le_index, min(max_elems, 10_000_000))
 
 
# ----------------------------------------------------------------------
# Hurtig sanity-test (kør én gang med rigtige tau/alpha/valid fra et get_cir-kald):
#
#   h_gpu = sample_cir(tau, alpha, valid, use_gpu=True)
#   h_cpu = sample_cir(tau, alpha, valid, use_gpu=False)
#   print(np.max(np.abs(h_gpu - h_cpu)))        # forvent ~1e-5 eller mindre (normaliseret)
# ----------------------------------------------------------------------
 
def compute_h(scene, NUM_SAMPLES=1026, normalise=True, log_scale=False,
              leading_edge=False, LE_INDEX=50):
    """(Bagudkompatibel) kanalen for alle RX'er som NumPy-array, squeezet [num_rx, (num_tx,) N].

    leading_edge : hvis True forskydes hvert link, så den første gyldige sti
                   lander præcis ved sample LE_INDEX, og alle andre stier
                   forbliver uændret i forhold til den.
    """
    tau, alpha, valid = paths_to_tau_alpha(solve_paths(scene))
    h = sample_cir(tau, alpha, valid, NUM_SAMPLES, normalise, leading_edge, LE_INDEX)
    h = np.squeeze(np.swapaxes(h, 0, 1))                                # [rx, tx, N] som før
    if log_scale:
        return 20.0 * np.log10(np.abs(h) + 1e-12)                       # dB, reelt
    return h
