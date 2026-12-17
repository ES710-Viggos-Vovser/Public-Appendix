"""
Bench.py
========

Interface til Sionna ray-tracing simulatoren: klassen :class:`Baenkeren`
(``SionnaRoom`` er bevaret som alias, så gammel kode virker uændret).

Eksempel - som før (én TX)
--------------------------
>>> import numpy as np
>>> import Baenkeren.Bench as bn
>>>
>>> room = bn.Baenkeren()
>>> room.setup_room()                          # standard-RX'er
>>> room.set_pos(np.array([1.2, 4.0, 0.5]))    # flyt TX
>>> H = room.get_H_est()                       # (300, num_rx)

Eksempel - flere TX'ere på én gang
----------------------------------
>>> room.set_pos(room.sample_random_positions(50))   # (50, 3) -> 50 TX'ere i scenen
>>> cirs = room.get_cir()                            # liste med 50 arrays à (num_rx, 300)
>>> taps = room.get_tau_alpha()                      # liste med 50 x PathTaps(tau, alpha, valid)
>>> paths = room.get_paths()                         # Sionnas rå Paths-objekt

Funktionsoversigt
-----------------
Opsætning      : setup_room, set_pos, set_rx_positions, sample_random_pos(ition)s
Kanal (ny)     : get_cir, get_cir_noise, get_tau_alpha, get_paths
Kanal (gammel) : get_H_est, get_H_noise, get_los
"""

import numpy as np
import numpy.typing as npt

# Relative import: virker uanset hvor projektet køres fra, så længe Baenkeren
# importeres som pakke (fx ``import Baenkeren.Bench as bn``).
from .Scene import (  # noqa: F401  (flere af dem re-eksporteres bare som før)
    RX_POS,
    PathTaps,
    compute_h,
    init_scene,
    update_tx_pos,
    get_los,
    update_rx_pos,
    get_los_matrix,
    paths_to_tau_alpha,
    sample_cir,
    set_rx_positions,
    set_tx_positions,
    solve_paths,
)
from .Room_definition import (  # noqa: F401
    DEFAULT_ROOM,
    RoomDefinition,
    ROOM_POLYGON,
    X_MIN,
    X_MAX,
    Y_MIN,
    Y_MAX,
    Z_MAX,
    Z_MIN,
    is_inside_obstacles,
    is_inside_room,
    sample_valid_tx_position,
)


def _add_awgn(H, snr_db, random_phase):
    """Læg kompleks hvid støj (AWGN) svarende til ``snr_db`` oven i H (vilkårlig shape).
    Signaleffekt = gennemsnit af |H|^2. Evt. én tilfældig fase for hele H."""
    signal_power = np.mean(np.abs(H) ** 2)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = np.sqrt(noise_power / 2.0)       # real og imag får hver halvdelen
    noise = np.random.normal(0, noise_std, size=H.shape) + 1j * np.random.normal(0, noise_std, size=H.shape)
    H_noisy = H + noise
    if random_phase:
        H_noisy = H_noisy * np.exp(1j * np.random.uniform(0, 2 * np.pi))
    return H_noisy


class Baenkeren:
    """
    Interface til Sionna-simulatoren af rummet.

    Kald :meth:`setup_room` én gang. Derefter sætter :meth:`set_pos` én eller
    flere TX'ere, og kanalen hentes med fx :meth:`get_cir` (flere TX) eller
    :meth:`get_H_est` (som før).

    Retur-konvention
    ----------------
    * Nye funktioner (``get_cir``, ``get_cir_noise``, ``get_tau_alpha``) returnerer
      ALTID en liste med ét element pr. TX - også ved kun én TX.
    * Gamle funktioner (``get_H_est``, ``get_H_noise``, ``get_los``) returnerer som før
      ét array/tuple, hvis ``set_pos`` fik ÉN position ``[x, y, z]``, og en liste (én
      pr. TX), hvis den fik en ``(M, 3)``-liste/array.

    Attributes
    ----------
    scene : sionna.rt.Scene | None
        Den indlæste Sionna-scene. ``None`` indtil :meth:`setup_room` er kaldt.
    room_def : RoomDefinition
        Rummet (geometri, scene-fil, materialer ...) - se Room_definition.py.
    rx_pos : list | None
        Modtagernes positioner, som scenen blev sat op med.
    tx_pos : numpy.ndarray | None
        Senest satte TX-position(er): ``(3,)`` eller ``(M, 3)``.
    """

    # Antal tidssamples (taps) i kanalestimatet
    NUM_SAMPLES = 1026

    # Rummets grænser (for standardrummet) direkte tilgængelige på klassen
    X_MIN = X_MIN
    X_MAX = X_MAX
    Y_MIN = Y_MIN
    Y_MAX = Y_MAX
    Z_MAX = Z_MAX
    Z_MIN = Z_MIN
    Z_BOUNDS = (Z_MIN, Z_MAX)
    ROOM_POLYGON = ROOM_POLYGON

    def __init__(self, room: RoomDefinition = None):
        self.room_def = room or DEFAULT_ROOM
        self.scene = None
        self.rx_pos = None
        self.tx_pos = None
        self._multi_tx = False       # satte set_pos en (M,3)-liste? (styrer retur-type for gamle funktioner)
        self._paths = None           # cache: Sionna Paths for nuværende positioner
        self._tau_alpha = None       # cache: (tau, alpha, valid)

        # Grænser for det valgte rum (skygger klasse-attributterne ovenfor)
        self.X_MIN, self.Y_MIN, self.X_MAX, self.Y_MAX = self.room_def.bounds
        self.Z_MIN, self.Z_MAX = self.room_def.z_bounds
        self.Z_BOUNDS = (self.Z_MIN, self.Z_MAX)
        self.ROOM_POLYGON = self.room_def.polygon

    # ------------------------------------------------------------------
    # Opsætning
    # ------------------------------------------------------------------
    def setup_room(self, rx_pos=None):
        """
        Indlæs rummet og konfigurér transmitter og modtagere.

        Parameters
        ----------
        rx_pos : list[list[float]], optional
            Liste af [x, y, z]-positioner (meter), én modtager pr. position.
            Default er rummets standard-RX'er (``room_def.rx_positions``).
        """
        if rx_pos is None:
            rx_pos = [list(p) for p in self.room_def.rx_positions]
        self.rx_pos = rx_pos
        self.scene = init_scene(rx_pos=rx_pos, room=self.room_def)
        self.tx_pos = None
        self._multi_tx = False
        self._invalidate()

    @property
    def num_tx(self) -> int:
        self._require_setup()
        return len(self.scene.transmitters)

    @property
    def num_rx(self) -> int:
        self._require_setup()
        return len(self.scene.receivers)

    def is_pos_valid(self, pos: npt.NDArray):
        """Gyldig TX-position (inde i rummet, uden for forhindringer, med 5 cm margin)?
        ``bool`` for ``[x, y, z]``, boolsk array for en ``(M, 3)``-array."""
        return self.room_def.is_valid(pos, margin=0.05)

    # ------------------------------------------------------------------
    # Flyt transmitter(e) / modtagere
    # ------------------------------------------------------------------
    def set_pos(self, pos):
        """
        Flyt transmitteren - eller opret flere.

        Parameters
        ----------
        pos : array-like
            * ``[x, y, z]``      : én TX (som før).
            * ``(M, 3)``-liste/array : M TX'ere placeres i scenen samtidigt, så
              ét ray-tracing-kald dækker dem alle.

        Raises
        ------
        RuntimeError
            Hvis :meth:`setup_room` ikke er kaldt endnu.
        ValueError
            Hvis ``pos`` hverken er ``[x, y, z]`` eller en ``(M, 3)``-liste.
        """
        self._require_setup()

        arr = np.asarray(pos, dtype=float)
        if arr.size == 3:                              # ét punkt, også (1,3) / (3,1) som før
            arr, multi = arr.reshape(3), False
        elif arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= 1:
            multi = True
        else:
            raise ValueError(
                f"pos skal være [x, y, z] eller en (M, 3)-liste af positioner, "
                f"men fik shape {arr.shape}."
            )

        set_tx_positions(self.scene, arr)
        self.tx_pos = arr
        self._multi_tx = multi
        self._invalidate()

    def sample_random_pos(self):
        """Én tilfældig gyldig 3D-position (vægge + forhindringer). Sætter TX og returnerer ``(3,)``."""
        new_pos = self.room_def.sample_valid_positions(1)[0]
        self.set_pos(new_pos)
        return np.array(new_pos)

    def sample_random_positions(self, n):
        """``n`` tilfældige gyldige positioner. Sætter ``n`` TX'ere og returnerer ``(n, 3)``."""
        new_pos = self.room_def.sample_valid_positions(n)
        self.set_pos(new_pos)
        return new_pos

    def set_rx_positions(self, rx_pos):
        """Flyt alle modtagere til nye positioner i scenen (antallet følger ``rx_pos``)."""
        self._require_setup()
        set_rx_positions(self.scene, rx_pos)
        self.rx_pos = rx_pos
        self._invalidate()

    # ------------------------------------------------------------------
    # Paths og taps (nye funktioner - returnerer altid en liste pr. TX)
    # ------------------------------------------------------------------
    def get_paths(self, refresh=False):
        """
        Sionnas rå ``Paths``-objekt for de nuværende TX/RX-positioner
        (shape ``[num_rx, num_tx, P]``). Genbruges af de andre kanal-funktioner,
        så ray-tracing kun køres én gang pr. positionssæt.

        ``refresh=True`` tvinger en ny beregning (relevant hvis du selv har
        ændret ``self.scene`` uden om denne klasse).
        """
        self._require_setup()
        if refresh or self._paths is None:
            self._paths = solve_paths(self.scene)
            self._tau_alpha = None
        return self._paths

    def get_cir(self, n_samples=300, normalise=True):
        """
        Samplet kanal (CIR) for hver TX.

        Parameters
        ----------
        n_samples : int
            Antal tap-samples (gitter: 998.4 MHz). Default 300.
        normalise : bool
            Energi 1 pr. TX-RX-link.

        Returns
        -------
        list[numpy.ndarray]
            Én kompleks matrix ``(num_rx, n_samples)`` pr. TX, i samme
            rækkefølge som positionerne i :meth:`set_pos`.
        """
        tau, alpha, valid = self._get_tau_alpha()
        h = sample_cir(tau, alpha, valid, n_samples=n_samples, normalise=normalise)
        return [h[i] for i in range(h.shape[0])]

    def get_cir_noise(self, snr_db=20.0, normalise=True, random_phase=True, n_samples=300):
        """Som :meth:`get_cir`, men med AWGN (SNR i dB) og evt. tilfældig fase pr. TX."""
        return [_add_awgn(c, snr_db, random_phase)
                for c in self.get_cir(n_samples=n_samples, normalise=normalise)]

    def get_tau_alpha(self):
        """
        Kanalen som sti-forsinkelser og -gevinster (kontinuert tid, ikke samplet).

        Returns
        -------
        list[PathTaps]
            Én ``PathTaps(tau, alpha, valid)`` pr. TX. Hvert felt er ``(num_rx, P)``;
            ``tau`` i sekunder (sorteret, NaN hvor ``valid`` er False), ``alpha``
            kompleks (0 hvor ``valid`` er False). P er ens på tværs af TX'ere, så
            resultatet kan stakkes med ``np.stack``.
        """
        tau, alpha, valid = self._get_tau_alpha()
        return [PathTaps(tau[i].copy(), alpha[i].copy(), valid[i].copy()) for i in range(tau.shape[0])]

    # ------------------------------------------------------------------
    # Line of sight
    # ------------------------------------------------------------------
    def get_los(self):
        """Tuple af True/False pr. RX (True = line of sight til TX). Har ``set_pos``
        fået en ``(M, 3)``-liste, returneres en liste af tuples (én pr. TX)."""
        self._require_setup()
        rows = [tuple(bool(x) for x in row) for row in get_los_matrix(self.scene)]
        return rows if self._multi_tx else rows[0]

    # ------------------------------------------------------------------
    # Gamle kanalfunktioner (uændret output for én TX)
    # ------------------------------------------------------------------
    def get_H_est(self, crop=True, normalise=True, n_crop=300):
        """
        Kanalestimatet til alle modtagere for transmitterens nuværende position.

        Parameters
        ----------
        crop : bool, optional
            Om kun de første ``n_crop`` samples skal returneres (default ``True``).
        normalise : bool, optional
            Om tap-værdierne skal normaliseres (default ``True``).
        n_crop : int, optional
            Antal samples der beholdes, når ``crop=True`` (default 300).

        Returns
        -------
        numpy.ndarray | list[numpy.ndarray]
            Kompleks matrix ``(n_crop, num_rx)`` (``(1026, num_rx)`` hvis ``crop=False``);
            hver kolonne er kanalen til én modtager. Ved ``(M, 3)``-positioner: liste med
            M sådanne matricer. (Vil du have ``(num_rx, N)``, så brug :meth:`get_cir`.)
        """
        n = n_crop if crop else self.NUM_SAMPLES
        H = [c.T for c in self.get_cir(n_samples=n, normalise=normalise)]
        return H if self._multi_tx else H[0]

    def get_H_noise(self, snr_db=20.0, normalise=True, random_phase: bool = True):
        """
        :meth:`get_H_est` med kompleks hvid støj (AWGN) svarende til et givet SNR i dB.

        Parameters
        ----------
        snr_db : float, optional
            Signal-to-Noise Ratio i dB (default 20.0).
        normalise : bool, optional
            Om tap-værdierne skal normaliseres (default ``True``).
        random_phase : bool, optional
            Tilfældig initial fase (True) eller start ved 0 (False) (default ``True``).

        Returns
        -------
        numpy.ndarray | list[numpy.ndarray]
            Samme shape som :meth:`get_H_est`.
        """
        H = self.get_H_est(normalise=normalise)
        if self._multi_tx:
            return [_add_awgn(h, snr_db, random_phase) for h in H]
        return _add_awgn(H, snr_db, random_phase)

    # ------------------------------------------------------------------
    # Hjælpefunktioner
    # ------------------------------------------------------------------
    def _get_tau_alpha(self):
        """(tau, alpha, valid) med shape [num_tx, num_rx, P] - cachet."""
        paths = self.get_paths()
        if self._tau_alpha is None:
            self._tau_alpha = paths_to_tau_alpha(paths)
        return self._tau_alpha

    def _invalidate(self):
        """Positionerne er ændret - gamle paths er ikke længere gyldige."""
        self._paths = None
        self._tau_alpha = None

    def _require_setup(self):
        """Kast en fejl hvis scenen ikke er sat op endnu."""
        if self.scene is None:
            raise RuntimeError("Scenen er ikke sat op. Kald setup_room() først.")


# Bagudkompatibelt navn
SionnaRoom = Baenkeren
