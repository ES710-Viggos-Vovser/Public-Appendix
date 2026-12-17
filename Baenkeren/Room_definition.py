"""
Room_definition.py
==================

ALT rum-specifikt ligger i denne fil: scene-fil, geometri (polygon + forhindringer),
standard-RX'er, frekvens og materialer. Resten af koden (Scene.py / Bench.py) er
generisk og kender ikke noget til selve rummet.

Skal du ændre rummet, er det kun afsnit 2 herunder (``ROOM_EXTENDED``) du skal
rette i. Skal du bruge et helt andet rum, så lav en ny ``RoomDefinition`` og giv
den til ``Baenkeren(room=...)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

BASE_DIR = Path(__file__).resolve().parent


# ======================================================================
# 1. Hjælpere og logik (behøver du normalt ikke at røre)
# ======================================================================
def make_box_from_corner(x_start, y_start, z_start, dx, dy, dz, name=None):
    """Lav en akse-parallel boks ud fra et hjørne og udstrækninger (dx, dy, dz)."""
    return {
        "name": name,
        "x_min": min(x_start, x_start + dx), "x_max": max(x_start, x_start + dx),
        "y_min": min(y_start, y_start + dy), "y_max": max(y_start, y_start + dy),
        "z_min": min(z_start, z_start + dz), "z_max": max(z_start, z_start + dz),
    }


@dataclass(frozen=True, eq=False)
class RoomDefinition:
    """Samler alt der beskriver ét rum. Se ``ROOM_EXTENDED`` for et eksempel."""

    name: str
    scene_file: Path            # Sionna/Mitsuba XML
    vertices: tuple             # 2D-polygon (x, y) for gulvplanen
    z_bounds: tuple             # (z_min, z_max)
    obstacles: tuple            # bokse fra make_box_from_corner
    rx_positions: tuple         # standard-RX'er [(x, y, z), ...]
    default_tx_position: tuple  # start-TX [x, y, z]
    frequency: float            # Hz
    material_scattering: dict   # {sionna-materialenavn: scattering coefficient}

    # ---- geometri ----------------------------------------------------
    @cached_property
    def polygon(self) -> Polygon:
        return Polygon(self.vertices)

    @property
    def bounds(self):
        """(x_min, y_min, x_max, y_max) for polygonen."""
        return self.polygon.bounds

    # ---- punkt-tjek (alle accepterer [x,y,z] eller en (M,3)-array) ----
    def is_inside_room(self, points):
        """Boolsk array (M,): inde i polygonen og inden for z-grænserne."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        in_xy = contains_xy(self.polygon, p[:, 0], p[:, 1])
        in_z = (p[:, 2] >= self.z_bounds[0]) & (p[:, 2] <= self.z_bounds[1])
        return in_xy & in_z

    def is_inside_obstacles(self, points, margin=0.05):
        """True hvis punktet ligger i en forhindring (inkl. margin).
        bool for ét punkt [x,y,z], boolsk array (M,) for en (M,3)-array."""
        p = np.asarray(points, dtype=float)
        single = p.ndim == 1
        p = np.atleast_2d(p)
        hit = np.zeros(len(p), dtype=bool)
        for b in self.obstacles:
            hit |= ((b["x_min"] - margin <= p[:, 0]) & (p[:, 0] <= b["x_max"] + margin) &
                    (b["y_min"] - margin <= p[:, 1]) & (p[:, 1] <= b["y_max"] + margin) &
                    (b["z_min"] - margin <= p[:, 2]) & (p[:, 2] <= b["z_max"] + margin))
        return bool(hit[0]) if single else hit

    def is_valid(self, points, margin=0.05):
        """Gyldig TX-position: inde i rummet og ikke i en forhindring."""
        single = np.asarray(points).ndim == 1
        ok = self.is_inside_room(points) & ~np.atleast_1d(self.is_inside_obstacles(points, margin))
        return bool(ok[0]) if single else ok

    def sample_valid_positions(self, n=1, margin=0.05):
        """``n`` tilfældige gyldige positioner som (n, 3)-array (rejection sampling)."""
        x_min, y_min, x_max, y_max = self.bounds
        z_min, z_max = self.z_bounds
        out = np.empty((0, 3))
        while len(out) < n:
            m = max(64, 3 * (n - len(out)))
            cand = np.column_stack([np.random.uniform(x_min, x_max, m),
                                    np.random.uniform(y_min, y_max, m),
                                    np.random.uniform(z_min, z_max, m)])
            out = np.vstack([out, cand[self.is_valid(cand, margin)]])
        return out[:n]


# ======================================================================
# 2. RUMMET - ret her
# ======================================================================
# Format: make_box_from_corner(x_start, y_start, z_start, dx, dy, dz, name)
_OBSTACLES = (
    # Bordplader (z 0.85-0.90 m)
    make_box_from_corner(2.46, 1.35, 0.85, 1.30, 0.80, 0.05, "Table1 top"),
    make_box_from_corner(1.06, 1.35, 0.85, 1.30, 0.80, 0.05, "Table2 top"),
    make_box_from_corner(2.46, 2.15, 0.85, 1.30, 0.80, 0.05, "Table3 top"),
    make_box_from_corner(1.06, 2.15, 0.85, 1.30, 0.80, 0.05, "Table4 top"),
    make_box_from_corner(3.77, 1.52, 0.85, 0.80, 1.30, 0.05, "Table5 top"),
    # Bordben / piedestaler (z 0.00-0.85 m)
    make_box_from_corner(2.96, 1.60, 0.00, 0.30, 0.30, 0.85, "Table1 leg"),
    make_box_from_corner(1.56, 1.60, 0.00, 0.30, 0.30, 0.85, "Table2 leg"),
    make_box_from_corner(2.96, 2.40, 0.00, 0.30, 0.30, 0.85, "Table3 leg"),
    make_box_from_corner(1.56, 2.40, 0.00, 0.30, 0.30, 0.85, "Table4 leg"),
    make_box_from_corner(4.02, 2.02, 0.00, 0.30, 0.30, 0.85, "Table5 leg"),
    # Reol
    make_box_from_corner(5.26, 1.869, 0.00, 0.40, 2.30, 2.10, "Shelf"),
    # Bordskillevæg
    make_box_from_corner(2.37, 1.40, 0.00, 0.10, 1.50, 1.27, "Divider 1"),
)

ROOM_EXTENDED = RoomDefinition(
    name="Room_extended",
    scene_file=BASE_DIR / "Room_extended" / "Room_extended.xml",
    vertices=(
        (0.0, 0.0), (5.685, 0.0), (5.685, 0.21), (5.835, 0.21), (5.835, 0.0),
        (9.035, 0.0), (9.035, -13.48), (11.735, -13.48), (11.735, -8.565),
        (11.955, -8.565), (11.955, -5.995), (11.735, -5.995), (11.735, 1.69),
        (11.955, 1.69), (11.955, 4.26), (9.035, 4.26), (9.035, 1.35),
        (5.835, 1.35), (5.835, 1.14), (5.685, 1.14), (5.685, 4.221),
        (-0.212, 4.221), (-0.212, 1.636), (0.0, 1.636),
    ),
    z_bounds=(0.0, 2.75),
    obstacles=_OBSTACLES,
    # [x, y, z] - ét par pr. modtager (antal RX = antal rækker her)
    rx_positions=((0.01, 0.01, 2.2), (0.3, 4.2, 2.12), (5.3, 1.6, 2.08), (3.06, 2.93, 2.37)),
    default_tx_position=(1.2, 4.0, 0.5),
    frequency=6.4e9,
    material_scattering={
        "itu_ceiling_board": 0.1,
        "itu_metal": 0.0,
        "itu_wood": 0.1,
        "itu_glass": 0.03,
        "itu_brick": 0.3,
        "itu_concrete": 0.2,
    },
)

# Det rum Baenkeren() bruger, hvis man ikke angiver et andet
DEFAULT_ROOM = ROOM_EXTENDED


# ======================================================================
# 3. Bagudkompatible modul-niveau navne (som før)
# ======================================================================
ROOM_VERTICES = list(DEFAULT_ROOM.vertices)
ROOM_POLYGON = DEFAULT_ROOM.polygon
X_MIN, Y_MIN, X_MAX, Y_MAX = DEFAULT_ROOM.bounds
Z_MIN, Z_MAX = DEFAULT_ROOM.z_bounds
TABLE_OBSTACLES = list(DEFAULT_ROOM.obstacles)
RX_POS = [list(p) for p in DEFAULT_ROOM.rx_positions]


def is_inside_obstacles(pos, margin=0.05):
    """Se ``RoomDefinition.is_inside_obstacles`` (bruger DEFAULT_ROOM)."""
    return DEFAULT_ROOM.is_inside_obstacles(pos, margin)


def is_inside_room(points):
    """Se ``RoomDefinition.is_inside_room`` (bruger DEFAULT_ROOM)."""
    return DEFAULT_ROOM.is_inside_room(points)


def sample_valid_tx_position():
    """Én tilfældig gyldig TX-position som liste [x, y, z]."""
    return DEFAULT_ROOM.sample_valid_positions(1)[0].tolist()
