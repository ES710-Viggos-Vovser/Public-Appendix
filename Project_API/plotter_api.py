import json
import socket

import numpy as np


# Largest payload that fits in one IPv4 UDP datagram.
MAX_UDP_PAYLOAD = 65507


def _send(payload: dict, ip: str, port: int) -> int:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_UDP_PAYLOAD:
        raise ValueError(
            f"Packet is {len(data)} bytes; max is {MAX_UDP_PAYLOAD}. "
            "Send fewer samples or use magnitude=True."
        )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        return sock.sendto(data, (ip, port))


def send_xyz(
    xyz: np.ndarray,
    label: str,
    ip: str,
    port: int,
) -> int:
    """
    Send an XYZ position to the 3D Plotter using UDP.

    The position is serialized as a JSON payload and sent as a
    single UDP datagram to the specified server IP and input port.

    Parameters
    ----------
    xyz : np.ndarray
        Object position as a 3-element array [x, y, z].
        Coordinates are expressed in meters.

    label : str
        Object name used to identify the object in the 3D Plotter.
        Objects with the same name on different input ports are
        treated as separate objects.

    ip : str
        IP address of the 3D Plotter server on the LAN.
        Example: "192.168.1.100"

    port : int
        UDP input port on the server.
        Valid ports: 8001, 8002, 8003, 8004, 8005.

        Each port has its own color and object namespace.

    Returns
    -------
    int
        Number of bytes sent in the UDP datagram.

    Raises
    ------
    ValueError
        If xyz cannot be reshaped into three coordinates.

    OSError
        If the UDP socket encounters a local network error.

    Notes
    -----
    - UDP is connectionless; no handshake is required.
    - No response or acknowledgment is expected from the server.
    - Packet delivery and ordering are not guaranteed.
    - The server validates coordinates against the room boundaries.
    - Invalid positions are discarded by the server.

    Example
    -------
    >>> position = np.array([2.5, 1.8, 1.2])
    >>> send_xyz(position, "Robot_1", "192.168.1.100", 8001)
    """

    xyz = np.asarray(xyz, dtype=float).reshape(3)

    payload = {
        "name": str(label),
        "x": float(xyz[0]),
        "y": float(xyz[1]),
        "z": float(xyz[2]),
    }

    return _send(payload, ip, port)


def send_cir(
    cir: np.ndarray,
    label: str,
    ip: str,
    port: int,
    magnitude: bool = True,
    precision: int = 5,
) -> int:
    """
    Send a CIR to the 3D Plotter using UDP.

    The CIR is attached to the object with the same ``label`` on the same
    ``port``, so the dashboard can show it in one of its CIR windows. An
    object may receive a CIR before or after its first position.

    Parameters
    ----------
    cir : np.ndarray
        Real or complex array with one row per measurement and one column
        per sample, e.g. shape (3, 300).

        A 1-D array is sent as a single measurement. If the array has more
        rows than columns it is transposed, so ``(300, 3)`` (as returned by
        ``SionnaRoom.get_H_est``) and ``(3, 300)`` (as returned by
        ``get_cir``) both work.

    label : str
        Object name, same as used with :func:`send_xyz`.

    ip : str
        IP address of the 3D Plotter server on the LAN.

    port : int
        UDP input port on the server (8001-8005).

    magnitude : bool, optional
        True (default): send |h| only — smallest packet.
        False: send complex samples as [re, im] pairs.

    precision : int, optional
        Significant digits per value (default 5). Lower means smaller packets.

    Returns
    -------
    int
        Number of bytes sent in the UDP datagram.

    Raises
    ------
    ValueError
        If the array is empty, has more than 2 dimensions, or the packet
        does not fit in one UDP datagram.

    OSError
        If the UDP socket encounters a local network error.

    Notes
    -----
    - NaN/Inf are sent as 0.
    - The server accepts up to 8 measurements of up to 2048 samples.
    - 3 x 300 magnitudes is roughly 6-8 kB; complex roughly twice that.

    Example
    -------
    >>> h = get_cir(align=True)                       # (3, 300) complex
    >>> send_cir(h, "Measured", "192.168.1.100", 8001)
    """

    h = np.asarray(cir)
    if h.ndim == 1:
        h = h[None, :]
    if h.ndim != 2 or h.size == 0:
        raise ValueError(f"cir must be 1-D or 2-D and non-empty, got shape {h.shape}")
    if h.shape[0] > h.shape[1]:
        h = h.T

    h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
    fmt = f"{{:.{int(precision)}g}}"

    def num(v) -> float:
        return float(fmt.format(float(v)))

    if magnitude or not np.iscomplexobj(h):
        values = np.abs(h) if magnitude else h.real
        rows = [[num(v) for v in row] for row in values]
    else:
        rows = [[[num(v.real), num(v.imag)] for v in row] for row in h]

    payload = {
        "type": "cir",
        "name": str(label),
        "cir": rows,
    }

    return _send(payload, ip, port)


if __name__ == "__main__":
    import time

    IP = "100.66.245.3"
    PORT = 8003

    def fake_cir(t: float) -> np.ndarray:
        """3 x 300 complex CIR with a moving first path, for testing."""
        n = np.arange(300)
        rows = []
        for k, delay in enumerate((40, 52, 61)):
            d = delay + 5 * np.sin(t + k)
            env = np.where(n >= d, np.exp(-(n - d) / 18.0), 0.0)
            rows.append(env * np.exp(1j * n / 3.0) * (1.0 - 0.25 * k))
        return np.array(rows) + 0.01 * (np.random.randn(3, 300) + 1j * np.random.randn(3, 300))

    i = 0.0
    k = 0
    while True:
        time.sleep(0.02)
        i += 0.3
        k += 1

        x = 2 + np.cos(i / (np.pi * 2))
        y = 2 + np.sin(i / (np.pi * 2))
        z = 1.5 + 0.3 * np.sin(10 * i / (np.pi * 2))
        send_xyz(np.array([x, y, z]), "Snyder", IP, PORT)

        if k % 10 == 0:                       # CIR at ~5 Hz
            send_cir(fake_cir(i / 5), "Snyder", IP, PORT)