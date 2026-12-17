"""
Lille API til live CIR'er og trilateration fra MQTT.

Brug:
    from cir_api import get_cir, get_trilat

    h = get_cir()        # np.ndarray, shape (len(SENSORS), N_SAMPLES), complex64
    xyz = get_trilat()   # np.ndarray, shape (3,), float64 -> [x, y, z]

Alle indstillinger står nedenfor i denne fil.

MQTT kører i en baggrundstråd (startes automatisk ved første kald) og gemmer kun den
nyeste måling pr. anker. Selve beregningen sker først, når du kalder get_cir().

Hver række er forskudt, så FP-indekset ligger ved den målte TOF:
    h[a, i] svarer til tidspunktet i / fs, og FP ligger ved tof_ns * 1e-9 * fs.
Forskydningen kan være en brøkdel af et sample og laves derfor i frekvensdomænet.
Samples uden for 0..N_SAMPLES-1 klippes væk, og tomme pladser sættes til 0.

MQTT-format:
    sensor/<id>/cir               : rå numpy-array (complex64) eller np.save-format
    sensor/<id>/tof               : TOF i ns, tekst
    sensor/<id>/fp_index          : FP index i samples, relativt til den publicerede CIR, tekst
    computed/trilat/position      : json med "x" "y" "z"
TOF og FP index skal publiceres FØR den CIR, de hører til. Med align=True springes en
CIR uden både TOF og FP index over, og anker-rækken beholder sin forrige måling.
Med align=False bruges CIR'en rå (uden forskydning).
"""
import io
import json
import threading
import time

import numpy as np

# ---------- indstillinger ----------
MQTT_HOST = "100.74.194.106"
MQTT_PORT = 1883
MQTT_USER = "admin"
MQTT_PASS = "admin"
SENSORS = (1, 2, 3, 4)        # sensor-id'er; position i listen = række i (n_sensors, N)
LIVE_FS = 998.4e6             # Hz
N_SAMPLES = 300               # antal samples pr. række i det returnerede array
MAX_AGE_S = 5.0               # målinger ældre end dette bruges ikke (række = 0 / trilat = NaN)
RAW_DTYPE = "complex64"       # bruges kun til rå bytes, np.save genkendes automatisk
TOPIC_TRILAT = "computed/trilat/position"

__all__ = ["get_cir", "get_trilat"]

# ---------- intern tilstand ----------
_lock = threading.Lock()
_start_lock = threading.Lock()
_client = None
_row_of = {sid: i for i, sid in enumerate(SENSORS)}
_pending = {sid: {"tof": None, "fp": None} for sid in SENSORS}   # TOF/FP til næste CIR
_latest = {}           # række -> dict(cir, tof, fp, t)   (seneste CIR uanset TOF/FP)
_latest_aligned = {}   # række -> dict(cir, tof, fp, t)   (seneste CIR med både TOF og FP)
_trilat = None         # (np.array([x, y, z]), t)


# ---------- MQTT ----------
def _parse_cir(payload: bytes) -> np.ndarray:
    if payload[:6] == b"\x93NUMPY":
        arr = np.load(io.BytesIO(payload), allow_pickle=False)
    else:
        arr = np.frombuffer(payload, dtype=RAW_DTYPE)
    return np.asarray(arr).ravel().astype(np.complex128)


def _on_connect(client, userdata, flags, rc, *args):
    client.subscribe([("sensor/+/cir", 0), ("sensor/+/tof", 0),
                      ("sensor/+/fp_index", 0), (TOPIC_TRILAT, 0)])


def _on_message(client, userdata, msg):
    try:
        now = time.time()
        if msg.topic == TOPIC_TRILAT:
            d = json.loads(msg.payload.decode())
            xyz = np.array([d["x"], d["y"], d["z"]], dtype=float)
            with _lock:
                global _trilat
                _trilat = (xyz, now)
            return

        parts = msg.topic.split("/")
        if len(parts) != 3 or parts[0] != "sensor":
            return
        sid, kind = int(parts[1]), parts[2]
        if sid not in _row_of:
            return

        if kind == "tof":
            with _lock:
                _pending[sid]["tof"] = float(msg.payload.decode())
        elif kind == "fp_index":
            with _lock:
                _pending[sid]["fp"] = float(msg.payload.decode())
        elif kind == "cir":
            cir = _parse_cir(msg.payload)
            row = _row_of[sid]
            with _lock:
                p = _pending[sid]
                entry = {"cir": cir,
                         "tof": np.nan if p["tof"] is None else p["tof"],
                         "fp": np.nan if p["fp"] is None else p["fp"],
                         "t": now}
                p["tof"] = p["fp"] = None     # hører kun til denne CIR
                _latest[row] = entry
                if np.isfinite(entry["tof"]) and np.isfinite(entry["fp"]):
                    _latest_aligned[row] = entry
    except Exception:
        pass  # ugyldige beskeder ignoreres


def _start():
    """Starter MQTT-tråden første gang den behøves."""
    global _client
    with _start_lock:
        if _client is not None:
            return
        import paho.mqtt.client as mqtt
        try:  # paho-mqtt >= 2.0
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except AttributeError:  # paho-mqtt 1.x
            c = mqtt.Client()
        c.username_pw_set(MQTT_USER, MQTT_PASS)
        c.on_connect = _on_connect
        c.on_message = _on_message
        c.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
        c.loop_start()  # baggrundstråd, genopretter selv forbindelsen
        _client = c


# ---------- beregning ----------
def _shift(x: np.ndarray, shift: float, n_out: int) -> np.ndarray:
    """Forskyd x med 'shift' samples (kan være brøkdel) og returnér samples 0..n_out-1."""
    L = len(x)
    pre = int(np.ceil(max(0.0, -shift))) + 8
    M = pre + max(L + int(np.ceil(max(0.0, shift))), n_out) + 8
    buf = np.zeros(M, dtype=np.complex128)
    buf[pre:pre + L] = x
    spec = np.fft.fft(buf) * np.exp(-2j * np.pi * np.fft.fftfreq(M) * shift)
    return np.fft.ifft(spec)[pre:pre + n_out]


def _crop(x: np.ndarray, n_out: int) -> np.ndarray:
    out = np.zeros(n_out, dtype=np.complex128)
    m = min(len(x), n_out)
    out[:m] = x[:m]
    return out


def _build_cir(align: bool):
    now = time.time()
    with _lock:
        src = dict(_latest_aligned if align else _latest)
    h = np.zeros((len(SENSORS), N_SAMPLES), dtype=np.complex64)
    n_ok = 0
    for row, e in src.items():
        if now - e["t"] > MAX_AGE_S:
            continue
        if align:
            s = e["tof"] * 1e-9 * LIVE_FS - e["fp"] - 2 ##Done for manual further alignment 
            h[row] = _shift(e["cir"], s, N_SAMPLES)
        else:
            h[row] = _crop(e["cir"], N_SAMPLES)
        n_ok += 1
    return h, n_ok


# ---------- API ----------
def get_cir(align: bool = True, wait: float = 2.0) -> np.ndarray:
    """
    Returnerer (len(SENSORS), N_SAMPLES) complex64-array med nyeste CIR pr. anker.

    align : True  -> hver række forskydes så FP ligger ved TOF (se modul-docstring)
            False -> rå CIR'er uden forskydning
    wait  : max antal sekunder der ventes på at ALLE ankre har en frisk måling
            (0 = vent ikke). Ankre uden frisk måling står som nuller.
    """
    _start()
    deadline = time.time() + wait
    while True:
        h, n_ok = _build_cir(align)
        if n_ok == len(SENSORS) or time.time() >= deadline:
            return h
        time.sleep(0.02)


def get_trilat(wait: float = 2.0) -> np.ndarray:
    """
    Returnerer np.array([x, y, z]) fra computed/trilat/position.
    Giver [nan, nan, nan] hvis der ikke er en måling yngre end MAX_AGE_S.

    wait : max antal sekunder der ventes på en frisk position (0 = vent ikke).
    """
    _start()
    deadline = time.time() + wait
    while True:
        with _lock:
            cur = _trilat
        if cur is not None and time.time() - cur[1] <= MAX_AGE_S:
            return cur[0].copy()
        if time.time() >= deadline:
            return np.full(3, np.nan)
        time.sleep(0.02)


if __name__ == "__main__":
    # hurtig test: python cir_api.py
    while True:
        h = get_cir()
        print("CIR", h.shape, "peak:", np.abs(h).argmax(axis=1), "| xyz:", get_trilat())
        time.sleep(0.5)
