# Testbench Interface

This repository contains the interface for the project's testbench.

The interface is intended to be included in the main project repository as a Git submodule.

## SETUP

Run the following commands from the root directory of the main project repository create a empty `/venv` for the project if it doesnt exist

### 1. Add the submodule

Go to the project folder you are working in and run this line to 

```bash
git submodule add git@github-baenkeren:ES710-Viggos-Vovser/Baenkeren.git
```

This adds the interface repository to the main project and creates or updates the `.gitmodules` file.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Afterwards remember to commit that you actually want to use this submodule

The main repository stores a reference to a specific commit of the interface repository.


## Cloning a repository that uses this submodule

When cloning the a main project for the first time, include its submodules:

```bash
git clone --recurse-submodules <MAIN_REPOSITORY_URL>
```

**If the main repository has already been cloned without its submodules, run:**

```bash
git submodule update --init --recursive
```


## Usage
```python
import Baenkeren.Bench as bn
```
Interface-klassen hedder `Baenkeren` (`SionnaRoom` virker stadig som alias).

### Én TX (som før)

```python
import numpy as np
import Baenkeren.Bench as bn

room = bn.Baenkeren()
room.setup_room()                          # standard-RX'er (se Room_definition.py)
room.set_pos(np.array([1.2, 4.0, 0.5]))    # flyt TX
H = room.get_H_est()                       # shape: (300, num_rx)
Hn = room.get_H_noise(snr_db=15)           # samme, med AWGN
```

### Flere TX'ere på én gang

Giv `set_pos` en liste af positioner `(M, 3)`. Der oprettes M transmittere i Sionna-scenen, og
ét ray-tracing-kald dækker dem alle.

```python
pos = room.sample_random_positions(50)     # (50, 3), gyldige og sat som TX'ere
# eller: room.set_pos(my_positions)        # (M, 3)

cirs  = room.get_cir()          # liste med M arrays, hver (num_rx, 300), komplekse
taps  = room.get_tau_alpha()    # liste med M x PathTaps(tau, alpha, valid), hver (num_rx, P)
paths = room.get_paths()        # Sionnas rå Paths-objekt
los   = room.get_los()          # liste med M tuples (bool pr. RX)
```

| Funktion | Returnerer |
|---|---|
| `get_cir(n_samples=300, normalise=True)` | `list[(num_rx, n_samples)]` samplet kanal (UWB-puls) |
| `get_cir_noise(snr_db, normalise, random_phase, n_samples)` | som `get_cir` + AWGN |
| `get_tau_alpha()` | `list[PathTaps]`: `tau` [s] (sorteret, NaN hvor ugyldig), `alpha` (komplekst, 0 hvor ugyldig), `valid` |
| `get_paths(refresh=False)` | Sionna `Paths` (`[num_rx, num_tx, P]`), cachet indtil positioner ændres |
| `get_H_est`, `get_H_noise`, `get_los` | som før. Én position -> ét array/tuple, `(M,3)` -> liste |

* Nye funktioner returnerer **altid en liste** (også ved én TX). De gamle returnerer som før ét
  array, hvis `set_pos` fik `[x, y, z]`, og en liste hvis den fik `(M, 3)`.
* `get_H_est` har tid langs rækkerne `(N, num_rx)` som hidtil; `get_cir` har `(num_rx, N)`.
* Ray-tracing køres kun én gang pr. positionssæt, så `get_cir()` + `get_tau_alpha()` + `get_paths()` deler beregningen.
* **Obs:** Diffuse/refraktions-/diffraktionsstier er Monte Carlo. Et TX's CIR i en batch er derfor
  *ikke* bit-identisk med dets CIR alene (forskellen er af samme størrelse som at skifte seed).
  LOS + spekulære stier er identiske.

## Rummet (`Room_definition.py`)

Alt rum-specifikt er samlet i `Room_definition.py` som en `RoomDefinition`: scene-fil, polygon,
forhindringer, standard-RX'er, frekvens og materialer. Ret `ROOM_EXTENDED` for at ændre rummet,
eller brug et helt andet:

```python
import dataclasses
from Baenkeren.Room_definition import ROOM_EXTENDED

mit_rum = dataclasses.replace(ROOM_EXTENDED, rx_positions=((0, 0, 2.2), (5, 1, 2.0)))
room = bn.Baenkeren(room=mit_rum)
room.setup_room()
```

# Current setup
<img width="706" height="503" alt="billede" src="https://github.com/user-attachments/assets/b5eb40cf-a8f7-4185-8822-35ab825db02b" />


## Use validation points

```python
import json
filename = "validation_points.json"
with open(filename, "r") as f:
    validation_points = json.load(f)
```
Usage format:

```python
validation_points[x]["goal"] 
```

or 
```python
validation_points[x]["init_pos"]
```