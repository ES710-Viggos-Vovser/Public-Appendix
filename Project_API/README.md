# Project_API

Lille Python-API til live CIR'er og trilateration fra MQTT. Hele API'et ligger i én fil, `cir_api.py`, og alle indstillinger står øverst i den fil.

```python
from cir_api import get_cir, get_trilat

h = get_cir()        # np.ndarray, shape (4, 300), complex64
xyz = get_trilat()   # np.ndarray, shape (3,), [x, y, z]
```

## Indhold

- [API](#api)
- [Krav](#krav)
- [Indstillinger](#indstillinger)
- [MQTT-format](#mqtt-format)
- [Brug som submodule](#brug-som-submodule)
- [Deploy key på Spark](#deploy-key-på-spark)

## API

### `get_cir(align=True, wait=2.0) -> np.ndarray`

Returnerer et `(len(SENSORS), N_SAMPLES)` `complex64`-array med den nyeste CIR pr. anker. Rækkefølgen følger `SENSORS`.

| Parameter | Betydning |
|-----------|-----------|
| `align`   | `True`: hver række forskydes, så FP ligger ved den målte TOF. `False`: rå CIR'er uden forskydning. |
| `wait`    | Max antal sekunder der ventes på, at alle ankre har en frisk måling. `0` venter ikke. |

Med `align=True` er `h[a, i]` værdien til tiden `i / fs`, og FP ligger ved `tof_ns * 1e-9 * fs`. Forskydningen kan være en brøkdel af et sample og udføres i frekvensdomænet. Samples uden for `0..N_SAMPLES-1` klippes væk, og tomme pladser er `0`. Ankre uden en måling yngre end `MAX_AGE_S` står som en række nuller.

### `get_trilat(wait=2.0) -> np.ndarray`

Returnerer `np.array([x, y, z])` fra den nyeste position på `computed/trilat/position`. Hvis der ikke er en position yngre end `MAX_AGE_S`, returneres `[nan, nan, nan]`.

### Om kald og ventetid

- MQTT kører i en baggrundstråd, som starter automatisk ved det første kald.
- Der gemmes kun den nyeste måling pr. anker. Beregningen sker først, når du kalder `get_cir()`.
- Hvis et anker er dødt, blokerer hvert kald op til `wait` sekunder. Brug `wait=0` i en løkke.

## Krav

```bash
pip install numpy paho-mqtt
```

## Indstillinger

Alle indstillinger står øverst i `cir_api.py`:

| Navn          | Standard           | Betydning |
|---------------|--------------------|-----------|
| `MQTT_HOST`   | `100.74.194.106`   | Broker |
| `MQTT_PORT`   | `1883`             | Broker-port |
| `MQTT_USER` / `MQTT_PASS` | `admin` / `admin` | Login |
| `SENSORS`     | `(1, 2, 3, 4)`     | Sensor-id'er. Position i listen = række i arrayet |
| `LIVE_FS`     | `998.4e6`          | Samplefrekvens i Hz |
| `N_SAMPLES`   | `300`              | Antal samples pr. række i det returnerede array |
| `MAX_AGE_S`   | `5.0`              | Målinger ældre end dette bruges ikke |
| `RAW_DTYPE`   | `complex64`        | Dtype for rå bytes (np.save-format genkendes automatisk) |

Hvis TOF svarer til flere end `N_SAMPLES` samples, ligger FP uden for arrayet. Sæt i så fald `N_SAMPLES` op.

## MQTT-format

| Topic | Indhold |
|-------|---------|
| `sensor/<id>/cir` | Rå numpy-array (`complex64`) eller np.save-format |
| `sensor/<id>/tof` | TOF i ns, tekst |
| `sensor/<id>/fp_index` | FP index i samples, relativt til den publicerede CIR, tekst |
| `computed/trilat/position` | JSON med `"x"`, `"y"`, `"z"` |

TOF og FP index skal publiceres **før** den CIR, de hører til. Med `align=True` springes en CIR uden både TOF og FP index over, og anker-rækken beholder sin forrige måling.

## Brug som submodule

Tilføj repoet:

```bash
git submodule add git@github-cir-api:ES710-Viggos-Vovser/Project_API.git
```

Det lægger repoet i mappen `Project_API/`. Så kan du importere det sådan:

```python
from Project_API.cir_api import get_cir, get_trilat
```

Hvis du kører et script inde i `Project_API/`, eller mappen ikke ligger i dit projekts rod, så tilføj stien først:

```python
import sys
sys.path.append("Project_API")
from cir_api import get_cir, get_trilat
```

Klon et projekt der indeholder submodulet:

```bash
git clone --recurse-submodules <projekt-url>
# eller, hvis du allerede har klonet:
git submodule update --init
```

Hent nyeste version af API'et:

```bash
git submodule update --remote Project_API
git add Project_API
git commit -m "Opdater Project_API"
```

> **Bemærk:** URL'en `git@github-cir-api:...` bruger et SSH-alias, som kun findes på maskiner, hvor det er sat op (se nedenfor). Hvis andre maskiner også skal hente submodulet, skal de have samme alias, eller `.gitmodules` skal bruge den almindelige URL `git@github.com:ES710-Viggos-Vovser/Project_API.git`. Se afsnittet om `insteadOf` nedenfor.

## Deploy key på Spark

Sparken henter repoet med en skrivebeskyttet deploy key, så den ikke bruger din personlige nøgle.

**1. Lav en nøgle**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/deploy_cir_api -C "spark deploy key" -N ""
cat ~/.ssh/deploy_cir_api.pub
```

**2. Læg den offentlige nøgle på repoet**

GitHub → repoet → Settings → Deploy keys → Add deploy key. Indsæt indholdet af `.pub`-filen og lad "Allow write access" være slået fra. En deploy key kan kun bruges på ét repo.

**3. Lav aliaset i `~/.ssh/config`**

```
Host github-cir-api
    HostName github.com
    User git
    IdentityFile ~/.ssh/deploy_cir_api
    IdentitiesOnly yes
```

```bash
chmod 600 ~/.ssh/config ~/.ssh/deploy_cir_api
```

**4. Test**

```bash
ssh -T git@github-cir-api
```

Du skal få en besked om, at du er godkendt for repoet. Ved `Permission denied` kan `ssh -vT git@github-cir-api` vise, hvilken nøgle der prøves.

**Alternativ: behold den almindelige URL i `.gitmodules`**

Hvis `.gitmodules` skal pege på `git@github.com:ES710-Viggos-Vovser/Project_API.git`, kan du få Sparken til at omskrive netop det repo:

```bash
git config --global url."git@github-cir-api:ES710-Viggos-Vovser/Project_API".insteadOf "git@github.com:ES710-Viggos-Vovser/Project_API"
```

Det rammer kun dette ene repo, så andre github-kloner på maskinen er upåvirkede.
