import os
import numpy as np
from tqdm import tqdm
from shapely.geometry import Point
from multiprocessing import get_context
import Baenkeren.Bench as bn

# Globale variabler til hver worker-proces
worker_room = None
worker_min_offset = None
worker_max_offset = None
worker_snr_db = None

def init_worker(min_offset, max_offset, snr_db):
    """Kører én gang pr. worker for at opsætte rummet og sikre unik tilfældighed."""
    global worker_room, worker_min_offset, worker_max_offset, worker_snr_db
    worker_room = bn.SionnaRoom()
    worker_room.setup_room()
    worker_min_offset = min_offset
    worker_max_offset = max_offset
    worker_snr_db = snr_db
    # Sørg for at hver worker får sin egen tilfældige frø (seed) via processens PID
    np.random.seed()

def generate_one_sample(_):
    """Genererer ét gyldigt sample i worker-processen med anker-støj på H_real."""
    while True:
        true_pos = worker_room.sample_random_pos()
        
        # 1. Vælg tilfældig retning i 3D
        direction = np.random.normal(size=3)
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        direction /= norm
        
        # 2. Vælg tilfældig startfejl
        distance = np.random.uniform(worker_min_offset, worker_max_offset)
        offset = direction * distance
        est_pos = true_pos + offset
        
        # 3. Tjek at begge positioner er inde i rummet og inden for Z-bounds
        if not worker_room.ROOM_POLYGON.contains(Point(true_pos[0], true_pos[1])):
            continue
        if not worker_room.ROOM_POLYGON.contains(Point(est_pos[0], est_pos[1])):
            continue
        if not (worker_room.Z_BOUNDS[0] <= true_pos[2] <= worker_room.Z_BOUNDS[1]) or \
           not (worker_room.Z_BOUNDS[0] <= est_pos[2] <= worker_room.Z_BOUNDS[1]):
            continue
            
        # 4. Generér anker-jitter for at simulere fysisk upræcise modtagere (f.eks. ±7 cm støj)
        nominal_rx_pos = np.array(bn.RX_POS) if hasattr(bn, 'RX_POS') else np.array(worker_room.rx_pos)
        anchor_jitter = np.random.normal(0, 0.15, size=nominal_rx_pos.shape)
        perturbed_rx_pos = nominal_rx_pos + anchor_jitter

        # 5. Hent H_real baseret på de FYSISK SKÆVE ankre
        worker_room.set_rx_positions(perturbed_rx_pos)
        worker_room.set_pos(true_pos)
        H_real = worker_room.get_H_noise(snr_db=worker_snr_db)
        
        # 6. Hent H_sim baseret på de IDEELLE/NOMINELLE ankre (det algoritmen tror modtagerne sidder på)
        worker_room.set_rx_positions(nominal_rx_pos)
        worker_room.set_pos(est_pos)
        H_sim = worker_room.get_H_est()
        
        # Nulstil modtagerne i worker_room til standard for næste iteration
        worker_room.set_rx_positions(nominal_rx_pos)

        combined_2d = np.stack([H_real, H_sim], axis=-1)
        delta_p = true_pos - est_pos
        
        return combined_2d, delta_p

def generate_dataset_parallel(num_samples=10000, min_offset=0.3, max_offset=2.0, snr_db=15.0, filename="NN_axol/dataset_delta_p_multiscale.npz", n_workers=10):
    print(f"Genererer {num_samples} multiscale eksempler parallelt med {n_workers} workers...")
    
    # Da ca. nogle få procent af de tilfældige punkter afvises af polygon-tjekket,
    # sender vi 15% ekstra opgaver med i poolen, så vi rammer nøjagtigt num_samples gyldige.
    chunk_count = int(num_samples * 1.15)
    
    with get_context("spawn").Pool(
        n_workers, 
        initializer=init_worker, 
        initargs=(min_offset, max_offset, snr_db)
    ) as pool:
        results = list(tqdm(
            pool.imap(generate_one_sample, range(chunk_count), chunksize=50),
            total=chunk_count
        ))
    
    # Træk X og y ud, og klip til præcis num_samples hvis vi fik for mange
    X_list = [res[0] for res in results]
    y_list = [res[1] for res in results]
    
    X_data = np.array(X_list[:num_samples], dtype=np.float32)
    y_data = np.array(y_list[:num_samples], dtype=np.float32)
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    np.savez_compressed(filename, X=X_data, y=y_data)
    
    print(f"\nDatasæt gemt til {filename}! X shape: {X_data.shape}")
    return X_data, y_data

if __name__ == "__main__":
    generate_dataset_parallel()