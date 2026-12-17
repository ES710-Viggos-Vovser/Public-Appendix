import os
import numpy as np
import tqdm
from shapely.geometry import Point
import Baenkeren.Bench as bn

def generate_dataset(num_samples=10000, min_offset=0.3, max_offset=2.0, snr_db=15.0, filename="NN_axol/dataset_delta_p_multiscale.npz"):
    print(f"Genererer {num_samples} multiscale eksempler (offset: {min_offset}m til {max_offset}m)...")
    
    room = bn.SionnaRoom()
    room.setup_room()
    
    X_data = []
    y_data = []
    
    count = 0
    pbar = tqdm.tqdm(total=num_samples)
    
    while count < num_samples:
        true_pos = room.sample_random_pos()
        
        #Vælg en tilfældig retning i 3D
        direction = np.random.normal(size=3)
        direction /= np.linalg.norm(direction)
        
        # 2. Vælg en tilfældig startfejl (afstand) mellem min_offset og max_offset
        distance = np.random.uniform(min_offset, max_offset)
        offset = direction * distance
        
        est_pos = true_pos + offset
        
        # Tjek at begge positioner er inde i rummet
        if not room.ROOM_POLYGON.contains(Point(true_pos[0], true_pos[1])):
            continue
        if not room.ROOM_POLYGON.contains(Point(est_pos[0], est_pos[1])):
            continue
        if not (room.Z_BOUNDS[0] <= true_pos[2] <= room.Z_BOUNDS[1]) or not (room.Z_BOUNDS[0] <= est_pos[2] <= room.Z_BOUNDS[1]):
            continue
            
        # Hent kanaler
        H_real = room.get_H_noise(snr_db=snr_db)
        
        room.set_pos(est_pos)
        H_sim = room.get_H_est()
        
        combined_2d = np.stack([
                    H_real,
                    H_sim
                ], axis=-1)
        
        delta_p = true_pos - est_pos
        
        X_data.append(combined_2d)
        y_data.append(delta_p)
        
        count += 1
        pbar.update(1)
        
    pbar.close()
    
    X_data = np.array(X_data, dtype=np.float32)
    y_data = np.array(y_data, dtype=np.float32)
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    np.savez_compressed(filename, X=X_data, y=y_data)
    
    print(f"\nMultiscale datasæt gemt til {filename}! X shape: {X_data.shape}")
    return X_data, y_data

if __name__ == "__main__":
    generate_dataset()