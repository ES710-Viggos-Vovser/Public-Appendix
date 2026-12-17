import pandas as pd
import numpy as np
import time
import Baenkeren.Bench as bn
import torch
import torch.nn as nn
from feature_extraction import FeatureExtractor


# import of model:
class FE_Model(nn.Module):
    def __init__(self, feature_dim, out_dim=3, hidden=(512, 256, 128, 64), dropout=0.1):
        super().__init__()
        layers = []
        prev = feature_dim * 2 #Input er 2D
        for h in hidden: #Laver lag
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, out_dim)) #Output lag
        self.network = nn.Sequential(*layers)#Beep boop generate netwokr

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        return self.network(x)


#Currently only supports FE, as PCA isnt used for real world measurements 
def run_nn_model(measured_cir, room:bn.SionnaRoom, x0, tol, bounds, model_name:str, max_iter:int=100, stepsize:float=1):
    """
    measured_cir, list of the measured cir.
    room, room class
    x0, Initial guess
    tol, tolerance in 3D space
    model_path:  name of model e.g. PCA_50
        Model should be located in /Models
    full, Idfk, placeholder
    max_iter: max iterations
    """

    # Load precomputed normlazation parameters. Includes both scale and mean (while technically actually average #Stochastic Troels)
    norm = np.load(f"Models/{model_name}_norm.npz")
    f_mean, f_std = norm["f_mean"].ravel(), norm["f_std"].ravel()
    delta_scale = norm["y_std"]
    model = FE_Model(int(norm["feature_dim"]))
    model.load_state_dict(torch.load(f"Models/{model_name}.pt", map_location="cpu"))
    fe_extractor = FeatureExtractor(1e-9)  # Matching dt used in training

    def data_converter(measured, sims): #Apply normalization and then, perform FE
        def to_features(cir):
            cir = np.array(cir)
            if cir.shape != (3, 1026):
                cir = cir.T
            f = np.concatenate([np.nan_to_num(fe_extractor(row[:, None])) for row in cir])
            f = (f - f_mean) / f_std
            return f[None, :].astype(np.float32) 

        return {'cir_1': to_features(measured), 'cir_2': to_features(sims)}
    
    model.eval()
    pos = x0
    nit = 0
    for _ in range(max_iter):
        nit += 1
        room.set_pos(pos)
        sim_cir = room.get_H_est()

        x = data_converter(measured_cir, sim_cir)
        with torch.no_grad():
            tensor_1 = torch.tensor(x["cir_1"], dtype=torch.float32)#.to(device)
            tensor_2 = torch.tensor(x["cir_2"], dtype=torch.float32)#.to(device)
            delta_pos = model(tensor_1, tensor_2).numpy().ravel()#.cpu().numpy()
            delta_pos = delta_pos* np.ravel(delta_scale)

        pos += delta_pos*stepsize

        for i in range(3):
            min_val, max_val = bounds[i]
            pos[i] = max(min_val, min(pos[i], max_val))

        if np.sum(np.abs(delta_pos))<tol:
            return pos
        
    return pos


room = bn.SionnaRoom()
room.setup_room()
bounds = [(room.X_MIN, room.X_MAX),
          (room.Y_MIN, room.Y_MAX),
          (room.Z_MIN, room.Z_MAX)]

MAX_ITER = 50 
OFFSET = 1.5
TOL = 0.01

source = pd.read_pickle("./GT_meas/Test_set.pickle")
P_EST = []
T_span = []

for _, row in source.iterrows():
    p_0 = np.asarray(row["P_0"], dtype=float)
    cir = np.asarray(row["CIR"]) 

    start = time.perf_counter()
    p_est = run_nn_model(cir.T, room, p_0, TOL, bounds, "FE", MAX_ITER, 0.1)

    T_span.append(time.perf_counter() - start)

    p_est = np.asarray(p_est, dtype=float)
    if p_est.shape != (3,):
        raise ValueError(f"P_EST er forkert shape din fucking nød. Shape is {p_est.shape}")
    P_EST.append(p_est)

resultat = pd.DataFrame({
    "P": source["P"].copy(),
    "P_0": source["P_0"].copy(),
    "CIR": source["CIR"].copy(),
    "P_EST": P_EST,
    "T_span": T_span,
})

resultat.to_pickle("./GT_meas/Test_output_FE.pickle")
print("Done")