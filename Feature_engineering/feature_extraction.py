import numpy as np
from numpy.typing import NDArray

def NMSE(H_sim:NDArray, H_meas:NDArray)->float: 
    "Returnere kun 1 tal"
    return np.mean(np.abs(H_sim - H_meas)**2) / np.mean(np.abs(H_meas)**2)

class FeatureExtractor:
    def __init__(self, dt):
        self.dt = dt

    def __call__(self, cir):
        self.cir = np.asarray(cir)
        self.tau = np.arange(self.cir.shape[0])[:, None] * self.dt
        
        # Precompute PDP:
        power = np.abs(self.cir)**2
        if power.sum(axis=0, keepdims=True) == 0: #Nødvendig for ikke at dele med 0 :/
            self._power = np.zeros(power.shape)
        else:
            self._power = power / power.sum(axis=0, keepdims=True)

        #Cacluate remaining based on formulas in report
        self._mean = (self.tau * self._power).sum(axis=0)
        self._rms = np.sqrt((((self.tau - self._mean)**2) * self._power).sum(axis=0))
        self._cdf = np.cumsum(self._power, axis=0)
        
        return self.extract()

    def power_prof(self):
        return self._power

    def mean_delay(self):
        return self._mean

    def rms_delay(self):
        return self._rms

    def cumulative_power(self):
        return self._cdf

    def tau_at(self, frac=(0.1, 0.5, 0.9)):
        out = [
            self.tau[(self._cdf >= f).argmax(axis=0), 0]
            for f in frac
        ]
        return np.array(out)

    def extract(self):
        return np.concatenate([
            self._power.ravel(),
            self._mean.ravel(),
            self._rms.ravel(),
            self._cdf.ravel(),
            self.tau_at((0.1, 0.5, 0.9)).ravel()
        ])

