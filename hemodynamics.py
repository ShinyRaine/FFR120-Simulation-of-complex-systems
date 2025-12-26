import numpy as np

class fMRIBoldModel:
    """Balloon hemodynamic model to convert neural activity to BOLD."""
    def __init__(self, tau_s: float = 0.8, tau_f: float = 0.4, tau_o: float = 0.98):
        self.tau_s = tau_s
        self.tau_f = tau_f
        self.tau_o = tau_o
        self.alpha = 0.2
        self.V_0 = 0.02
        self.k1 = 7.0
        self.k2 = 2.0
        self.k3 = 2.0

    def neural_to_bold(self, neural_activity: np.ndarray, time_points: np.ndarray) -> np.ndarray:
        n_timepoints, n_regions = neural_activity.shape
        dt = time_points[1] - time_points[0]
        s = np.zeros((n_timepoints, n_regions))
        f = np.ones((n_timepoints, n_regions))
        v = np.ones((n_timepoints, n_regions))
        q = np.ones((n_timepoints, n_regions))
        bold = np.zeros((n_timepoints, n_regions))
        for t in range(1, n_timepoints):
            # Friston et al. (2000) equations
            # Input u is perturbation from baseline (assume baseline 1.0)
            u_in = neural_activity[t] - 1.0
            
            # ds/dt = epsilon*u - s/tau_s - (f-1)/tau_f
            # epsilon=1 assumed
            ds = (u_in - s[t-1]/self.tau_s - (f[t-1]-1)/self.tau_f) * dt
            s[t] = s[t-1] + ds
            
            # df/dt = s
            f[t] = f[t-1] + s[t-1] * dt
            f[t] = np.maximum(f[t], 0.01) # Avoid zero flow
            
            # dv/dt = (f - v^(1/alpha)) / tau_o
            dv = (f[t-1] - v[t-1]**(1/self.alpha)) / self.tau_o * dt
            v[t] = v[t-1] + dv
            v[t] = np.maximum(v[t], 0.01)
            
            # dq/dt = (f * E(f)/E0 - v^(1/alpha) * q/v) / tau_o
            # E(f) = 1 - (1 - E0)^(1/f)
            E0 = 0.4
            E_f = np.ones_like(f[t-1]) * E0
            mask = f[t-1] > 0.01
            E_f[mask] = 1 - (1 - E0)**(1/f[t-1][mask])
                
            dq = (f[t-1] * E_f/E0 - v[t-1]**(1/self.alpha) * q[t-1]/v[t-1]) / self.tau_o * dt
            q[t] = q[t-1] + dq
            q[t] = np.maximum(q[t], 0.01)
            
            bold[t] = self.V_0 * (self.k1 * (1 - q[t]) + self.k2 * (1 - q[t]/v[t]) + self.k3 * (1 - v[t]))
            
        # Debug prints
        print(f"  [BOLD Debug] s std: {s.std():.6f}")
        print(f"  [BOLD Debug] f std: {f.std():.6f}")
        print(f"  [BOLD Debug] v std: {v.std():.6f}")
        print(f"  [BOLD Debug] q std: {q.std():.6f}")
        
        return bold
