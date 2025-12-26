import numpy as np
from typing import Tuple

class KuramotoModel:
    """Kuramoto model with time delays and noise.
    dtheta_i/dt = omega_i + k * sum(C_ij * sin(theta_j(t - tau_ij) - theta_i(t))) + noise
    """
    def __init__(self, connectivity_matrix: np.ndarray, distance_matrix: np.ndarray, 
                 coupling: float = 13.0, velocity: float = 5.0, 
                 frequency: float = 60.0, frequency_spread: float = 1.0, 
                 frequency_dist: str = 'normal', noise_level: float = 3.0):
        """
        Args:
            connectivity_matrix: (N, N) structural connectivity
            distance_matrix: (N, N) distances in mm
            coupling: Global coupling strength (k)
            velocity: Conduction velocity in m/s
            frequency: Mean intrinsic frequency in Hz
            frequency_spread: Spread of intrinsic frequency (Std for normal, or implied for uniform)
            frequency_dist: 'normal' or 'uniform'
            noise_level: Noise intensity (sigma)
        """
        self.C = connectivity_matrix
        self.D = distance_matrix
        self.n_regions = connectivity_matrix.shape[0]
        self.coupling = coupling
        self.velocity = velocity * 1000.0 # Convert m/s to mm/s
        
        # Initialize heterogeneous natural frequencies
        # omega_i = 2 * pi * f_i
        mean_omega = 2 * np.pi * frequency
        
        if frequency_dist == 'uniform':
            # If spread is std, for uniform U[a, b], std = (b-a)/sqrt(12)
            # Width W = b-a = std * sqrt(12)
            # Range = [mean - W/2, mean + W/2]
            width_hz = frequency_spread * np.sqrt(12)
            width_omega = 2 * np.pi * width_hz
            self.omega = np.random.uniform(mean_omega - width_omega/2, mean_omega + width_omega/2, self.n_regions)
        else:
            # Normal distribution
            std_omega = 2 * np.pi * frequency_spread
            self.omega = np.random.normal(mean_omega, std_omega, self.n_regions)
        
        self.noise_level = noise_level
        
        # Calculate delays in seconds: tau = distance / velocity
        # Avoid division by zero if velocity is 0 (shouldn't happen)
        self.delays = self.D / self.velocity
        
    def simulate(self, duration: float = 10.0, dt: float = 0.001) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate Kuramoto dynamics.
        
        Args:
            duration: Simulation duration in seconds
            dt: Time step in seconds
            
        Returns:
            time_points: (T,) array
            phases: (T, N) array of phases
        """
        n_steps = int(duration / dt)
        time_points = np.linspace(0, duration, n_steps)
        
        # Convert delays to integer steps
        delay_steps = (self.delays / dt).astype(int)
        max_delay = delay_steps.max()
        
        # Initialize phases with random values
        phases = np.zeros((n_steps + max_delay, self.n_regions))
        initial_phases = np.random.uniform(0, 2*np.pi, self.n_regions)
        
        # Fill history buffer with initial phases (rotating at natural frequency)
        # theta(t) = theta(0) + omega * t
        for i in range(max_delay + 1):
            t_hist = (i - max_delay) * dt
            phases[i] = initial_phases + self.omega * t_hist

        # Pre-generate noise
        noise_scale = self.noise_level * np.sqrt(dt)
        noise = np.random.normal(0, noise_scale, (n_steps, self.n_regions))
        
        # Simulation loop
        # We start writing at index `max_delay` (which corresponds to t=0)
        # But actually we already filled up to max_delay. Let's start evolving from max_delay.
        # Let's adjust: phases[max_delay] is t=0.
        
        # Store interaction history
        interactions = np.zeros((n_steps, self.n_regions))
        
        for t in range(max_delay, n_steps + max_delay - 1):
            current_phases = phases[t]
            
            # Vectorized interaction calculation
            row_indices = t - delay_steps
            col_indices = np.arange(self.n_regions)[None, :]
            delayed_phases = phases[row_indices, col_indices]
            phase_diff = delayed_phases - current_phases[:, None]
            
            # Coupling term (Sum C_ij * sin(theta_j - theta_i))
            # Note: Paper (Cabral 2011) does NOT normalize by N
            interaction = np.sum(self.C * np.sin(phase_diff), axis=1)
            
            # Store interaction (for BOLD input)
            interactions[t - max_delay] = interaction
            
            # Euler-Maruyama update
            d_theta = (self.omega + self.coupling * interaction) * dt + noise[t - max_delay]
            phases[t+1] = phases[t] + d_theta
            
        # Return only the simulated part (exclude history buffer)
        output_phases = phases[max_delay : max_delay + n_steps]
        
        return time_points, output_phases, interactions
