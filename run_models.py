import numpy as np
import matplotlib.pyplot as plt
import argparse
from data import DataStorage
from kuramoto import KuramotoModel
from hemodynamics import fMRIBoldModel
from visualization import visualize_network, get_lobe_mapping, plot_fc_comparison

def predict_fc(model, sc_matrix=None, **kwargs):
    """
    Predict Functional Connectivity (FC) using the provided model.
    
    Args:
        model: Instance of KuramotoModel.
        sc_matrix: Structural Connectivity matrix.
        **kwargs: Additional arguments for simulation (duration, dt, etc.).
        
    Returns:
        predicted_fc: Predicted FC matrix (N, N).
    """
    if isinstance(model, KuramotoModel):
        print("  Using Kuramoto Model...")
        duration = kwargs.get('duration', 100.0)
        dt = kwargs.get('dt', 0.1)
        
        # 1. Simulate Neural Activity
        print(f"  Simulating for {duration}s (dt={dt}s)...")
        time_points, phases, interactions = model.simulate(duration=duration, dt=dt)
        
        # 2. Convert to BOLD
        # Simple proxy for neural activity: u = 0.1 * sin(phases) + 1.0
        neural_activity = 0.1 * np.sin(phases) + 1.0
        
        print("  Converting to BOLD signal...")
        bold_model = fMRIBoldModel()
        bold_signal = bold_model.neural_to_bold(neural_activity, time_points)
        
        # 3. Compute FC
        # Discard transient (first 20 seconds)
        transient_steps = int(20.0 / dt)
        if bold_signal.shape[0] > transient_steps:
            signal_to_corr = bold_signal[transient_steps:]
        else:
            signal_to_corr = bold_signal
            
        # Apply Global Signal Regression (GSR) unless disabled
        apply_gsr = kwargs.get('gsr', True)
        
        if apply_gsr:
            # 1. Compute global mean signal
            global_signal = signal_to_corr.mean(axis=1, keepdims=True)
            # 2. Regress out global signal from each region
            numerator = np.dot(signal_to_corr.T, global_signal - global_signal.mean())
            denominator = np.sum((global_signal - global_signal.mean())**2)
            if denominator < 1e-9:
                betas = np.zeros_like(numerator)
            else:
                betas = numerator / denominator
            signal_regressed = signal_to_corr - np.dot(global_signal, betas.T)
        else:
            print("  Skipping Global Signal Regression (GSR)...")
            signal_regressed = signal_to_corr
        
        predicted_fc = np.corrcoef(signal_regressed.T)
        np.fill_diagonal(predicted_fc, 0)
        return predicted_fc, phases, time_points, signal_regressed
        
    else:
        raise ValueError(f"Unknown model type: {type(model)}")

def main():
    parser = argparse.ArgumentParser(description="Run Brain Network Models")
    # Removed --model choice as only Kuramoto is left
    parser.add_argument('--random', action='store_true', help='Select a random subject')
    parser.add_argument('--subject_index', type=int, default=0, help='Index of subject to load (default: 0)')
    args = parser.parse_args()

    print("=" * 60)
    print("Brain Network Simulation & Prediction")
    print("=" * 60)

    # 1. Load Data
    print("\n[Step 1] Loading Data...")
    storage = DataStorage()
    
    subject_idx = args.subject_index or 0
    if args.random:
        import random
        subject_idx = random.randint(0, len(storage.subjects) - 1)
        print(f"Randomly selected subject index: {subject_idx}")
        
    try:
        # Load subject 100307 (or first available)
        # Load subject 100307 (or first available)
        sc_matrix, atlas, fmri_data = storage.load_subject(index=subject_idx)
        
        # Normalize SC to mean=1.0 (as per Cabral 2011, referenced by Kashyap 2019)
        # The paper says "unit norm" but K=13 with unit norm (Frobenius) would be too weak.
        # "Mean strength = 1" is the standard for these models to balance coupling.
        if sc_matrix.mean() > 0:
            sc_matrix = sc_matrix / sc_matrix.mean()
            print(f"  Normalized SC to Mean=1.0 (Max={sc_matrix.max():.4f})")
            
        distances = storage.get_distances()
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Compute Empirical FC
    print("\n[Step 2] Computing Empirical FC...")
    if fmri_data is not None:
        empirical_fc = np.corrcoef(fmri_data.T)
        np.fill_diagonal(empirical_fc, 0)
        print(f"  Empirical FC shape: {empirical_fc.shape}")
        print(f"  Mean correlation: {empirical_fc.mean():.4f}")
    else:
        print("  No fMRI data found. Comparison will be limited.")
        empirical_fc = np.zeros_like(sc_matrix)

    results = []
    titles = []

    # Always include SC and Empirical FC first
    # results.append(sc_matrix)
    # titles.append("FC for Kuramoto")
    results.append(empirical_fc)
    titles.append("FC for fMRI")

    # 3. Run Models
    print("\n[Step 3] Running Kuramoto Model...")
    print(f"  Parameters: k=13.0, noise=2.0, velocity=7.0, f=60Hz (SD=2Hz)")
    # Parameters from Kashyap & Keilholz (2019) Table 2
    kuramoto_model = KuramotoModel(
        connectivity_matrix=sc_matrix,
        distance_matrix=distances,
        coupling=13.0, # Table 2 value
        velocity=7.0,  # ~11ms mean delay (76mm / 7000mm/s ~ 10.9ms)
        frequency=60.0, # Gamma band
        frequency_spread=2.0, # SD = 2 Hz
        frequency_dist='normal',
        noise_level=2.0 # 2 rad/s
    )
    # Time step 0.1 ms = 0.0001 s
    # Note: Very slow! 20s = 200,000 steps.
    fc_kuramoto, phases, time_points, bold_sim = predict_fc(kuramoto_model, duration=20.0, dt=0.0001)
    
    results.append(fc_kuramoto)
    titles.append("Predicted FC (Kuramoto)")
    

    # 4. Reorder by Lobe for Visualization
    print("\n[Step 4] Reordering Matrices by Lobe (for Visualization)...")
    labels = atlas['labels']
    ordered_indices, lobe_bounds = get_lobe_mapping(labels)
    
    empirical_fc_ordered = empirical_fc[np.ix_(ordered_indices, ordered_indices)]
    fc_kuramoto_ordered = fc_kuramoto[np.ix_(ordered_indices, ordered_indices)]
    
    results = [empirical_fc_ordered, fc_kuramoto_ordered]
    titles = ["FC for fMRI (Reordered)", "Predicted FC (Kuramoto, Reordered)"]

    # 5. Visualize
    print("\n[Step 5] Visualizing Results...")
    visualize_network(results, titles)
    
    # 6. Matrix Comparison (using reordered matrices for visual consistency)
    print("\n[Step 6] Generating Comparison Plots...")
    # Calculate Pearson Correlation for console output
    mask = np.triu(np.ones_like(empirical_fc, dtype=bool), k=1)
    # Note: we use the REORDERED matrices for consistency with the plot, 
    # though the correlation value would be the same for the original matrices 
    # (just permuted).
    corr = np.corrcoef(empirical_fc_ordered[mask], fc_kuramoto_ordered[mask])[0, 1]
    
    # Calculate Euclidean Distance
    dist = np.linalg.norm(empirical_fc - fc_kuramoto)
    
    print(f"  Pearson Correlation: {corr:.4f}")
    print(f"  Euclidean Distance:  {dist:.4f}")
    
    plot_fc_comparison(empirical_fc_ordered, fc_kuramoto_ordered, title_prefix="Kuramoto (Reordered)")
    
    print("\n" + "="*60)
    print("Done!")
    print("="*60)

if __name__ == "__main__":
    main()
