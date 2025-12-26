import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from pathlib import Path
import pandas as pd
from data import DataStorage
from kuramoto import KuramotoModel
from run_models import predict_fc
from visualization import get_lobe_mapping, plot_modular_matrix, plot_fc_comparison
from scipy.stats import ks_2samp

# =============================================================================
# M E T R I C   F U N C T I O N S
# =============================================================================

def compute_order_parameter(phases):
    """
    Compute the Kuramoto order parameter R(t).
    R(t) = |(1/N) * sum(exp(i * theta_j(t)))|
    """
    complex_phases = np.exp(1j * phases)
    order_param = np.abs(np.mean(complex_phases, axis=1))
    return order_param

def compute_global_efficiency(adjacency_matrix):
    """
    Compute global efficiency of a weighted matrix.
    E_glob = 1/(N(N-1)) * sum(1/d_ij)
    """
    weights = np.abs(adjacency_matrix)
    weights[weights < 1e-6] = 0
    threshold = np.percentile(weights, 80)
    mask = weights > threshold
    
    dist_matrix = np.full_like(weights, np.inf)
    dist_matrix[mask] = 1.0 / weights[mask]
    np.fill_diagonal(dist_matrix, 0)
    
    n = dist_matrix.shape[0]
    d = dist_matrix.copy()
    for k in range(n):
        d = np.minimum(d, d[:, k:k+1] + d[k:k+1, :])
        
    inv_d = np.zeros_like(d)
    valid = (d != np.inf) & (d != 0)
    inv_d[valid] = 1.0 / d[valid]
    
    e_glob = np.sum(inv_d) / (n * (n - 1))
    return e_glob

def compute_fcd(time_series, window_size=20, step_size=2, tr=0.72):
    """
    Compute Functional Connectivity Dynamics (FCD).
    """
    n_time, n_regions = time_series.shape
    window_samples = int(window_size / tr)
    step_samples = int(step_size / tr)
    
    if window_samples > n_time:
        print(f"dist Warning: Window size ({window_samples}) > Time points ({n_time}). Using full time series.")
        return np.array([[1.0]])
        
    fcs = []
    indices = range(0, n_time - window_samples, step_samples)
    
    for start in indices:
        end = start + window_samples
        window_data = time_series[start:end, :]
        if np.std(window_data) < 1e-6: # Handle flat signal
            fcs.append(np.zeros(n_regions * (n_regions - 1) // 2))
        else:
            fc = np.corrcoef(window_data.T)
            fc_triu = fc[np.triu_indices(n_regions, k=1)]
            fcs.append(fc_triu)
        
    if not fcs:
        return np.array([[1.0]])
        
    fcs = np.array(fcs)
    fcd_matrix = np.corrcoef(fcs)
    return fcd_matrix

# =============================================================================
# A N A L Y S I S   R O U T I N E S
# =============================================================================

def run_simulation(sc_matrix, distances, duration=60.0, dt=0.001, apply_gsr=True):
    """Run Kuramoto simulation for a given subject."""
    model = KuramotoModel(
        connectivity_matrix=sc_matrix,
        distance_matrix=distances,
        coupling=13.0, # Kashyap 2019 Table 2
        velocity=7.0,
        frequency=60.0,
        frequency_spread=2.0,
        frequency_dist='normal',
        noise_level=2.0
    )
    return predict_fc(model, duration=duration, dt=dt, gsr=apply_gsr)

def analyze_single_subject(subject_index=0, generate_figures=False, show_plots=True):
    print("=" * 60)
    print(f"Analysis: Single Subject (Index {subject_index})")
    print("=" * 60)
    
    # 1. Load Data
    storage = DataStorage()
    try:
        sc_matrix, atlas, fmri_data = storage.load_subject(index=subject_index)
        if sc_matrix.mean() > 0:
            sc_matrix = sc_matrix / sc_matrix.mean()
        distances = storage.get_distances()
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    if fmri_data is not None:
        # Slice to match 900s simulation (approx 15 mins)
        tr = 0.72
        desired_frames = int(900.0 / tr) # ~1250 frames
        if fmri_data.shape[0] > desired_frames:
             print(f"Slicing fMRI data from {fmri_data.shape[0]} to {desired_frames} frames (900s) to match simulation.")
             fmri_data = fmri_data[:desired_frames, :]
             
        empirical_fc = np.corrcoef(fmri_data.T)
        np.fill_diagonal(empirical_fc, 0)
    else:
        print("Warning: No Empirical FC available.")
        return

    # 2. Run Simulation
    print("\nRunning Kuramoto Simulation (Duration: 900s)...")
    simulated_fc, phases, time_points, simulated_bold = run_simulation(sc_matrix, distances, duration=900.0, apply_gsr=True)
    
    # 3. Compute Metrics
    labels = atlas['labels']
    ordered_indices, lobe_bounds = get_lobe_mapping(labels)
    
    # Reorder
    emp_ordered = empirical_fc[np.ix_(ordered_indices, ordered_indices)]
    sim_ordered = simulated_fc[np.ix_(ordered_indices, ordered_indices)]
    

    # FCD
    print("\nComputing FCD...")
    fcd_emp = compute_fcd(fmri_data, window_size=30, step_size=2, tr=0.72)
    
    # Downsample simulated BOLD for FCD to roughly match TR=0.72s
    # Full simulated_bold is dt=0.001s. tr_sim=0.72s => stride=720
    stride = int(0.72 / 0.001)
    simulated_bold_ds = simulated_bold[::stride, :]
    if simulated_bold_ds.shape[0] < 50: # If too short, use full or smaller stride
         simulated_bold_ds = simulated_bold[::10, :] # Fallback
         
    fcd_sim = compute_fcd(simulated_bold_ds, window_size=30, step_size=2, tr=0.72)

    # 4. Generate Figures (Report)
    if generate_figures:
        print("\nGenerating Report Figures...")
        
        # Fig 1: FC Comparison
        fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5))
        plot_modular_matrix(emp_ordered, lobe_bounds, "Empirical FC", ax=axes1[0])
        plot_modular_matrix(sim_ordered, lobe_bounds, "Simulated FC", ax=axes1[1])
        cbar_ax1 = fig1.add_axes([0.92, 0.15, 0.02, 0.7])
        fig1.colorbar(axes1[0].images[0], cax=cbar_ax1)
        plt.savefig('Fig1_FC_Comparison.png', dpi=300, bbox_inches='tight')
        plt.close(fig1)

        # Fig 3: FCD
        fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
        im1 = axes3[0].imshow(fcd_emp, cmap='jet', vmin=0, vmax=1)
        axes3[0].set_title('Empirical FCD')
        
        axes3[1].imshow(fcd_sim, cmap='jet', vmin=0, vmax=1)
        axes3[1].set_title('Simulated FCD')
        
        cbar_ax3 = fig3.add_axes([0.92, 0.15, 0.02, 0.7])
        fig3.colorbar(im1, cax=cbar_ax3)
        plt.savefig('Fig3_FCD_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close(fig3)
        print("Figures saved: Fig1_FC_Comparison.png, Fig3_FCD_Analysis.png")

    # 5. Visualization (Interactive)
    if show_plots:
        print("\nDisplaying Plots...")
        
        # Figure 1: Static FC with Modules
        fig1, axes1 = plt.subplots(1, 2, figsize=(16, 7))
        fig1.canvas.manager.set_window_title("Figure 1: Static Functional Connectivity")
        
        # Create re-ordered labels list
        all_labels = np.array(atlas['labels'])
        ordered_region_labels = all_labels[ordered_indices]
        
        plot_modular_matrix(emp_ordered, lobe_bounds, "Empirical FC", ax=axes1[0], labels=ordered_region_labels)
        plot_modular_matrix(sim_ordered, lobe_bounds, "Simulated FC", ax=axes1[1], labels=ordered_region_labels)
        cbar_ax1 = fig1.add_axes([0.92, 0.15, 0.02, 0.7])
        fig1.colorbar(axes1[0].images[0], cax=cbar_ax1)
        
        # Figure 3: Dynamic Connectivity (FCD)
        fig3, axes3 = plt.subplots(1, 2, figsize=(16, 6))
        fig3.canvas.manager.set_window_title("Figure 3: Dynamic Functional Connectivity (FCD)")
        
        im1 = axes3[0].imshow(fcd_emp, cmap='jet', vmin=0, vmax=1)
        axes3[0].set_title('Empirical FCD (Dynamic)')
        axes3[0].set_xlabel('Time Window')
        axes3[0].set_ylabel('Time Window')
        
        axes3[1].imshow(fcd_sim, cmap='jet', vmin=0, vmax=1)
        axes3[1].set_title('Simulated FCD (Dynamic)')
        axes3[1].set_xlabel('Time Window')
        
        cbar_ax3 = fig3.add_axes([0.92, 0.15, 0.02, 0.7])
        fig3.colorbar(im1, cax=cbar_ax3)
        
        plt.show()

        # Figure 2: Scatter / Comparison
        print("\nDisplaying Comparison Plot...")
        
        # --- Quantitative Metrics ---
        # 1. Static FC Correlation (Pearson)
        mask = np.triu(np.ones_like(emp_ordered, dtype=bool), k=1)
        fc_corr = np.corrcoef(emp_ordered[mask], sim_ordered[mask])[0, 1]
        
        # 2. Dynamic FCD Comparison (KS Distance)
        # Using upper triangle of FCD matrices
        fcd_mask_emp = np.triu(np.ones_like(fcd_emp, dtype=bool), k=1)
        fcd_mask_sim = np.triu(np.ones_like(fcd_sim, dtype=bool), k=1)
        
        # In case fcd matrices have different sizes (due to different window counts), 
        # we compare their DISTRIBUTIONS via KS test.
        ks_stat, p_val = ks_2samp(fcd_emp[fcd_mask_emp], fcd_sim[fcd_mask_sim])
        
        print("\n" + "="*40)
        print("QUANTITATIVE METRICS")
        print("="*40)
        print(f"Static FC Pearson Correlation: {fc_corr:.4f}")
        print(f"Dynamic FCD KS Distance:       {ks_stat:.4f} (p={p_val:.4e})")
        print("="*40 + "\n")
        
        plot_fc_comparison(emp_ordered, sim_ordered, title_prefix=f"Kuramoto (r={fc_corr:.2f})")

def run_batch_analysis(output_dir='results'):
    print("=" * 60)
    print("Batch Analysis (All Subjects)")
    print("=" * 60)
    
    results_path = Path(output_dir)
    results_path.mkdir(exist_ok=True)
    
    storage = DataStorage()
    subjects = storage.subjects
    print(f"Found {len(subjects)} subjects.")
    
    metrics = {
        'subject': []
    }
    
    for i, subject_id in enumerate(subjects):
        print(f"Processing {i+1}/{len(subjects)}: {subject_id}...")
        try:
            sc_matrix, atlas, fmri_data = storage.load_subject(index=i)
            if sc_matrix.mean() > 0: sc_matrix /= sc_matrix.mean()
            distances = storage.get_distances()
            
            if fmri_data is None: continue
            
            # Empirical FC
            empirical_fc = np.corrcoef(fmri_data.T)
            np.fill_diagonal(empirical_fc, 0)
            
            # Simulation
            simulated_fc, phases, _, _ = run_simulation(sc_matrix, distances)
            
            # Save Raw
            np.save(results_path / f"{subject_id}_fc_sim.npy", simulated_fc)
            np.save(results_path / f"{subject_id}_fc_emp.npy", empirical_fc)
            
            # Append
            metrics['subject'].append(subject_id)
            
        except Exception as e:
            print(f"  Error: {e}")
            
    # Save Metrics
    if metrics['subject']:
        df = pd.DataFrame(metrics)
        csv_path = results_path / "batch_metrics.csv"
        df.to_csv(csv_path, index=False)
        print("\nAggregate Results:")
        print(df.describe().loc[['mean', 'std']])
        print(f"\nSaved batch metrics to {csv_path}")
    else:
        print("No valid results computed.")

def main():
    parser = argparse.ArgumentParser(description="Analyze Kuramoto Model Simulation")
    parser.add_argument('mode', choices=['single', 'batch'], default='single', nargs='?', help="Analysis mode: single subject or batch all")
    parser.add_argument('--index', type=int, default=0, help="Subject index for single mode (default: 0)")
    parser.add_argument('--figures', action='store_true', help="Generate report figures (Fig1, Fig2, Fig3) in single mode")
    parser.add_argument('--no-plot', action='store_true', help="Do not show interactive plots")
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        analyze_single_subject(args.index, generate_figures=args.figures, show_plots=not args.no_plot)
    elif args.mode == 'batch':
        run_batch_analysis()

if __name__ == "__main__":
    main()
