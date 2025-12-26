import numpy as np
import matplotlib.pyplot as plt

def visualize_network(matrices: list, titles: list):
    """
    Visualize network matrices in a grid.
    
    Args:
        matrices: List of matrices to plot.
        titles: List of titles for each plot.
    """
    if len(matrices) != len(titles):
        print(f"Error: Number of matrices ({len(matrices)}) does not match number of titles ({len(titles)})")
        return

    # Determine grid size
    # User wants 2 columns (side-by-side)
    nrows = 1
    ncols = len(matrices)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6))
    
    # Handle single axes case
    if ncols == 1:
        axes = np.array([axes])
    
    # Flatten axes for easy iteration
    axes_flat = axes.flatten()

    for i, ax in enumerate(axes_flat):
        if i < len(matrices):
            matrix = matrices[i]
            title = titles[i]

            im = ax.imshow(matrix)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('ROI#', fontweight='bold')
            ax.set_ylabel('ROI#', fontweight='bold')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis('off')

    plt.tight_layout()
    plt.show()

def plot_fc_comparison(empirical_fc: np.ndarray, predicted_fc: np.ndarray, title_prefix: str = ""):
    """
    Plot comparison between Empirical and Predicted FC.
    1. Scatter plot of edge weights.
    2. Difference matrix (Empirical - Predicted).
    """
    # Flatten upper triangle
    mask = np.triu(np.ones_like(empirical_fc, dtype=bool), k=1)
    emp_vals = empirical_fc[mask]
    pred_vals = predicted_fc[mask]
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Scatter Plot
    ax1 = axes[0]
    ax1.scatter(emp_vals, pred_vals, alpha=0.1, s=1)
    
    # Plot diagonal
    min_val = min(emp_vals.min(), pred_vals.min())
    max_val = max(emp_vals.max(), pred_vals.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1)
    
    corr = np.corrcoef(emp_vals, pred_vals)[0, 1]
    mse = np.mean((emp_vals - pred_vals)**2)
    
    ax1.set_xlabel('Empirical FC')
    ax1.set_ylabel('Predicted FC')
    ax1.set_title(f'{title_prefix} Scatter\nCorr={corr:.3f}, MSE={mse:.3f}')
    ax1.grid(True, alpha=0.3)
    
    # 2. Difference Matrix
    ax2 = axes[1]
    diff_matrix = empirical_fc - predicted_fc
    # Rescale for visualization if needed, but raw difference is informative
    im = ax2.imshow(diff_matrix, cmap='seismic', vmin=-1, vmax=1)
    ax2.set_title(f'{title_prefix} Difference (Empirical - Predicted)')
    ax2.set_xlabel('ROI#')
    ax2.set_ylabel('ROI#')
    plt.colorbar(im, ax=ax2)
    
    plt.tight_layout()
    plt.show()

def get_lobe_mapping(labels):
    """
    Map BNA labels to major lobes.
    Returns:
        lobe_dict: {lobe_name: [indices]}
        lobe_order: list of indices sorted by lobe
        lobe_bounds: list of (lobe_name, start_idx, end_idx) for plotting
    """
    # Define heuristics for BNA labels
    # Note: This is a simplified mapping based on common BNA prefixes
    lobe_definitions = {
        'Frontal': ['SFG', 'MFG', 'IFG', 'Orb', 'PrG', 'FRP'],
        'Temporal': ['STG', 'MTG', 'ITG', 'FuG', 'PhG', 'STS', 'TPO'],
        'Parietal': ['SPL', 'IPL', 'Pcun', 'PoG'],
        'Occipital': ['MVOcC', 'LOcC', 'MVOcc', 'LOcc'], # Handle potential case variations
        'Limbic': ['CG', 'Ins'],
        'Subcortical': ['Amyg', 'Hipp', 'Tha', 'BG']
    }
    
    lobe_indices = {name: [] for name in lobe_definitions}
    lobe_indices['Other'] = []
    
    for i, label in enumerate(labels):
        matched = False
        for lobe, prefixes in lobe_definitions.items():
            if any(label.startswith(p) for p in prefixes):
                lobe_indices[lobe].append(i)
                matched = True
                break
        if not matched:
            lobe_indices['Other'].append(i)
            
    # Create ordered list
    ordered_indices = []
    lobe_bounds = []
    current_idx = 0
    
    # Order lobes roughly anterior-to-posterior
    lobe_order_names = ['Frontal', 'Limbic', 'Subcortical', 'Temporal', 'Parietal', 'Occipital', 'Other']
    
    for lobe in lobe_order_names:
        indices = lobe_indices[lobe]
        if not indices:
            continue
            
        ordered_indices.extend(indices)
        start = current_idx
        end = current_idx + len(indices)
        lobe_bounds.append((lobe, start, end))
        current_idx = end
        
    return ordered_indices, lobe_bounds

def plot_modular_matrix(matrix, lobe_bounds, title, ax=None, labels=None):
    """Plot matrix with lobe boundaries or specific labels."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
        
    im = ax.imshow(matrix, cmap='viridis', vmin=0, vmax=1) 
    
    if labels is not None:
        # Use specific labels
        # Assuming matrix is already ordered
        n = len(labels)
        tick_indices = np.arange(n)
        ax.set_xticks(tick_indices)
        ax.set_yticks(tick_indices)
        
        # If too many labels, only show every kth one
        if n > 50:
             step = n // 20 
             ax.set_xticks(tick_indices[::step])
             ax.set_yticks(tick_indices[::step])
             ax.set_xticklabels(labels[::step], rotation=90, fontsize=6)
             ax.set_yticklabels(labels[::step], fontsize=6)
        else:
             ax.set_xticklabels(labels, rotation=90, fontsize=6)
             ax.set_yticklabels(labels, fontsize=6)
             
    else:
        # Draw lobe labels
        for lobe, start, end in lobe_bounds:
            mid = (start + end) / 2
            ax.text(mid, -2, lobe, ha='center', va='bottom', fontsize=8, rotation=45, color='black')
            ax.text(-2, mid, lobe, ha='right', va='center', fontsize=8, color='black')
        
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_title(title)
    return im
