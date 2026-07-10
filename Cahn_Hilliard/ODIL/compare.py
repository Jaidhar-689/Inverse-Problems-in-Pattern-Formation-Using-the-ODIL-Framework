import numpy as np
import matplotlib.pyplot as plt

def main():
    n = 2
    chi_data = [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]
    chi_dir_odil = [f"Cahn_Hilliard/OUT_ODIL/chi_{str(float(chi)).replace('.', '_')}_new{n}" for chi in chi_data]
    
    # --- CONVERGENCE TOLERANCES ---
    tol2 = 1e-4  # Fixed tolerance for step-to-step relative change
    tol1_list = [1e-1, 5e-2, 4e-2, 2e-2]  # Varying tolerances for true chi relative error
    colors_epochs = ['#1f77b4', '#005b96', '#03396c', "#012a51"] # Shades of blue
    colors_wall = ['#d62728', '#b30000', '#7a0010',  "#5c000c"]   # Shades of red
    markers = ['o', 's', '^', 'x']
    tol1_list = [5e-2] # Varying tolerances for true chi relative error
    colors_epochs = ['#1f77b4', '#005b96', '#03396c', "#012a51"] # Shades of blue
    colors_wall = ['#d62728', '#b30000', '#7a0010',  "#5c000c"]   # Shades of red
    markers = ['o', 's', '^', 'x']

    # Initialize dynamic tracking arrays
    chi_plotted = []
    
    # Use dictionaries to store epochs and walltimes for each TOL1 condition
    epochs_converge = {tol1: [] for tol1 in tol1_list}
    walltime_converge = {tol1: [] for tol1 in tol1_list}
    
    walltime_total = []
    loss_total_sqrt = []  # Changed to explicitly track the square root of loss
    loss_total = []  # Changed to explicitly track the square root of loss
    error_total = []
    norm1_total = [] 
    norm2_total = [] 

    for chi, directory in zip(chi_data, chi_dir_odil):
        file_path = f"{directory}/train.csv"
        
        try:
            data = np.genfromtxt(file_path, delimiter=',', names=True, dtype=None)
        except FileNotFoundError:
            print(f"Skipping: {file_path} not found.")
            continue

        chi_plotted.append(chi) 
        
        chi_pred = data['chi_pred']
        epochs = data['epoch']
        walltimes = data['walltime']
        
        # Calculate relative step change (Size N-1)
        # ||(chi(epoch) - chi(epoch-1)) / chi(epoch-1)||
        eps = 1e-10
        rel_change = np.abs(np.diff(chi_pred) / (chi_pred[:-1] + eps))
        
        # Calculate relative error to true chi (Size N)
        # ||(chi_pred - chi_true) / chi_true||
        rel_error = np.abs((chi_pred - chi) / chi)
        
        # 1. Find the convergence epoch for each TOL1
        for tol1 in tol1_list:
            # We check rel_error[1:] so the array dimensions match rel_change
            valid_indices = np.where((rel_error[1:] <= tol1) & (rel_change <= tol2))[0]
            
            if len(valid_indices) > 0:
                # The +1 accounts for the index shift from np.diff()
                first_idx = valid_indices[0] + 1 
                epochs_converge[tol1].append(epochs[first_idx])
                walltime_converge[tol1].append(walltimes[first_idx])
            else:
                print(f"Notice: For chi={chi}, TOL1={tol1}, TOL2={tol2} -> No ODIL value satisfies the conditions.")
                epochs_converge[tol1].append(np.nan)
                walltime_converge[tol1].append(np.nan)

        # 2. Get the final values at the absolute end of training
        walltime_total.append(walltimes[-1])
        
        # Store the square root of the final loss as requested
        loss_total_sqrt.append(np.sqrt(data['loss'][-1])) 
        loss_total.append(data['loss'][-1]) 
        
        error_total.append(np.abs((chi_pred[-1] - chi) / chi))
        try:
            norm1_total.append(data['norm_eqn'][-1])
        except Exception as e:
            print(f"Error: No 'norm_eqn' in ODIL history.")
            norm1_total.append(data['norm_eqn_phi'][-1])
        norm2_total.append(data['norm_imp'][-1])

    if not chi_plotted:
        print("Error: No 'train.csv' files were found. Please check your file paths.")
        return

    print(f"\nExtraction complete! Processing {len(chi_plotted)} successful runs.")

    # ------------------ RESEARCH PAPER PLOTTING CONFIGURATION ------------------
    plt.rcParams.update({
        "font.family": "serif",       
        "font.size": 11,               
        "axes.labelsize": 12,          
        "axes.titlesize": 12,          
        "xtick.labelsize": 10,         
        "ytick.labelsize": 10,
        "legend.fontsize": 8,          # Scaled down slightly to fit multi-line legends
        "grid.linestyle": "--",        
        "grid.alpha": 0.5
    })

    x_axis = chi_plotted 
    x_label = r'Flory-Huggins Interaction Parameter ($\chi$)'

    #  PLOT 1: Convergence Performance (Dual Y-Axis & Multiple Tolerances) 
    fig, ax1 = plt.subplots(figsize=(7, 5), dpi=300)

    # Establish distinct colors and markers for the 3 tolerances
    # colors_epochs = ['#1f77b4', '#005b96', '#03396c'] # Shades of blue
    # colors_wall = ['#d62728', '#b30000', '#7a0010']   # Shades of red
    # markers = ['o', 's', '^']

    ax1.set_xlabel(x_label, fontweight='bold')
    ax1.set_ylabel('Epochs to Convergence', color=colors_epochs[1], fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=colors_epochs[1])
    ax1.grid(True)

    ax2 = ax1.twinx()  
    ax2.set_ylabel('Walltime to Convergence (s)', color=colors_wall[1], fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=colors_wall[1])

    lines = []
    labels = []

    # Plot lines for each TOL1 condition
    for i, tol1 in enumerate(tol1_list):
        # Epidemic line
        l1, = ax1.plot(x_axis, epochs_converge[tol1], color=colors_epochs[i], marker=markers[i], 
                       linestyle='-', linewidth=1.5, label=f'Epochs (TOL1={tol1})')
        # Walltime line
        l2, = ax2.plot(x_axis, walltime_converge[tol1], color=colors_wall[i], marker=markers[i], 
                       linestyle='--', linewidth=1.5, label=f'Walltime (TOL1={tol1})')
        
        lines.extend([l1, l2])
        labels.extend([l1.get_label(), l2.get_label()])

    ax1.legend(lines, labels, loc='upper right', frameon=True, ncol=2)

    plt.title(f'Convergence Tracking (TOL2 = {tol2:.2e})', pad=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'Cahn_Hilliard/{n}plot1_convergence_metrics.png', bbox_inches='tight')
    plt.close()

    #  PLOT 2: Residuals and Total Errors (Log Scale) 
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)

    # Note the updated label for loss_total_sqrt
    # ax.plot(x_axis, loss_total_sqrt, color='#2ca02c', marker='D', linestyle='-', linewidth=1.75, label=r'Total Loss ($\sqrt{L_{\mathrm{total}}}$)')
    ax.plot(x_axis, loss_total, color='#2ca02c', marker='D', linestyle='-', linewidth=1.75, label=r'Total Loss ($\sqrt{L_{\mathrm{total}}}$)')
    ax.plot(x_axis, norm1_total, color='#ff7f0e', marker='^', linestyle='--', linewidth=1.5, label=r'Equation Residual ($\Vert e_{\mathrm{eqn}} \Vert$)')
    ax.plot(x_axis, norm2_total, color='#9467bd', marker='v', linestyle='-.', linewidth=1.5, label=r'Implicit Residual ($\Vert e_{\mathrm{imp}} \Vert$)')
    ax.plot(x_axis, error_total, color='#8c564b', marker='o', linestyle='-', linewidth=1.75, label=r'Relative Prediction Error ($\chi_{\mathrm{err}}$)')

    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel('Magnitude (Log Scale)', fontweight='bold')
    
    ax.set_yscale('log')
    # ax.set_ylim(1e-3, 1)
    ax.grid(True, which="both")
    ax.legend(loc='best', frameon=True)

    plt.title('Final Model Residuals and Prediction Accuracy', pad=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'Cahn_Hilliard/{n}plot2_losses_and_errors.png', bbox_inches='tight')
    plt.close()

    print("Publication-ready plots generated successfully! Images saved as PNG.")

if __name__ == "__main__":
    main()