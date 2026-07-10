import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def load_nn_model(filepath="final_chi_net.pkl"):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

def predict_f_raw(phi_tensor, weights_and_biases):
    weights = [w for w in weights_and_biases if np.ndim(w) == 2]
    biases  = [b for b in weights_and_biases if np.ndim(b) == 1]
    
    n_layers = len(weights)
    x = phi_tensor
    
    for i in range(n_layers):
        W = torch.tensor(weights[i], dtype=torch.float64)
        b = torch.tensor(biases[i], dtype=torch.float64)
        if W.shape[0] != x.shape[-1]:
            W = W.T
        x = torch.matmul(x, W) + b
        if i < n_layers - 1:
            x = torch.tanh(x)
    return x

def evaluate_anchored_f(phi_val, model_data, center_data):
    wb = model_data["weights_and_biases"]
    chi_true = model_data["chi_true"]
    f_center_val, df_center_val = center_data
    
    phi_tensor = torch.tensor([[phi_val]], dtype=torch.float64, requires_grad=True)
    
    phi_clamped = torch.clamp(phi_tensor, 1e-12, 1.0 - 1e-12)
    f_ideal = phi_clamped * torch.log(phi_clamped) + (1.0 - phi_clamped) * torch.log(1.0 - phi_clamped)
    df_ideal = torch.log(phi_clamped) - torch.log(1.0 - phi_clamped)
    
    f_raw = predict_f_raw(phi_tensor, wb)
    df_raw = torch.autograd.grad(f_raw.sum(), phi_tensor, create_graph=True)[0]
    
    df_anchored = df_raw - df_center_val
    f_true_center = 0.25 * chi_true
    f_shifted = f_raw - phi_tensor * df_center_val
    f_shifted_center = f_center_val - 0.5 * df_center_val
    f_anchored = f_shifted - f_shifted_center + f_true_center
    
    f_total = f_ideal + f_anchored
    df_total = df_ideal + df_anchored
    
    return f_total.item(), df_total.item()

def coexistence_residuals(u, model_data, center_data):
    u1, u2 = u
    phi1 = 1.0 / (1.0 + np.exp(-u1))
    phi2 = 1.0 / (1.0 + np.exp(-u2))
    
    f1, df1 = evaluate_anchored_f(phi1, model_data, center_data)
    f2, df2 = evaluate_anchored_f(phi2, model_data, center_data)
    
    res_slope = df1 - df2
    res_intercept = (f1 - phi1 * df1) - (f2 - phi2 * df2)
    return res_slope, res_intercept

def objective_function(u, model_data, center_data):
    """
    Minimizes the residuals while heavily penalizing the trivial solution.
    """
    res_slope, res_intercept = coexistence_residuals(u, model_data, center_data)
    
    phi1 = 1.0 / (1.0 + np.exp(-u[0]))
    phi2 = 1.0 / (1.0 + np.exp(-u[1]))
    
    # Base loss: sum of squared residuals
    loss = res_slope**2 + res_intercept**2
    
    # Anti-collapse penalty: If phi1 and phi2 are within 0.2 of each other,
    # apply a massive penalty to force the solver to push them apart.
    gap = abs(phi1 - phi2)
    if gap < 0.2:
        loss += 1000.0 * (0.2 - gap)**2
        
    return loss

# =====================================================================
# 5. VISUALIZATION AND EXECUTION
# =====================================================================
def plot_free_energy(model_data, center_data, phi_1_sol=None, phi_2_sol=None):
    print("Generating free energy landscape plot...")
    phi_vals = np.linspace(0.01, 0.99, 200)
    f_vals = []
    
    for p in phi_vals:
        f, _ = evaluate_anchored_f(p, model_data, center_data)
        f_vals.append(f)
        
    plt.figure(figsize=(8, 5))
    plt.plot(phi_vals, f_vals, label="NN Total Free Energy", color="purple", lw=2)
    
    if phi_1_sol and phi_2_sol:
        f1, df1 = evaluate_anchored_f(phi_1_sol, model_data, center_data)
        f2, df2 = evaluate_anchored_f(phi_2_sol, model_data, center_data)
        
        # Plot tangent line
        x_tangent = np.array([0.0, 1.0])
        y_tangent = df1 * x_tangent + (f1 - phi_1_sol * df1)
        plt.plot(x_tangent, y_tangent, 'g--', label="Common Tangent", alpha=0.7)
        
        # Plot points
        plt.scatter([phi_1_sol, phi_2_sol], [f1, f2], color='red', zorder=5, label="Binodal Points")
        
    plt.title("Learned Free Energy Landscape")
    plt.xlabel(r"$\phi$")
    plt.ylabel(r"$f(\phi)$")
    plt.ylim(min(f_vals) - 0.05, max(f_vals) + 0.05)
    plt.xlim(0, 1)
    plt.grid(True, ls=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("nn_free_energy_landscape.png")
    print("Saved plot to 'nn_free_energy_landscape.png'. Check this file!")

def find_tangent_points(model_file="final_chi_net.pkl"):
    print(f"Loading NN model from {model_file}...")
    model_data = load_nn_model(model_file)
    wb = model_data["weights_and_biases"]
    
    phi_center = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    f_center = predict_f_raw(phi_center, wb)
    df_center = torch.autograd.grad(f_center.sum(), phi_center)[0].item()
    center_data = (f_center.item(), df_center)
    
    # Generate initial plot BEFORE solving so we can see what we are dealing with
    plot_free_energy(model_data, center_data)
    
    # Map starting guesses (0.05 and 0.95) to u-space
    phi1_guess = 0.05
    phi2_guess = 0.95
    u_init = [np.log(phi1_guess / (1.0 - phi1_guess)), 
              np.log(phi2_guess / (1.0 - phi2_guess))]
    
    print("\nSearching for common tangent points using robust minimizer...")
    # Using L-BFGS-B minimizer instead of a strict root finder
    solution = minimize(objective_function, u_init, args=(model_data, center_data), method='L-BFGS-B')
    
    # Calculate physical phi values
    phi_1 = 1.0 / (1.0 + np.exp(-solution.x[0]))
    phi_2 = 1.0 / (1.0 + np.exp(-solution.x[1]))
    
    if phi_1 > phi_2:
        phi_1, phi_2 = phi_2, phi_1
        
    f1, df1 = evaluate_anchored_f(phi_1, model_data, center_data)
    f2, df2 = evaluate_anchored_f(phi_2, model_data, center_data)
    
    res_slope = df1 - df2
    res_intercept = (f1 - phi_1 * df1) - (f2 - phi_2 * df2)
    
    print("\n" + "="*45)
    if abs(phi_1 - phi_2) < 0.1:
        print(" WARNING: SOLVER STILL COLLAPSED.")
        print(" Look at 'nn_free_energy_landscape.png'. The network")
        print(" likely learned a single-well (convex) curve.")
    else:
        print(" ASYMMETRIC COMMON TANGENT POINTS FOUND")
        # Regenerate plot WITH the tangent line drawn
        plot_free_energy(model_data, center_data, phi_1, phi_2)
        
    print("="*45)
    print(f"  Phi 1 : {phi_1:.6f}")
    print(f"  Phi 2 : {phi_2:.6f}")
    print("-" * 45)
    print("Verification (Residuals should be close to 0):")
    print(f"  Slope Difference      : {res_slope:.6e}")
    print(f"  Intercept Difference  : {res_intercept:.6e}")
    print(f"  Minimizer Success     : {solution.success}")
    print("="*45)

if __name__ == "__main__":
    find_tangent_points(r"Cahn_Hilliard\OUT_ODIL\chi_2_3_NN_updated_5k\final_chi_net.pkl")