import numpy as np
import pandas as pd # type: ignore
from scipy.optimize import fsolve # type: ignore
import os
import json


def common_tangent_residuals(vars, chi):
    """
    Evaluates the residual equations for the common tangent conditions.
    vars: [phi1, phi2]
    """
    phi1, phi2 = vars
    
    # Clamp values to prevent taking the log of 0 or a negative number
    # if the solver steps outside the physical (0, 1) bounds during iteration
    phi1 = np.clip(phi1, 1e-12, 1.0 - 1e-12)
    phi2 = np.clip(phi2, 1e-12, 1.0 - 1e-12)
    
    # 1. Evaluate the free energy f(phi) for both points
    f1 = phi1 * np.log(phi1) + (1.0 - phi1) * np.log(1.0 - phi1) + chi * phi1 * (1.0 - phi1)
    f2 = phi2 * np.log(phi2) + (1.0 - phi2) * np.log(1.0 - phi2) + chi * phi2 * (1.0 - phi2)
    
    # 2. Evaluate the derivative f'(phi) for both points
    df1 = np.log(phi1 / (1.0 - phi1)) + chi * (1.0 - 2.0 * phi1)
    df2 = np.log(phi2 / (1.0 - phi2)) + chi * (1.0 - 2.0 * phi2)
    
    # 3. Define the two conditions that must equal zero
    # Condition A: Slopes must be equal (Equal chemical potentials)
    res_slope = df1 - df2
    
    # Condition B: Intercepts must be equal (Common tangent line / equal grand potential)
    res_intercept = (f1 - phi1 * df1) - (f2 - phi2 * df2)
    
    return [res_slope, res_intercept]

def generate_csv():
    # Define the range of chi values from 2.1 to 3.5 with a 0.1 step
    chi_values = np.round(np.arange(2.1, 3.6, 0.1), 2)
    results = []

    for chi in chi_values:
        # Provide two initial guesses: one close to 0 and one close to 1
        initial_guesses = [0.05, 0.95]
        
        # Solve the 2x2 system of equations
        phi_sol = fsolve(common_tangent_residuals, initial_guesses, args=(chi,))
        
        phi_1, phi_2 = phi_sol[0], phi_sol[1]
        
        # Sort them just to ensure phi1 is always the smaller value in the CSV
        if phi_1 > phi_2:
            phi_1, phi_2 = phi_2, phi_1
            
        results.append({
            'chi': chi,
            'phi1': round(phi_1, 6),
            'phi2': round(phi_2, 6)
        })

    # Convert to DataFrame and save
    df = pd.DataFrame(results)
    file_name = 'flory_huggins_tangent_points.csv'
    df.to_csv(file_name, index=False)
    
    print(f"Success! '{file_name}' has been generated.")
    print(df.head())



def main2():
    chi_values = [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]
    script_dir = os.path.dirname(os.path.abspath(__file__))

    for chi_val in chi_values:
        outdir = f"Data/chi_{str(float(chi_val)).replace('.', '_')}_64/args.json"
        outdir = os.path.join(script_dir, outdir)
        
        # Resolve relative paths gracefully
        if not os.path.exists(outdir):
            print(f"File not found at {outdir}")
            continue
            
        if os.path.exists(outdir):
            with open(outdir, 'r') as f:
                fipy_args = json.load(f)
                
        runtime = fipy_args["runtime"]
        dt = fipy_args["dt_const"]
        elapsed = fipy_args["elapsed"]
        duration = fipy_args["duration"]
        
        Rel_torence = fipy_args["rel_tol"]

        print(f"chi = {chi_val}, runtime = {runtime/60}, dt = {dt:.2e}, elapsed = {elapsed}, duration = {duration:.2e}, rel_tol = {Rel_torence:.2e}")

if __name__ == "__main__":
    generate_csv()
    # main2()