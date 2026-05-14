from problem import LocalSearchProblem
from search import simulated_annealing
import time

def run_experiment():
    print("Initializing state space from monalisa.jpg...")
    problem = LocalSearchProblem('monalisa.jpg')
    
    # --- Experiment with sd1 ---
    print("\n--- Running Simulated Annealing (Schedule 1) ---")
    start_time_sd1 = time.time()
    best_state_sd1, path_sd1 = simulated_annealing(problem, schedule_type='sd1', max_t=2000)
    time_sd1 = time.time() - start_time_sd1
    
    best_z_sd1 = problem.get_value(best_state_sd1)
    steps_sd1 = len(path_sd1)
    
    print(f"SD1 Best State (x, y): {best_state_sd1}")
    print(f"SD1 Best Z-Value:      {best_z_sd1}")
    print(f"SD1 Time steps:        {steps_sd1}")
    print(f"SD1 Running Time:      {time_sd1:.4f} seconds")

    # --- Experiment with sd2 ---
    print("\n--- Running Simulated Annealing (Schedule 2) ---")
    start_time_sd2 = time.time()
    best_state_sd2, path_sd2 = simulated_annealing(problem, schedule_type='sd2', max_t=2000)
    time_sd2 = time.time() - start_time_sd2
    
    best_z_sd2 = problem.get_value(best_state_sd2)
    steps_sd2 = len(path_sd2)
    
    print(f"SD2 Best State (x, y): {best_state_sd2}")
    print(f"SD2 Best Z-Value:      {best_z_sd2}")
    print(f"SD2 Time steps:        {steps_sd2}")
    print(f"SD2 Running Time:      {time_sd2:.4f} seconds")

    # --- Visualization ---
    print("\nRendering visualizations...")
    problem.visualize(path_sd1, title="Simulated Annealing Path - Schedule 1 (sd1)")
    problem.visualize(path_sd2, title="Simulated Annealing Path - Schedule 2 (sd2)")

if __name__ == "__main__":
    run_experiment()