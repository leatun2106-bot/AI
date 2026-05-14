import random
import math

def sd1(t, initial_T=1000.0, cooling_rate=0.95):
    """
    Schedule 1: Standard exponential cooling.
    t increases, T decreases.
    """
    return initial_T * (cooling_rate ** t)

def sd2(t, current_z, neighbor_z, initial_T=1000.0, cooling_rate=0.95, k=50.0):
    """
    Schedule 2: Base exponential cooling + additional energy.
    Additional energy is inversely proportional to the slope |z_current - z_neighbor|.
    """
    base_T = initial_T * (cooling_rate ** t)
    slope = abs(current_z - neighbor_z)
    
    # +1 ensures no division by zero when the slope is perfectly flat
    additional_energy = k / (slope + 1.0) 
    
    return base_T + additional_energy

def simulated_annealing(problem, schedule_type='sd1', max_t=1000):
    """
    Executes the SAS algorithm to find the maximum z-value.
    """
    current = problem.initial_state
    path = [current]
    
    for t in range(1, max_t + 1):
        neighbors = problem.get_neighbors(current)
        if not neighbors:
            break
            
        next_state = random.choice(neighbors)
        
        current_z = problem.get_value(current)
        next_z = problem.get_value(next_state)
        
        # Apply schedule
        if schedule_type == 'sd1':
            T = sd1(t)
        elif schedule_type == 'sd2':
            T = sd2(t, current_z, next_z)
        else:
            raise ValueError("Unsupported schedule_type. Use 'sd1' or 'sd2'.")
            
        # Terminate if temperature effectively reaches 0
        if T <= 1e-4:
            break
            
        # Since we want to MAXIMIZE z, a positive delta_E is an improvement
        delta_E = next_z - current_z
        
        if delta_E > 0:
            current = next_state
        else:
            # Probability to accept a worse state
            probability = math.exp(delta_E / T)
            if random.random() < probability:
                current = next_state
                
        path.append(current)
        
    return current, path