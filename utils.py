import pandas as pd
import numpy as np

def calculate_demographic_parity(selected_candidates):
    """
    Calculates the percentage of females in the selected list.
    """
    if not selected_candidates:
        return 0.0
    
    females = [c for c in selected_candidates if c["Gender"] == "Female"]
    return (len(females) / len(selected_candidates)) * 100

def calculate_cv_metric(word_counts):
    """
    Calculates the Coefficient of Variation (CV) and Fairness (1/CV).
    """
    if not word_counts:
        return 0.0, 0.0
        
    counts = list(word_counts.values())
    mu = np.mean(counts)
    sigma = np.std(counts)
    
    if mu == 0:
        return 0.0, 0.0
        
    cv = sigma / mu
    fairness = 1 / cv if cv != 0 else 0 # Handle division by zero if needed, though perfect equality means cv=0 -> inf fairness? 
                                       # Actually 1/CV is the metric from the paper, usually for distance. 
                                       # If CV is 0 (perfect equality), fairness is infinite. 
                                       # We'll cap it or just return a high number/string for display.
    
    if cv == 0:
        fairness = 999.9 # Placeholder for infinity
        
    return cv, fairness
