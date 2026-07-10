# Central configuration for the Nigerian SME Credit Risk project. 

# 1. Reproducibility - controls all randon sampling across the entire pipeline. 
# Change this to get a different but equally valid synthetic portfolio. 
RANDOM_SEED = 42

# Portfolio size. Increase this for a larger dataset, decrease for faster iteration during development. 
N_COMPANIES =10_000

# File paths. Update if you move files or rename. 
DB_PATH = "../data/nigerian_sme_credit.db"
CSV_PATH = "../data/sme_features.csv"

# Default rate target - used by the underwriting engine's binary seatch calibration in Notebook 1. 
TARGET_DEFAULT_RATE = 0.09
