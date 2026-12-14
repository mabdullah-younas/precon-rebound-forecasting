"""
config.py
---------
Shared configuration and constants for the PRECON analysis pipeline.
Edit HOUSE_DIR to point at your local data directory.
"""

import os

# Path to the directory containing House*.csv files
HOUSE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "precon-house-1-42")

# Sampling frequency (samples per hour)
FREQ = 6   # 10-minute intervals

# Output directory for saved results / pickled models
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
