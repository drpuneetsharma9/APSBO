"""
config.py - all settings for the APSBO task-offloading pipeline (Table 2 and Section 5).
Edit here or override from the command line of each experiment script.
"""

# ---------------------------------------------------------------- optimisers (Table 2)
POP_SIZE = 30            # number of candidate solutions
MAX_ITER = 100           # maximum number of optimisation iterations
LB, UB = 0.0, 1.0        # search-space bounds
GLOBAL_SEARCH = 0.5      # controls global search behaviour
LOCAL_SEARCH = 0.5       # controls local search behaviour
SKILL_FACTOR = 0.5       # influence of skill-based (SOA) operations in SWWPA
STEP_SCALE = 0.01        # magnitude of solution updates (perturbation)
P_EXPLORE = 0.7          # probability of exploring new solutions
P_REFINE = 0.5           # probability of refining existing solutions
APO_PF_MAX = 0.1         # APO: maximum proportion of dormancy / reproduction
APO_NP = 1               # APO: neighbour pairs

# ---------------------------------------------------------------- PM load thresholds
UNDERLOAD_THR = 0.3      # normalised LCM below this  -> underloaded PM
OVERLOAD_THR = 0.9       # normalised LCM above this  -> overloaded PM (offloading triggered)
MAX_OFFLOAD_FRAC = 0.2   # at most this fraction of tasks is offloaded in one decision

# ---------------------------------------------------------------- cloud environment
SETUPS = {               # Section 5.4
    "Setup-1": dict(n_vm=10, n_pm=4),
    "Setup-2": dict(n_vm=20, n_pm=10),
    "Setup-3": dict(n_vm=30, n_pm=15),
    "Setup-4": dict(n_vm=15, n_pm=7),
}
DATA_SIZES_KB = [100, 200, 300, 400, 500]
N_TASKS = 200
TASK_LENGTH_MI = (1000, 20000)
VM_MIPS = (500, 2500)
VM_MEM_GB = (1, 8)
VM_BW_MBPS = (100, 1000)
PM_P_IDLE_W = (70, 100)
PM_P_MAX_W = (200, 300)
P_MIGRATION_W = 10.0     # power of data migration (offloading transfer)

# ---------------------------------------------------------------- Bi-LSTM (Section 5.7)
LSTM_TIMESTEPS = 10
LSTM_UNITS = 64
LSTM_DENSE = 32
LSTM_DROPOUT = 0.2
LSTM_LR = 1e-3
LSTM_BATCH = 32
LSTM_EPOCHS = 100
LSTM_SPLIT = 0.9

# ---------------------------------------------------------------- experiments
SEEDS = [42, 43, 44, 45, 46]          # independent runs -> mean +- SD
OUT_DIR = "results"
