# APSBO task offloading in cloud computing – Python implementation

Pipeline (manuscript Fig. 2):
1. **Cloud model** (Sec. 3) – PMs, VMs and tasks; execution- and transmission-time matrices,
   EST/EFT, priority, reliability and CPU cost (`cloud_env.py`).
2. **Energy prediction** (Sec. 4.1.1, 5.7) – Bi-LSTM, 2×BiLSTM(64) → Dense(32, ReLU) → Dropout(0.2)
   → Dense(1); Adam 1e-3, batch 32, 100 epochs, 90:10 split, 10 time steps (`energy_predictor.py`).
3. **Task scheduling** (Sec. 4.1) – SWWPA (WWPA + SOA) maximising the equal-weight, min-max
   normalised 9-term fitness of Eq. 19 (`optimizers.py`, `pipeline.py`).
4. **LCM** (Sec. 4.2) – load, power, bandwidth, memory and energy per PM; PMs above the
   normalised threshold 0.9 are overloaded, below 0.3 underloaded.
5. **Offloading** (Sec. 4.3) – APSBO (APO + SBOA) moves tasks from overloaded PMs to VMs on
   other PMs, minimising Eq. 27.

## Install and run
```bash
pip install -r requirements.txt
python exp_setups.py                       # Sec. 5.4  Setups 1-4, data size 100-500 KB
python exp_ablation.py                     # Sec. 5.5  APO vs SBOA vs APSBO, 100-500 tasks
python exp_scalability.py                  # Sec. 5.6  tasks / VMs / PMs
python exp_energy_prediction.py            # Sec. 5.7  Bi-LSTM MSE vs number of tasks
python exp_complexity.py                   # Sec. 5.8  time, memory, ms/task
python exp_convergence.py                  # convergence curves
python run_all.py --seeds 42 43 44         # everything (common options only)
```
Common options: `--pop 30 --iters 100 --seeds 42 43 44 45 46 --energy-model bilstm|analytic
--lstm-epochs 100 --out results`. Without TensorFlow, `--energy-model analytic` uses the linear
power model P = P_idle + (P_max − P_idle)·u instead of the Bi-LSTM.

Every experiment writes `raw_runs.csv`, `<metric>_mean.csv`, `<metric>_sd.csv` (rows = x value,
columns = methods) and one figure per metric (mean ± SD over seeds) as PNG (300 dpi) and SVG.

## Methods compared
All offloading methods start from the same SWWPA schedule:
`No offloading`, `Random offloading`, `APO`, `SBOA`, `APSBO` (proposed).
GWO-GA, HWACOA, CMADRL and TSMCO are **not** implemented; add them as functions with the
signature `f(fitness, dim, pop, iters, seed, x0)` in `optimizers.OPTIMIZERS` to include them.

## Implementation choices to describe in the paper
- **Encoding**: continuous vectors in [0,1]; scheduling → `floor(x·n_VM)`; offloading → 0 = keep
  the task, k = move to the k-th VM on a non-overloaded PM.
- **LCM threshold**: LCM values are min-max normalised across PMs before applying 0.3 / 0.9.
- **Offloading fitness (Eq. 27)**: mean of max-over-PMs load, power, bandwidth and memory
  (normalised by capacity × pre-offloading makespan) and total energy incl. migration energy.
- **APSBO**: APO foraging/dormancy unchanged; APO reproduction fused with the SBOA hunting
  step (weight 0.5); SBOA escape step applied as local refinement with probability 0.5.
- **Energy units**: energy is in joules from a power model in watts × seconds, so values are in
  the kJ range for hundreds of tasks.
- **Bi-LSTM data**: a synthetic simulator trace unless you pass a real trace
  (`--trace file.csv` with machine_id, timestamp, cpu_util, mem_util, exec_time, energy).
