"""run_all.py - run every experiment in order with the same arguments, e.g.
   python run_all.py --energy-model analytic --seeds 42 43 --iters 50"""
import subprocess, sys
for s in ["exp_setups.py", "exp_ablation.py", "exp_scalability.py", "exp_energy_prediction.py",
          "exp_complexity.py", "exp_convergence.py"]:
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, s] + sys.argv[1:], check=True)
