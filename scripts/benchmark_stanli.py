"""Benchmark CmdStan (cmdstanpy) vs stanli on thresh-surv-gdd with the test data."""
import contextlib, io, json, shutil, sys, tempfile, time
from pathlib import Path

import cmdstanpy, numpy as np, stanli
import logging
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

REPO = Path(__file__).resolve().parents[1]
STAN = REPO / "src/phenosurv/stan/thresh-surv-gdd.stan"
DATA = json.load(open(REPO / "tests/data/testdata.json"))
TRUTH = json.load(open(REPO / "tests/data/testdata_truth.json"))
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
KW = dict(chains=4, seed=1)
PARS = ["T_base", "sigma", "Psi0_bar", "tau_psi0", "Psi0[1]", "Psi0[2]", "Psi0[3]"]

def quiet(f):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return f()

tmp = Path(tempfile.mkdtemp())
shutil.copy(STAN, tmp / STAN.name)

# --- compile ---
t = time.perf_counter()
cm = cmdstanpy.CmdStanModel(stan_file=tmp / STAN.name, force_compile=True)
cmd_compile = time.perf_counter() - t

t = time.perf_counter()
sm = stanli.Model(stan_file=str(STAN), data=DATA)
sl_compile = time.perf_counter() - t

# --- sample ---
cmd_times, sl_times = [], []
for r in range(REPS):
    t = time.perf_counter()
    cfit = quiet(lambda: cm.sample(data=DATA, iter_warmup=1000, iter_sampling=1000,
                                    show_progress=False, **KW))
    cmd_times.append(time.perf_counter() - t)
    t = time.perf_counter()
    sfit = quiet(lambda: sm.sample(warmup=1000, samples=1000, refresh=0,
                                   show_messages=False, **KW))
    sl_times.append(time.perf_counter() - t)

print(f"compile   cmdstan {cmd_compile:7.2f} s   stanli {sl_compile:7.3f} s")
print(f"sample    cmdstan {np.median(cmd_times):7.2f} s   stanli {np.median(sl_times):7.3f} s"
      f"   (median of {REPS}; all: {np.round(cmd_times,2)} vs {np.round(sl_times,3)})")

# --- agreement ---
cs = cfit.summary().loc[PARS]
ss = sfit.summary()
print("\nparam        truth   cmdstan mean (sd)   stanli mean (sd)")
for p in PARS:
    tv = TRUTH.get(p.split("[")[0])
    if isinstance(tv, list):
        tv = tv[int(p.split("[")[1][:-1]) - 1]
    s = sfit[p]
    print(f"{p:10s} {tv:8.1f}   {cs.loc[p,'Mean']:8.1f} ({cs.loc[p,'StdDev']:5.1f})"
          f"   {s.mean():8.1f} ({s.std():5.1f})")

print("\nstanli diagnose:\n", sfit.diagnose())
print("gq columns present in stanli fit:",
      sfit["pred_events"].shape, sfit["log_lik"].shape, sfit["forcings"].shape)
print("divergences cmdstan", cfit.divergences, " stanli", sfit.divergences)

# --- threaded reduce_sum path ---
td = dict(DATA, use_threading=1, grainsize=1)
smt = stanli.Model(stan_file=str(STAN), data=td, threads_per_chain=2)
print("\nreduce_sum lowered:", smt.reduce_sum_count, "fallbacks:", smt.reduce_sum_fallbacks)
t = time.perf_counter()
tf = quiet(lambda: smt.sample(warmup=1000, samples=1000, refresh=0, show_messages=False, **KW))
print(f"threaded stanli sample {time.perf_counter()-t:.3f} s; T_base mean {tf['T_base'].mean():.2f}")

# log density / gradient agreement at a fixed point via bridgestan-style check
q = sm.unconstrain({"T_base": 5.0, "Psi0_bar": 900.0, "z_psi0": [0.5, 1.0, -1.0],
                    "tau_psi0": 80.0, "sigma": 40.0})
lp, g = sm.log_prob_grad(q)
cl = cm.log_prob(params={"T_base": 5.0, "Psi0_bar": 900.0, "z_psi0": [0.5, 1.0, -1.0],
                         "tau_psi0": 80.0, "sigma": 40.0}, data=DATA, jacobian=True)
print("\nlp stanli", lp, " cmdstan", float(cl.iloc[0, 0]))
print("grad stanli", np.round(g, 6))
print("grad cmdstan", np.round(cl.iloc[0, 1:].to_numpy(dtype=float), 6))
