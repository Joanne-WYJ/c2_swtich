# Chapter 2 Formation Reconfiguration — Program Foundation

This repository stages the Chapter 2 planning and trajectory code for a future Linux/Isaac Sim study.

**Current scope:** a CPU-based Python reference simulator and its formation-planning comparison tools. This repository does not yet contain an Isaac Sim USD scene, Isaac Sim extension, or simulator adapter, and no Isaac Sim result is claimed.

## Contents

- `frozen/V10.19-R1-D-frozen.zip` — the source snapshot used by the existing numerical runs. Its SHA-256 is `2a631b777eaff852933bf9e0eaad54106eb3df7947164769938470191dcf1048`.
- `comparison/` — runners and local mechanism adapters for the formation planner, replay and matched-window comparisons, metrics, and archive verification.
- `requirements.txt` — pinned dependencies for the existing Python reference workflow.
- `docs/isaac-sim-porting.md` — a source map and integration boundary for the upcoming Linux/Isaac Sim work.

The reference task uses five fixed-role UAVs in a constrained inspection corridor. Its planning pipeline includes finite-range obstacle sensing, local clearance profiles, member-specific formation candidates, configuration-graph search, multi-stage trajectory generation, rolling replanning, trajectory certification, and closed-loop metric collection. The comparison adapters share the reference planner front end; their paper mechanisms are not full reimplementations of the cited systems.

## Linux reference environment

The recorded reference environment used Python 3.12.7, NumPy 2.3.4, SciPy 1.17.0, and Matplotlib 3.10.7. Create an isolated environment and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the frozen-source archive and its inherited file fingerprints:

```bash
python -B comparison/verify.py --frozen frozen/V10.19-R1-D-frozen.zip
```

Run the existing Python CPU simulation (this does not launch Isaac Sim):

```bash
python -B comparison/run_experiment.py live \
  --frozen frozen/V10.19-R1-D-frozen.zip \
  --out results/linux_reference \
  --execution event --case original --method D --seed 42
```

Run output is written below `results/`, which is excluded from Git so large logs and NPZ trajectories stay out of the source repository. Use a distinct `--out` directory for each run.

## Isaac Sim status

Isaac Sim must be installed separately in the supported Linux environment. Keep its Python/Kit dependencies separate from the pinned reference requirements unless the selected Isaac Sim release explicitly supports that environment. The planned adapter boundary is documented in [`docs/isaac-sim-porting.md`](docs/isaac-sim-porting.md).
