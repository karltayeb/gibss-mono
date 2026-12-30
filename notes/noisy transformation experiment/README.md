# Noisy transformation experiment

The runs behind `../noisy transformation em vs collapsed.md`.

- `experiment.py SE_KIND SE_LEVEL SEED OUTDIR [SCENARIO]` fits one simulated data set with
  the collapsed, EM, naive and oracle fits and writes a JSON file to OUTDIR.
- `grid.txt` lists the 27 runs (`SCENARIO SE_KIND SE_LEVEL SEED` per line). The report ran
  them three at a time, about 40 minutes on 11 cores.
- `analyze.py OUTDIR` prints the tables.
- `warm.py [OUT.json]` restarts EM from the collapsed fit on four of the data sets.
