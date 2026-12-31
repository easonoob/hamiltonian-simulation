# When error detection beats error mitigation in Hamiltonian simulation

Code for reproducing the numerical experiments, figures and tables in the paper _"When error detection beats error mitigation in Hamiltonian simulation"_ ([arXiv:2612.49029](https://arxiv.org/abs/2612.49029)).

## Run

Python 3.12 is recommended.

```bash
pip install -r requirements.txt
python main.py
```

This runs the full simulation and generates all 16 figures, numerical data and six tables in `results/paper/`. The full run is very computationally intensive.

```bash
python main.py --workers 4
python main.py --profile smoke
python main.py --out my_results
```

The smoke profile uses smaller experiment grids. Use a separate output directory for each profile or configuration.

## Files

- `code/benchmark/`: simulations, experiment design, analysis and plotting
- `code/*.json`: experiment configurations
- `results/paper/figures/`: figures (PDF)
- `results/paper/data/`: underlying figure data
- `results/paper/tables/`: numerical tables

Please cite the associated paper if you use this code or its results.