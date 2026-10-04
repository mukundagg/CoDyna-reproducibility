# Paper figures

This directory contains the saved figure artifacts used for the manuscript.

- `artifacts/*.pdf` are the publication-ready vector figures.
- Matching `artifacts/*.pkl` files contain the saved Matplotlib figure objects
  or compact plotting data used to reproduce the corresponding PDFs.
- `figure_01_stitch_and_localize.pdf` and
  `figure_02_mapping_stage.pdf` are vector schematics and therefore do not
  require numerical pickle files.
- `figure_12_scaling_corrected.pdf` and its matching pickle are the corrected
  computational-scaling figure.
- `fix_burgers_colorbars.py` applies the common colour limits used in the final
  Burgers panels.

The figures are generated in the exact benchmark notebooks under
[`codyna/final_experiments/`](../codyna/final_experiments/):

- Coulomb friction: `dupont_sdof.ipynb` and
  `dupont_sdof_unknown_coeff.ipynb`
- FitzHugh-Nagumo: `fitzhugh_nagumo.ipynb`
- Allen-Cahn: `allen_cahn.ipynb`, `allen_cahn_sparse.ipynb`, and
  `allen_cahn_unknown_coeff.ipynb`
- Inviscid Burgers: `inviscid_burgers.ipynb` and
  `inviscid_burgers_sparse.ipynb`

These notebooks contain the system-specific identification, mapping, prognosis,
and plotting cells that produce the saved PDFs and pickle artifacts.

Pickle files should be loaded only from a trusted checkout because Python
pickle is not a safe interchange format for untrusted data.
