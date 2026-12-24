# ET_CM_MnS-NCs

This repository contains the data and Python scripts used for analyzing the results of the study *Equilibrium Thermochemistry and Crystallographic Morphology of Manganese Sulfide Nanocrystals*, as presented in the associated research publication.

<p align="center">
  <img src="docs/graphical_abstract.png" alt="Graphical abstract" width="700">
</p>

## Repository Structure
```
ET_CM_MnS-NCs/
├── r2SCAN_optimized_MnS_polymorphs/   # r2SCAN-optimized bulk RS, WZ and ZB MnS (CONTCAR, OUTCAR)
├── src/                               # Helper modules
│   ├── slabs.py                       #   slab construction and VASP input generation
│   ├── wedges.py                      #   wedge construction
│   └── mag_symm_miller_indices.py     #   symmetrically distinct Miller indices of magnetic structures
├── surface_model_generation/          # Example scripts for building surface models
│   ├── slabs/                         #   symmetric and asymmetric slabs of RS, WZ and ZB MnS
│   └── wedges/                        #   wedges of WZ and ZB MnS
└── result_analysis_visualization/     # Data, notebooks and figures of the analyses
    ├── DFT_methods_benchmarking/      #   lattice constants, reaction enthalpies, DFT+U surface energies
    ├── MnS_polymorphs_phase_transition/
    ├── extract_bulk_energy_from_slabs/
    ├── surface_model_convergence/
    ├── surface_energies/              #   surface energies of RS, WZ and ZB MnS
    └── Wulff_constructions/           #   Wulff shapes and the RS-MnS quasi-spherical analysis
```

## Prepare Python Environment
To reproduce the figures and analyses:
1. Clone the repository to your local machine and navigate into it:
    ```bash
    git clone https://github.com/wexlergroup/ET_CM_MnS-NCs.git
    cd ET_CM_MnS-NCs
    ```
2. Ensure you have Python>=3.10 installed
3. Create a virtual environment
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    ```
4. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
5. Run the Jupyter notebooks and scripts in `result_analysis_visualization/` and `surface_model_generation/`.

## References
- Preprint: [arXiv:2603.05420](https://arxiv.org/abs/2603.05420) (DOI: [10.48550/arXiv.2603.05420](https://doi.org/10.48550/arXiv.2603.05420))
- Peer-reviewed publication: coming soon
