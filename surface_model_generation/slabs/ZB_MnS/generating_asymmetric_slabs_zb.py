"""
Generate asymmetric slabs of zinc blende (ZB) MnS using pymatgen, for the
Miller indices that cannot form symmetric slabs (skipped in generating_symmetric_slabs_zb.py):
(1,1,1), (2,1,1) and (2,2,1), the same facet families as (1,-1,1), (1,-1,2) and (2,-2,1).

ZB lacks inversion symmetry, so the two surfaces of these slabs are different. The slabs are
cut without symmetrization, and every termination returned by SlabGenerator is kept. Each slab
is written in two variants needed by the later calculations:
  - central_fixed: a central region is fixed, both surfaces relax
  - half_fixed:    the upper half of the slab is fixed, only the lower surface relaxes
Polar slabs get the dipole correction (LDIPOL, IDIPOL = 3, DIPOL at the center of mass).

Each Miller index has a normal (size_1) and a larger (size_2) slab for convergence checks. The
fixed central region is CENTER_FIXED_SIZE (2.6 Å) in the normal slab and grows by half of the
added slab thickness in the larger slab, as in the symmetric slab scripts.

Outputs are written next to this script to
./asymmetric_slabs/<variant>/<h_k_l>-<termination index>/size_<1 or 2>;
the slab and vacuum thicknesses are recorded in slab_info.txt in each directory.

Based on eg_asymmetricSlab.ipynb.
"""

import sys
from pathlib import Path

from monty.serialization import loadfn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
OUTPUT_DIR = SCRIPT_DIR / "asymmetric_slabs"
INCAR_YAML = SCRIPT_DIR.parent / "incar_slabs_r2scan.yaml"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slabs import *

from pymatgen.core.surface import SlabGenerator
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer

INCAR_TAGS = loadfn(INCAR_YAML)

# (min_slab_size, min_vacuum_size) in Angstrom for size_1 and size_2 of each Miller index,
# taken from the slabs used in the r2SCAN calculations
SLAB_SIZES = {
    (1, 1, 1): [(17.0, 12.0), (23.0, 14.0)],
    (2, 1, 1): [(14.0, 12.0), (19.0, 14.0)],
    (2, 2, 1): [(16.0, 12.0), (19.0, 16.0)],
}

# Thickness (Å) of the fixed central region in the normal (size_1) central_fixed slabs
CENTER_FIXED_SIZE = 2.6

# location_fixed passed to construct_asymmetric_slabs for each variant
FIXED_VARIANTS = {
    "central_fixed": "center",
    "half_fixed":    "upper_half",
}


def slab_directory(variant: str, miller_index, slab_index: int, size: int) -> Path:
    """Output directory of one slab: <variant>/<h_k_l>-<index>/size_<size> (1 = normal slab, 2 = larger slab)."""
    h, k, l = miller_index
    return OUTPUT_DIR / variant / f"{h}_{k}_{l}-{slab_index+1:02d}" / f"size_{size}"


# ZB-MnS
contcar_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "ZB_MnS" / "CONTCAR"
structure = load_optimized_structure_info(str(contcar_path))
struct_mag_order = CollinearMagneticStructureAnalyzer(structure).ordering.value
# Temporarily label spin-down Mn as Fe2+ so that SlabGenerator keeps the AFM ordering;
# revert_species_replacement turns them back into Mn after the slabs are built.
# No effect for ZB-MnS: its CONTCAR/OUTCAR is ferromagnetic (FM), so no Mn is relabelled
structure = decorate_collinear_magnetic_structure(structure, {"Mn": 2, "Fe": False, "S": -2}, None, None, {"Mn2+": "Fe2+"})


# Generating the asymmetric slabs
for mi, sizes in SLAB_SIZES.items():

    slab_gens = [SlabGenerator(
                    initial_structure=structure,
                    miller_index=mi,
                    min_slab_size=min_slab_size,
                    min_vacuum_size=min_vacuum_size,
                    lll_reduce=True,
                    center_slab=True)
                 for min_slab_size, min_vacuum_size in sizes]

    # The fixed central region of the larger slab grows by half of its added thickness
    slab_thicknesses = [calc_single_surface_slab_parameters(gen.get_slabs()[0])["Total slab thickness"] for gen in slab_gens]
    center_fixed_sizes = [CENTER_FIXED_SIZE + 0.5*(thickness - slab_thicknesses[0]) for thickness in slab_thicknesses]

    for size, (slab_gen, center_fixed_size) in enumerate(zip(slab_gens, center_fixed_sizes), start=1):
        for variant, location_fixed in FIXED_VARIANTS.items():

            asymmetric_slabs = construct_asymmetric_slabs(slab_gen,
                                                          location_fixed=location_fixed,
                                                          center_fixed_size=center_fixed_size)

            for slab_index, asymmetric_slab in enumerate(asymmetric_slabs):
                if struct_mag_order == 'AFM':
                    revert_species_replacement(asymmetric_slab, {"Mn2+": "Fe2+"})

                slab_parameters = calc_single_surface_slab_parameters(asymmetric_slab)

                directory = slab_directory(variant, mi, slab_index, size)
                directory.mkdir(parents=True, exist_ok=True)

                incar = INCAR_TAGS.copy()

                if asymmetric_slab.is_polar():
                    incar = add_dipole_tags_incar(asymmetric_slab, incar)

                asymmetric_slab.sort()

                generate_vasp_inputs(asymmetric_slab, directory, "r2SCAN", incar)

                generate_slab_info_file(asymmetric_slab, directory, 'slab_info.txt', slab_parameters=slab_parameters)
