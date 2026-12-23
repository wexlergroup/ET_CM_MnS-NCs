"""
Generate symmetric slabs of magnetically distinct Miller indices (max index 2)
for zinc blende (ZB) MnS using pymatgen.
"""

import sys
from pathlib import Path

from monty.serialization import loadfn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
OUTPUT_DIR = SCRIPT_DIR / "symmetric_slabs"
INCAR_YAML = SCRIPT_DIR.parent / "incar_slabs_r2scan.yaml"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slabs import *
from mag_symm_miller_indices import *

from pymatgen.core.surface import SlabGenerator, get_d
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer

INCAR_TAGS = loadfn(INCAR_YAML)


def slab_directory(miller_index, slab_index: int, size: int) -> Path:
    """Output directory of one slab: <h_k_l>-<index>/size_<size> (1 = normal slab, 2 = larger slab)."""
    h, k, l = miller_index
    return OUTPUT_DIR / f"{h}_{k}_{l}-{slab_index+1:02d}" / f"size_{size}"


# ZB-MnS
contcar_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "ZB_MnS" / "CONTCAR"
structure = load_optimized_structure_info(str(contcar_path))
struct_mag_order = CollinearMagneticStructureAnalyzer(structure).ordering.value
# Temporarily label spin-down Mn as Fe2+ so that SlabGenerator keeps the AFM ordering;
# revert_species_replacement turns them back into Mn after the slabs are built.
# No effect for ZB-MnS: its CONTCAR/OUTCAR is ferromagnetic (FM), so no Mn is relabelled
structure = decorate_collinear_magnetic_structure(structure, {"Mn": 2, "Fe": False, "S": -2}, None, None, {"Mn2+": "Fe2+"})


# Generating the single surface slabs
distinct_mi = get_magnetic_symmetrically_distinct_miller_indices(structure, structure.site_properties['magmom'], 2)

print(len(distinct_mi))

incar = INCAR_TAGS.copy()

for dis_mi in distinct_mi:

    slab_gen = SlabGenerator(
            initial_structure=structure,
            miller_index=dis_mi,
            min_slab_size=(15.60+2.60),
            min_vacuum_size=13.00,
            lll_reduce=True,
            center_slab=True)

    # Skip the Miller indices for which symmetric slabs cannot be made,
    # e.g. (1,1,1), (2,1,1) and (2,2,1), the same facet families as (1,-1,1), (1,-1,2) and (2,-2,1)
    if len(slab_gen.get_slabs(symmetrize=True)) == 0:
        print(f"Skip {dis_mi}: no symmetric slab can be made")
        continue

    original_polarity = slab_gen.get_slabs()[0].is_polar()

    slabs = construct_single_surface_slabs(slab_gen, 2.60)

    for slab_index, slab in enumerate(slabs):
        if struct_mag_order == 'AFM':
            revert_species_replacement(slab, {"Mn2+": "Fe2+"})

        slab_parameters = calc_single_surface_slab_parameters(slab)

        directory = slab_directory(slab.miller_index, slab_index, size=1)
        directory.mkdir(parents=True, exist_ok=True)

        generate_vasp_inputs(slab, directory, "r2SCAN", incar)

        generate_slab_info_file(slab, directory, 'slab_info.txt', slab_parameters=slab_parameters)

        # Keep only the first termination of a non-polar facet. This assumes its other
        # terminations are equivalent, which holds for the facets here but not in general
        # (e.g. the two different non-polar terminations of WZ (1,0,0))
        if len(slabs) > 1 and original_polarity == False:
            break


    # Larger slabs for the size convergence check: the slab is thickened by
    # slabs_magnification * (projected height of the oriented unit cell), and the fixed
    # central region grows by half of that added thickness
    num_layers_ouc = round(slab_gen._proj_height / get_d(slab_gen.get_slabs()[0]))

    slabs_magnification = 1

    vacuum_magnification = 1

    if num_layers_ouc == 1 and slabs_magnification < 4:
        slabs_magnification = 4

    elif num_layers_ouc == 2 and slabs_magnification < 2:
        slabs_magnification = 2

    larger_slab_gen = SlabGenerator(initial_structure=structure,
                                    miller_index=dis_mi,
                                    min_slab_size=(15.60+2.60+slabs_magnification*slab_gen._proj_height),
                                    min_vacuum_size=(13.00+vacuum_magnification*slab_gen._proj_height),
                                    lll_reduce=True,
                                    center_slab=True)

    larger_slabs = construct_single_surface_slabs(larger_slab_gen, (2.60+0.5*slabs_magnification*slab_gen._proj_height))

    for larg_slab_index, larg_slab in enumerate(larger_slabs):
        if struct_mag_order == 'AFM':
            revert_species_replacement(larg_slab, {"Mn2+": "Fe2+"})

        larg_slab_parameters = calc_single_surface_slab_parameters(larg_slab)

        larg_directory = slab_directory(larg_slab.miller_index, larg_slab_index, size=2)
        larg_directory.mkdir(parents=True, exist_ok=True)

        generate_vasp_inputs(larg_slab, larg_directory, "r2SCAN", incar)

        generate_slab_info_file(larg_slab, larg_directory, 'slab_info.txt', slab_parameters=larg_slab_parameters)

        if len(larger_slabs) > 1 and original_polarity == False:
            break
