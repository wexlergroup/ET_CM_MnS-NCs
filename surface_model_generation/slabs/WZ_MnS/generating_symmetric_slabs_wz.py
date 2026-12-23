"""
Generate symmetric slabs of magnetically distinct Miller indices (max index 1)
for wurtzite (WZ) MnS using pymatgen. Only the l = 0 facets, (1,0,0) and (1,1,0), form
symmetric slabs, and all their terminations are kept.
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


def write_slab(slab, directory: Path) -> None:
    """Revert the AFM labels, check the slab is symmetric, and write its VASP inputs and slab_info.txt."""
    if struct_mag_order == 'AFM':
        revert_species_replacement(slab, {"Mn2+": "Fe2+"})

    if not slab.is_symmetric():
        raise ValueError(f"The {slab.miller_index} slab is not symmetric; use generating_asymmetric_slabs_wz.py instead.")

    slab_parameters = calc_single_surface_slab_parameters(slab)

    directory.mkdir(parents=True, exist_ok=True)

    incar = INCAR_TAGS.copy()

    if slab.is_polar():
        incar = add_dipole_tags_incar(slab, incar)

    generate_vasp_inputs(slab, directory, "r2SCAN", incar)

    generate_slab_info_file(slab, directory, 'slab_info.txt', slab_parameters=slab_parameters)


# WZ-MnS
contcar_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "WZ_MnS" / "CONTCAR"
structure = load_optimized_structure_info(str(contcar_path))
struct_mag_order = CollinearMagneticStructureAnalyzer(structure).ordering.value
# Temporarily label spin-down Mn as Fe2+ so that SlabGenerator keeps the AFM ordering;
# revert_species_replacement turns them back into Mn after the slabs are built
structure = decorate_collinear_magnetic_structure(structure, {"Mn": 2, "Fe": False, "S": -2}, None, None, {"Mn2+": "Fe2+"})


# Low-index (h, k, l <= 1) magnetically distinct Miller indices with l = 0
distinct_mi = get_magnetic_symmetrically_distinct_miller_indices(structure, structure.site_properties['magmom'], 1)
symmetric_mi = [mi for mi in distinct_mi if mi[2] == 0]

print(f"Symmetric slabs for {symmetric_mi}")

for dis_mi in symmetric_mi:

    slab_gen = SlabGenerator(
            initial_structure=structure,
            miller_index=dis_mi,
            min_slab_size=(15.60+2.60),
            min_vacuum_size=13.00,
            lll_reduce=True,
            center_slab=True)

    # Cut without symmetrize=True: labelling spin-down Mn as Fe2+ breaks the symmetry that
    # symmetrize=True looks for, so it finds no (1,0,0) slab. The (1,0,0) and (1,1,0) slabs cut
    # this way are already symmetric (checked in write_slab), and all terminations are kept.
    slabs = construct_asymmetric_slabs(slab_gen, location_fixed="center", center_fixed_size=2.60)

    for slab_index, slab in enumerate(slabs):
        write_slab(slab, slab_directory(slab.miller_index, slab_index, size=1))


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

    larger_slabs = construct_asymmetric_slabs(larger_slab_gen, location_fixed="center",
                                              center_fixed_size=(2.60+0.5*slabs_magnification*slab_gen._proj_height))

    for larg_slab_index, larg_slab in enumerate(larger_slabs):
        write_slab(larg_slab, slab_directory(larg_slab.miller_index, larg_slab_index, size=2))
