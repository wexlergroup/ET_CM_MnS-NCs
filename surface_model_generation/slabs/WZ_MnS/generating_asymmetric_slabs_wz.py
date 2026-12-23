"""
Generate asymmetric slabs of the low-index (h, k, l <= 1) Miller indices with l != 0 for 
wurtzite (WZ) MnS using pymatgen: (1,1,1), (1,0,1) and (0,0,1).
The l = 0 facets (1,0,0) and (1,1,0) form symmetric slabs; see generating_symmetric_slabs_wz.py.

WZ lacks inversion symmetry, so the two surfaces of these slabs are different. The slabs are
cut without symmetrization, and every termination returned by SlabGenerator is kept. Each slab
is written in two variants needed by the later calculations:
  - central_fixed: a central region is fixed, both surfaces relax
  - half_fixed:    the upper half of the slab is fixed, only the lower surface relaxes
Polar slabs get the dipole correction (LDIPOL, IDIPOL = 3, DIPOL at the center of mass).

For each Miller index, slabs are generated in two sizes (a normal one and a larger one) for
convergence checks, sized as in generating_symmetric_slabs_wz.py: the fixed central region is
CENTER_FIXED_SIZE (2.6 Å) in the normal slab and grows by half of the added thickness in the
larger slab. Outputs are written next to
this script to ./asymmetric_slabs/<variant>/<h_k_l>-<termination index>/size_<1 or 2>;
the slab and vacuum thicknesses are recorded in slab_info.txt in each directory.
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
from mag_symm_miller_indices import *

from pymatgen.core.surface import SlabGenerator, get_d
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer

INCAR_TAGS = loadfn(INCAR_YAML)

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


# WZ-MnS
contcar_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "WZ_MnS" / "CONTCAR"
structure = load_optimized_structure_info(str(contcar_path))
struct_mag_order = CollinearMagneticStructureAnalyzer(structure).ordering.value
# Temporarily label spin-down Mn as Fe2+ so that SlabGenerator keeps the AFM ordering;
# revert_species_replacement turns them back into Mn after the slabs are built
structure = decorate_collinear_magnetic_structure(structure, {"Mn": 2, "Fe": False, "S": -2}, None, None, {"Mn2+": "Fe2+"})


# Low-index (h, k, l <= 1) magnetically distinct Miller indices with l != 0
distinct_mi = get_magnetic_symmetrically_distinct_miller_indices(structure, structure.site_properties['magmom'], 1)
asymmetric_mi = [mi for mi in distinct_mi if mi[2] != 0]

print(f"Asymmetric slabs for {asymmetric_mi}")

for mi in asymmetric_mi:

    slab_gen = SlabGenerator(
            initial_structure=structure,
            miller_index=mi,
            min_slab_size=(15.60+2.60),
            min_vacuum_size=13.00,
            lll_reduce=True,
            center_slab=True)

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
                                    miller_index=mi,
                                    min_slab_size=(15.60+2.60+slabs_magnification*slab_gen._proj_height),
                                    min_vacuum_size=(13.00+vacuum_magnification*slab_gen._proj_height),
                                    lll_reduce=True,
                                    center_slab=True)

    center_fixed_sizes = (CENTER_FIXED_SIZE, CENTER_FIXED_SIZE + 0.5*slabs_magnification*slab_gen._proj_height)

    for size, (generator, center_fixed_size) in enumerate(zip((slab_gen, larger_slab_gen), center_fixed_sizes), start=1):
        for variant, location_fixed in FIXED_VARIANTS.items():

            asymmetric_slabs = construct_asymmetric_slabs(generator,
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
