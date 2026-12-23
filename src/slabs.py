"""
Helper functions for building surface slab models from bulk structures and writing their VASP inputs.
"""

import os
import numpy as np

from pymatgen.core.structure import Structure, Species, Element
from pymatgen.core.surface import SlabGenerator, Slab, get_d, center_slab, get_slab_regions
from pymatgen.io.vasp.outputs import Outcar
from pymatgen.io.vasp.sets import MPRelaxSet, MPScanRelaxSet
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer


# ----------------------------------------------------------------------------
# Bulk structure and magnetic ordering
# ----------------------------------------------------------------------------


def load_optimized_structure_info(contcar: str) -> Structure:
    """
    Load a relaxed structure from a CONTCAR and attach the magnetic moments and charges from
    the OUTCAR in the same folder.

    Args:
        contcar: Path to the CONTCAR file; the OUTCAR is expected at the same path with
                 "CONTCAR" replaced by "OUTCAR"

    Returns:
        structure: Pymatgen Structure with the site properties 'magmom' and 'charge'
                   (total per-site values from the OUTCAR)

    Raises:
        FileNotFoundError: If the OUTCAR is not found next to the CONTCAR
    """
        
    structure = Structure.from_file(contcar)

    outcar_path = contcar.replace("CONTCAR", "OUTCAR")

    if not os.path.exists(outcar_path):
        raise FileNotFoundError(f"The OUTCAR file does not exist in the same folder of CONTCAR. Please check it.")

    else:
        outcar = Outcar(outcar_path)

        magmoms = outcar.magnetization 
        charges = outcar.charge

        total_magmoms = []
        total_charges = []

        for magmom, charge in zip(magmoms, charges):
            tot_magmom = magmom['tot']
            tot_charge = charge['tot']

            total_magmoms.append(tot_magmom)
            total_charges.append(tot_charge)

        structure.add_site_property('magmom', total_magmoms)
        structure.add_site_property('charge', total_charges)

    return structure


def decorate_collinear_magnetic_structure(structure: Structure, 
                                          oxidation_state_by_element: dict[str, int | bool] | None = None,
                                          oxidation_state_by_site: list[float] | None = None,
                                          magnetic_order: str | None = None, 
                                          species_replace_dic: dict[str, str] = {}) -> Structure:
    """
    Add oxidation states to a structure and, for an AFM structure, relabel the spin-down sites
    as another species so that SlabGenerator keeps the magnetic ordering when cutting slabs.

    The structure is modified in place. After the slabs are built, revert_species_replacement
    turns the relabelled species back.

    Args:
        structure: Pymatgen Structure with the site property 'magmom'
        oxidation_state_by_element: Oxidation state of each element, e.g. {"Mn": 2, "S": -2};
                                    used if given, otherwise oxidation_state_by_site is used
        oxidation_state_by_site: Oxidation state of each site (optional)
        magnetic_order: Magnetic ordering ('FM', 'AFM', ...); determined with
                        CollinearMagneticStructureAnalyzer if None
        species_replace_dic: Species of the spin-down sites to relabel and their new labels,
                             e.g. {"Mn2+": "Fe2+"}; only sites with magmom < -0.5 are relabelled

    Returns:
        structure: The decorated structure (the same object as the input)
    """
    
    if oxidation_state_by_element != None:
        structure.add_oxidation_state_by_element(oxidation_state_by_element)
    
    elif oxidation_state_by_site != None:
        structure.add_oxidation_state_by_site(oxidation_state_by_site)

    if magnetic_order == None:
        col_mag_analyzer = CollinearMagneticStructureAnalyzer(structure)
        magnetic_order = col_mag_analyzer.ordering.value

    if magnetic_order == 'AFM':
        for i, site in enumerate(structure):
            if site.species_string in species_replace_dic.keys() and site.properties['magmom'] < -0.5:
                structure[i] = species_replace_dic[site.species_string]

    return structure


def revert_species_replacement(slab: Slab, species_replace_dic: dict[str, str] = {}) -> None:
    
    """
    Turn the species relabelled by decorate_collinear_magnetic_structure back into the original
    species, after cutting slabs from an antiferromagnetic bulk structure.

    The slab is modified in place.

    Args:
        slab: Pymatgen Slab (or Structure) cut from the relabelled bulk structure
        species_replace_dic: The same mapping passed to decorate_collinear_magnetic_structure,
                             original species -> relabelled species, e.g. {"Mn2+": "Fe2+"}

    Returns:
        None
    """

    for i, site in enumerate(slab):
        for origin_species, replaced_species in species_replace_dic.items():
            if site.species_string == replaced_species:
                slab[i] = origin_species

    return None


# ----------------------------------------------------------------------------
# Output directories
# ----------------------------------------------------------------------------


def construct_directory_name(top_level_directory: str, sec_level_directory: str, **kwargs) -> str:
    """
    Build an output directory path under the current working directory.

    Args:
        top_level_directory: First directory level, relative to the current working directory
        sec_level_directory: Second directory level
        **kwargs: Further directory levels, appended in the given order; empty values are skipped

    Returns:
        directory_saving_outputs: Absolute path of the output directory (not created)
    """

    cwd_path = os.getcwd()
    directory_saving_outputs = os.path.join(cwd_path, top_level_directory, sec_level_directory)

    for value in kwargs.values():
        if value:
            directory_saving_outputs = os.path.join(directory_saving_outputs, value)

    return directory_saving_outputs


# ----------------------------------------------------------------------------
# Slab geometry and information
# ----------------------------------------------------------------------------


def calc_projection_height_on_plane(lattice_matrix: np.ndarray, ndigits: int = 2) -> float:
    """
    Calculate the height of a cell along the normal of its a-b plane, i.e. the projection of the
    c lattice vector onto the surface normal of a slab.

    Args:
        lattice_matrix: 3x3 lattice matrix with the lattice vectors a, b and c as rows
        ndigits: Number of decimal places to round the height to (default=2)

    Returns:
        proj_length: Projected height in Angstroms
    """

    # Get lattice vectors
    a = lattice_matrix[0]
    b = lattice_matrix[1]
    c = lattice_matrix[2]

    # Calculate normal vector of a-b plane, i.e., the normal vector of the (hkl) surface
    n = np.cross(a, b)
    n = n / np.linalg.norm(n)  # normalize

    # Calculate projection length
    proj_length = round(abs(np.dot(c, n)), ndigits)

    return proj_length


def calc_single_surface_slab_parameters(slab: Slab, ndigits: int = 2) -> dict:
    """
    Calculate the layer spacing, thicknesses and vacuum of a slab.

    The slab thickness is measured from the lowest to the highest atom of the slab region, and the
    fixed thickness from the lowest to the highest atom whose selective dynamics is (F, F, F).

    Args:
        slab: Pymatgen Slab
        ndigits: Number of decimal places to round the projected heights to (default=2)

    Returns:
        slab_parameters: Dictionary with the keys "Interlayer distance", "Projected height of ouc",
                         "Number of layers in ouc", "Vacuum thickness", "Total slab thickness",
                         "Fixed slab thickness" and "Relaxed slab thickness" (lengths in Angstroms;
                         ouc = oriented unit cell)
    """

    slab_parameters = {}

    ouc_lattice_z = calc_projection_height_on_plane(slab.oriented_unit_cell.lattice.matrix, ndigits)
    d_layers = get_d(slab)
    num_layers_in_ouc = round(ouc_lattice_z/d_layers)

    slab_lattice_z = calc_projection_height_on_plane(slab.lattice.matrix, ndigits)

    slab_bottom_atom_frac_z, slab_top_atom_frac_z = get_slab_regions(slab)[0]

    slab_thickness = round((slab_top_atom_frac_z - slab_bottom_atom_frac_z) * slab_lattice_z, 2)

    vacuum_thickness = round(slab_lattice_z - slab_thickness, 2)

    fixed_sites = []

    for site in slab.sites:
        if "selective_dynamics" in site.properties.keys():
            if np.array_equal(site.properties["selective_dynamics"], np.array([False, False, False])):
                fixed_sites.append(site.c)

    fixed_sites_frac_z = tuple(sorted(fixed_sites))

    if len(fixed_sites_frac_z) == 0:
        slab_fixed_thickness = 0

    else:
        slab_fixed_frac_z = fixed_sites_frac_z[-1] - fixed_sites_frac_z[0]
        slab_fixed_thickness = round(slab_fixed_frac_z * slab_lattice_z, 2)

    slab_relaxed_thickness = round(slab_thickness - slab_fixed_thickness, 2)

    slab_parameters["Interlayer distance"] = d_layers
    slab_parameters["Projected height of ouc"] = ouc_lattice_z
    slab_parameters["Number of layers in ouc"] = num_layers_in_ouc
    slab_parameters["Vacuum thickness"] = vacuum_thickness
    slab_parameters["Total slab thickness"] = slab_thickness
    slab_parameters["Fixed slab thickness"] = slab_fixed_thickness
    slab_parameters["Relaxed slab thickness"] = slab_relaxed_thickness

    return slab_parameters


def generate_slab_info_file(slab: Slab, 
                            directory_saving_outputs: str, filename: str, 
                            tol_dipole_per_unit_area: float = 0.001,
                            symprec: float = 0.1, 
                            slab_parameters: dict = {}, **kwargs) -> None:
    """
    Write a text file summarizing a slab: Miller index, center of mass, polarity, dipole moment,
    symmetry, surface normal, surface area, and any extra parameters given.

    Args:
        slab: Pymatgen Slab
        directory_saving_outputs: Directory to write the file into
        filename: Name of the file, e.g. 'slab_info.txt'
        tol_dipole_per_unit_area: Tolerance on the dipole per unit area for Slab.is_polar (default=0.001)
        symprec: Symmetry precision for Slab.is_symmetric (default=0.1)
        slab_parameters: Extra parameters to write, e.g. the output of
                         calc_single_surface_slab_parameters; entries with a falsy value (such as 0)
                         are skipped
        **kwargs: Further parameters to write; entries with a falsy value are skipped

    Returns:
        None
    """

    miller_index = slab.miller_index
    center_of_mass = slab.center_of_mass
    is_polar = slab.is_polar(tol_dipole_per_unit_area)
    dipole_moment = slab.dipole
    is_symmetric = slab.is_symmetric(symprec)
    surface_normal_vector = slab.normal
    surface_area = slab.surface_area

    slab_info = (f"The information of this slab is:"
                 f"\n  Miller index: {miller_index}"
                 f"\n  Center of mass: {center_of_mass}"
                 f"\n  Whether polar: {is_polar}"
                 f"\n  Dipole moment: {dipole_moment}"
                 f"\n  Whether symmetric: {is_symmetric}"
                 f"\n  Surface normal vector: {surface_normal_vector}"
                 f"\n  Surface area: {surface_area} Å²")

    for param_key, param_value in slab_parameters.items():
        if param_value:
            slab_info += f"\n  {param_key}: {param_value}"

    for key, value in kwargs.items():
        if value:
            slab_info += f"\n  {key}: {value}"

    file_saving_info = os.path.join(directory_saving_outputs, filename)

    with open(file_saving_info, "w") as f:
        f.write(slab_info)

    return None


# ----------------------------------------------------------------------------
# Selective dynamics
# ----------------------------------------------------------------------------


def add_selective_dynamics_from_center(slab: Slab, 
                                       fixed_size: float,
                                       size_tol: float = 0.01, 
                                       ndigits: int = 2) -> Slab:
    """
    Fix the atoms in a central region of a slab with selective dynamics; all other atoms relax.

    The slab is assumed to be centered at fractional c = 0.5 (e.g. with center_slab). It is modified
    in place.

    Args:
        slab: Pymatgen Slab
        fixed_size: Thickness of the fixed central region in Angstroms
        size_tol: Extra margin added on each side of the fixed region, in fractional coordinates
                  along c (default=0.01); with fixed_size = 0, atoms within this margin of the
                  center are still fixed
        ndigits: Number of decimal places to round the projected cell height to (default=2)

    Returns:
        slab: The slab with the site property 'selective_dynamics' (the same object as the input)
    """

    slab_lattice_z = calc_projection_height_on_plane(slab.lattice.matrix, ndigits)

    frac_fix_region = fixed_size/slab_lattice_z

    selective_dynamics = np.tile(True, (slab.num_sites, 3))

    fix_top_region = 0.5 + 0.5 * frac_fix_region + size_tol

    fix_bottom_region = 0.5 - 0.5 * frac_fix_region - size_tol

    for site_index, site in enumerate(slab.sites):
        if fix_bottom_region <= site.c <= fix_top_region:
            selective_dynamics[site_index, :] = False

    slab.add_site_property("selective_dynamics", selective_dynamics)

    return slab


def add_selective_dynamics_half_slab(slab: Slab, 
                                     fix_lower_half: bool = True
                                     ) -> Slab:

    """
    Fix one half of a slab with selective dynamics; the other half relaxes.

    The slab is assumed to be centered at fractional c = 0.5 (e.g. with center_slab). It is modified
    in place.

    Args:
        slab: Pymatgen Slab
        fix_lower_half: Which half to fix (default=True)
                        - True: fix atoms with site.c <= 0.5 (lower half)
                        - False: fix atoms with site.c >= 0.5 (upper half)

    Returns:
        slab: The slab with the site property 'selective_dynamics' (the same object as the input)
    """

    selective_dynamics = np.tile(True, (slab.num_sites, 3))

    # Fix atoms based on the boolean parameter
    for i, site in enumerate(slab.sites):
        if (fix_lower_half and site.c <= 0.5) or (not fix_lower_half and site.c >= 0.5):
            selective_dynamics[i, :] = False
    
    # Add selective dynamics property to the slab
    slab.add_site_property("selective_dynamics", selective_dynamics)

    return slab


# ----------------------------------------------------------------------------
# Slab construction
# ----------------------------------------------------------------------------


def construct_single_surface_slabs(slab_gen: SlabGenerator, fixed_size: float = 0.0, size_tol: float = 0.01,
                                   bonds: dict[tuple[Species | Element, Species | Element], float] | None = None,
                                   ftol: float = 0.1, tol: float = 0.1, max_broken_bonds: int = 0,
                                   repair: bool = False, ztol: float = 0) -> list[Slab]:
    """
    Cut the symmetric slabs of a Miller index, center them, and fix their central region.

    Args:
        slab_gen: Pymatgen SlabGenerator of the Miller index
        fixed_size: Thickness of the fixed central region in Angstroms (default=0.0), passed to
                    add_selective_dynamics_from_center
        size_tol: Extra margin of the fixed region, in fractional coordinates (default=0.01)
        bonds, ftol, tol, max_broken_bonds, repair, ztol: Passed to SlabGenerator.get_slabs

    Returns:
        slabs: List of symmetric Slabs, one per distinct termination

    Raises:
        ValueError: If no symmetric slab can be made for this Miller index
    """
    
    if len(slab_gen.get_slabs(symmetrize=True)) == 0:
        raise ValueError("This slab cannot be made symmetrically because it lacks of necessary symmetric elements.")
    
    slabs = slab_gen.get_slabs(bonds=bonds, ftol=ftol, tol=tol, max_broken_bonds=max_broken_bonds, 
                               symmetrize=True, repair=repair, ztol=ztol, 
                               filter_out_sym_slabs=True)
    
    for slab in slabs:
        center_slab(slab)
        add_selective_dynamics_from_center(slab, fixed_size, size_tol)

    return slabs


def construct_asymmetric_slabs(slab_gen: SlabGenerator, location_fixed: str = 'center',
                               center_fixed_size: float = 0.0, size_tol: float = 0.01,
                               bonds: dict[tuple[Species | Element, Species | Element], float] | None = None,
                               ftol: float = 0.1, tol: float = 0.1, max_broken_bonds: int = 0,
                               repair: bool = False, ztol: float = 0) -> list[Slab]:
    """
    Cut the slabs of a Miller index without symmetrization, center them, and fix part of each slab.

    Args:
        slab_gen: Pymatgen SlabGenerator of the Miller index
        location_fixed: Which atoms to fix (default='center')
                        - 'center': a central region of center_fixed_size; nothing is fixed (and no
                          selective dynamics is added) if center_fixed_size is 0
                        - 'lower_half' / 'upper_half': the lower / upper half of the slab
                        Any other value adds no selective dynamics.
        center_fixed_size: Thickness of the fixed central region in Angstroms, used only with
                           location_fixed='center' (default=0.0)
        size_tol: Extra margin of the fixed central region, in fractional coordinates (default=0.01)
        bonds, ftol, tol, max_broken_bonds, repair, ztol: Passed to SlabGenerator.get_slabs

    Returns:
        asymmetric_slabs: List of Slabs, one per distinct termination
    """
    
    asymmetric_slabs = slab_gen.get_slabs(bonds=bonds, ftol=ftol, tol=tol, max_broken_bonds=max_broken_bonds, 
                               symmetrize=False, repair=repair, ztol=ztol, filter_out_sym_slabs=True)
    
    for asymmetric_slab in asymmetric_slabs:
        center_slab(asymmetric_slab)

        if location_fixed.lower() == 'lower_half':
            add_selective_dynamics_half_slab(asymmetric_slab, fix_lower_half=True)
        
        elif location_fixed.lower() == 'upper_half':
            add_selective_dynamics_half_slab(asymmetric_slab, fix_lower_half=False)

        elif location_fixed.lower() == 'center':
            if center_fixed_size != 0.0:
                add_selective_dynamics_from_center(asymmetric_slab, center_fixed_size, size_tol)
    
    return asymmetric_slabs


def delete_slab_layers(slab: Slab, 
                       n_layers: int, 
                       from_top: bool = True, 
                       decimal_places: int = 5) -> Slab:
    """
    Delete a number of atomic layers from the top or bottom of a slab, then re-center it.

    Layers are identified by the distinct fractional c coordinates of the sites, rounded to
    decimal_places.

    Args:
        slab: Pymatgen Slab
        n_layers: Number of layers to delete (0 returns an unchanged copy)
        from_top: If True, delete from the top of the slab; if False, from the bottom (default=True)
        decimal_places: Number of decimal places to round the c coordinates to (default=5)

    Returns:
        modified_slab: A new, re-centered Slab with the layers removed

    Raises:
        ValueError: If n_layers is negative or larger than the number of layers
    """
    # Create a copy to avoid modifying the original
    modified_slab = slab.copy()
    
    # Extract all sites and their z-coordinates as NumPy arrays
    sites_indices = np.arange(len(modified_slab.sites))
    z_coords = np.array([site.frac_coords[-1] for site in modified_slab.sites])
    
    # Round z-coordinates to specified decimal places
    z_coords_rounded = np.round(z_coords, decimal_places)
    
    # Find unique z-coordinates to identify distinct layers
    unique_z = np.unique(z_coords_rounded)
    unique_z.sort()  # Ensure layers are sorted from bottom to top
    
    if n_layers > len(unique_z):
        raise ValueError(f"Cannot remove {n_layers} layers: slab only has {len(unique_z)} layers")
    
    elif n_layers < 0:
        raise ValueError("Number of layers to remove must be a non-negative integer")
    
    elif n_layers == 0:
        return modified_slab
    
    # Identify z-coordinates of layers to remove
    if from_top:
        z_to_remove = unique_z[-n_layers:]
    else:
        z_to_remove = unique_z[:n_layers]
    
    # Create a mask for sites to keep (i.e., those not in layers to remove)
    mask = np.isin(z_coords_rounded, z_to_remove, invert=True)

    # Indices of the sites in the layers to remove
    sites_to_remove = sites_indices[~mask]
    
    # Remove sites in reverse order to maintain correct indexing
    for idx in sorted(sites_to_remove, reverse=True):
        modified_slab.remove_sites([int(idx)])  # Convert numpy int to Python int

    center_slab(modified_slab)
    
    return modified_slab


# ----------------------------------------------------------------------------
# VASP inputs
# ----------------------------------------------------------------------------


def add_dipole_tags_incar(slab: Slab | Structure, basic_incar_tags: dict) -> dict:
    """
    Add the dipole correction along c to a set of INCAR tags for a polar slab:
    LDIPOL = True, IDIPOL = 3 and DIPOL at the center of mass of the slab.

    Pass a Slab: Slab.center_of_mass is in fractional coordinates, as DIPOL requires, whereas
    Structure.center_of_mass is Cartesian.

    Args:
        slab: Pymatgen Slab
        basic_incar_tags: INCAR tags to start from (not modified)

    Returns:
        incar_tags: A copy of basic_incar_tags with the dipole correction tags added

    Raises:
        ValueError: If the slab is not polar
    """
    slab_polarity = slab.is_polar()
    incar_tags = basic_incar_tags.copy()

    if slab_polarity:
        center_of_mass = slab.center_of_mass
        incar_tags["LDIPOL"] = True
        incar_tags["IDIPOL"] = 3
        incar_tags["DIPOL"] = f"{center_of_mass[0]:.1f} {center_of_mass[1]:.1f} {center_of_mass[2]:.1f}"
    
    else:
        raise ValueError("This slab is non-polar and thus does not need to add the dipole correction parameters into INCAR.")
    
    return incar_tags


def generate_vasp_inputs(structure: Structure, output_directory: str, functional_name: str, basic_incar_tags: dict) -> None:
    """
    Write the VASP inputs (INCAR, POSCAR, POTCAR, KPOINTS if needed) and a CIF of a structure,
    using a Materials Project input set for the chosen functional with the given INCAR tags.

    AMIN = 0.01 is added when any lattice constant is >= 50 Angstroms.

    Args:
        structure: Pymatgen Structure or Slab
        output_directory: Directory to write the inputs into
        functional_name: One of "PBE", "PBE-d3", "SCAN", "SCAN-rVV10", "r2SCAN", "r2SCAN-rVV10";
                         PBE ones use MPRelaxSet, (r2)SCAN ones use MPScanRelaxSet, all with the
                         PBE_54 POTCARs
        basic_incar_tags: INCAR tags passed as user_incar_settings

    Returns:
        None

    Raises:
        ValueError: If functional_name is not one of the supported functionals
    """

    incar_tags = basic_incar_tags.copy()

    if any(lattice_constant >= 50 for lattice_constant in [structure.lattice.a, structure.lattice.b, structure.lattice.c]):
        incar_tags["AMIN"] = 0.01

    if functional_name == "PBE":
        vasp_input_set = MPRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags)

    elif functional_name == "PBE-d3":
        vasp_input_set = MPRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags,
            vdw='dftd3-bj')

    elif functional_name == "SCAN":
        incar_tags["METAGGA"] = 'SCAN'
        vasp_input_set = MPScanRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags)

    elif functional_name == "SCAN-rVV10":
        incar_tags["METAGGA"] = 'SCAN'
        vasp_input_set = MPScanRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags,
            vdw='rVV10')

    elif functional_name == "r2SCAN":
        vasp_input_set = MPScanRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags)

    elif functional_name == "r2SCAN-rVV10":
        incar_tags["BPARAM"] = 11.95
        vasp_input_set = MPScanRelaxSet(
            structure,
            user_potcar_functional="PBE_54",
            user_incar_settings=incar_tags,
            vdw='rVV10')

    else:
        raise ValueError(f"The functional {functional_name} you used is not include in this scripts.\n" + 
                        "Please consider either one DFT functional from the following list:\n" +
                        "[PBE, PBE-d3, SCAN, SCAN-rVV10, r2SCAN, r2SCAN-rVV10]")

    vasp_input_set.write_input(output_directory, include_cif=True)

    return None
