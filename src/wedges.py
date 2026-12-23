"""
Helper functions for building surface wedge models from bulk structures and writing their VASP inputs.
"""

import numpy as np
import math
import warnings

from typing import Literal

from pymatgen.core import Structure, Lattice
from pymatgen.transformations.standard_transformations import SupercellTransformation


def rotation_transformed_mi(original_mi: tuple,
                            rotation_matrix: np.ndarray,
                            int_tol: float = 1e-6) -> tuple:
    """
    Transform Miller indices by applying a rotation matrix.
    
    Args:
        original_mi: Original Miller indices (h, k, l)
        rotation_matrix: 3x3 rotation matrix for lattice transformation
        int_tol: Tolerance for the transformed indices to be considered integers (default=1e-6)

    Returns:
        transformed_mi: Rotation transformed Miller indices as a tuple of integers
    """

    # Validate rotation_matrix
    if rotation_matrix.shape != (3, 3):
        raise ValueError(f"Rotation matrix must be 3x3, got {rotation_matrix.shape}")
    
    # Check if Miller indices tuple has exactly 3 elements
    if len(original_mi) != 3:
        raise ValueError(f"Miller indices must have exactly 3 elements, got {len(original_mi)}")
   
    # Check if all Miller indices are zero
    if all(mi == 0 for mi in original_mi):
        raise ValueError("Miller indices cannot be all zeros (0, 0, 0)")
    
    # Convert Miller indices to a numpy array
    mi_array = np.array(original_mi)

    # Apply the rotation matrix to the Miller indices
    transformed = rotation_matrix @ mi_array
    rounded = np.rint(transformed)

    # Round to the nearest integer instead of truncating (int() truncates toward zero)
    if not np.allclose(transformed, rounded, atol=int_tol):
        raise ValueError(f"Transformed Miller indices are not integers: {transformed}")

    transformed_mi = tuple(int(x) for x in rounded)
    
    return transformed_mi


def rotation_transformed_structure(structure: Structure, 
                                   rotation_matrix: np.ndarray,
                                   supercell_matrix: np.ndarray=None,
                                   merge_mode: Literal['sum', 'delete', 'average'] = "average",
                                   merge_tol: float = 0.01) -> Structure:
    """
    Transform a structure by first creating a supercell to get sufficient atoms (if necessary),
    and then rotating the lattice.
    
    Args:
        structure: The input structure
        rotation_matrix: 3x3 rotation matrix for lattice transformation
        supercell_matrix: 3x3 supercell transformation matrix or None
        merge_mode: Mode for merging sites ('sum', 'delete', 'average'). See pymatgen structure.merge_sites for details.
        merge_tol: Tolerance for merging sites by deleting duplicate sites
        
    Returns:
        rotated_structure: Structure with the rotated lattice (rotation_matrix applied to the
                           lattice of the input structure), filled with the atoms of the supercell
    """

    # Validate rotation_matrix
    if rotation_matrix.shape != (3, 3):
        raise ValueError(f"Rotation matrix must be 3x3, got {rotation_matrix.shape}")
    
    # Step 1: Create supercell if specified
    working_structure = structure.copy()
    if supercell_matrix is not None:
        if supercell_matrix.shape != (3, 3):
            raise ValueError(f"Supercell matrix must be 3x3, got {supercell_matrix.shape}")
        working_structure = working_structure.make_supercell(supercell_matrix)

    else:
        warnings.warn("No supercell matrix provided, so the original unit structure is used for rotation operation.")
        warnings.warn("Please check whether the rotated structure has sufficient atoms.")
    
    # Step 2: Rotate the lattice
    new_lattice = Lattice(rotation_matrix@structure.lattice.matrix)
    
    # Create new structure with rotated lattice but keeping original atomic positions
    rotated_structure = Structure(
        lattice=new_lattice, 
        species=working_structure.species, 
        coords=working_structure.cart_coords, 
        coords_are_cartesian=True,
        to_unit_cell=True,
        site_properties=working_structure.site_properties
    )

    # Cleanup: merge nearby sites and sort
    rotated_structure.merge_sites(tol=merge_tol, mode=merge_mode)
    rotated_structure.sort()

    return rotated_structure


def get_normal_reciprocal_vector(structure: Structure,
                                 miller_indices: tuple) -> np.ndarray:
    """
    Get the normal vector in reciprocal space for a given Miller indices.
    
    Args:
        structure: Pymatgen Structure object
        miller_indices: Miller indices (h, k, l) as a tuple
    
    Returns:
        normal_vector_recip: Normal vector in reciprocal space as a numpy array
    """
    
    # Validate Miller indices
    if not (isinstance(miller_indices, tuple) and len(miller_indices) == 3):
        raise ValueError(f"Miller indices must be a tuple of 3 integers, got {miller_indices}")
    
    # Get reciprocal lattice vectors
    recip_lattice = structure.lattice.reciprocal_lattice
    
    # Calculate the normal vector in reciprocal space
    reciprocal_vector = np.array(miller_indices) @ recip_lattice.matrix

    # Normalize the normal vector
    normal_vector_recip = reciprocal_vector / np.linalg.norm(reciprocal_vector)

    return normal_vector_recip


def calc_wedge_angles(structure: Structure,
                      base_facet_mi: tuple,
                      left_facet_mi: tuple,
                      right_facet_mi: tuple = None) -> dict:
    """
    Calculate the angles of the wedge formed by the base and side facets in a crystal structure.
    Args:
        structure: Pymatgen Structure object
        base_facet_mi: Miller indices for the base facet (h,k,l)
        left_facet_mi: Miller indices for the left facet (h,k,l)
        right_facet_mi: Miller indices for the right facet (h,k,l), optional

    Returns:
        wedge_angles: Dictionary containing the angles of the wedge in radians
                      with keys "left_wedge_angle_rad", "right_wedge_angle_rad", and "top_wedge_angle_rad"
    """

    wedge_angles = {}

    normal_base_recip = get_normal_reciprocal_vector(structure, base_facet_mi)
    normal_left_recip = get_normal_reciprocal_vector(structure, left_facet_mi)

    # Calculate the angle between the normal vectors of the base and left facets
    angle_cos_left_base = normal_base_recip @ normal_left_recip
    angle_rad_left_base = np.arccos(np.clip(angle_cos_left_base, -1.0, 1.0))
    left_wedge_angle_rad = np.pi - angle_rad_left_base

    if right_facet_mi is not None:
        normal_right_recip = get_normal_reciprocal_vector(structure, right_facet_mi)

        angle_cos_right_base = normal_base_recip @ normal_right_recip
        angle_rad_right_base = np.arccos(np.clip(angle_cos_right_base, -1.0, 1.0))
        right_wedge_angle_rad = np.pi - angle_rad_right_base
        
        top_wedge_angle_rad = np.pi - left_wedge_angle_rad - right_wedge_angle_rad

    else:
        # If the right facet is not provided, assume it is equivalent to the left facet
        right_wedge_angle_rad = left_wedge_angle_rad
        top_wedge_angle_rad = np.pi - 2 * left_wedge_angle_rad
    
    # Store the angles in radians
    wedge_angles["left_wedge_angle_rad"] = left_wedge_angle_rad
    wedge_angles["right_wedge_angle_rad"] = right_wedge_angle_rad
    wedge_angles["top_wedge_angle_rad"] = top_wedge_angle_rad

    # The top angle is defined as pi - left - right, so the angle sum is pi by construction;
    # only the range of each angle needs to be checked.
    if any(not (0 < angle < np.pi) for angle in wedge_angles.values()):
        raise ValueError("Calculated inner angles of triangle must be in (0, 180). Check Miller indices and structure.")

    return wedge_angles


def calc_supercell_matrix(structure: Structure,
                          wedge_angles: dict,
                          b_repeats: int,
                          a_repeats: int = 1,
                          c_repeats: int = None) -> np.ndarray:
    """
    Calculate the supercell transformation matrix based on the wedge angles and repeats.

    The wedge height is converted to repeats along c using the length of the c lattice vector,
    which assumes c is perpendicular to the a-b plane (true for the rotated WZ and ZB cells).

    Args:
        structure: Pymatgen Structure object
        wedge_angles: Dictionary containing the angles of the wedge in radians
                      with keys "left_wedge_angle_rad", "right_wedge_angle_rad", and "top_wedge_angle_rad"
        b_repeats: Integer determining the size along b-axis
        a_repeats: Integer determining the size along a-axis (default=1)
        c_repeats: Integer determining the size along c-axis only when its value is larger than the calculated value based on b_repeats (default=None)

    Returns:
        supercell_matrix: 3x3 transformation matrix for the supercell
    """
    
    left_angle = wedge_angles["left_wedge_angle_rad"]
    right_angle = wedge_angles["right_wedge_angle_rad"]

    # Calculate the height of the wedge based on the angles
    b_length = b_repeats * np.linalg.norm(structure.lattice.matrix[1])
    required_height = b_length * np.tan(left_angle) * np.tan(right_angle) / (np.tan(left_angle) + np.tan(right_angle))

    if required_height <= 0:
        raise ValueError("Calculated required height for generating the wedge must be positive. Check the angles and b_length.")
    
    c_vec_length = np.linalg.norm(structure.lattice.matrix[2])
    c_repeats_calc = math.ceil(np.round(required_height / c_vec_length, 1))

    if c_repeats is None:
        c_repeats = c_repeats_calc
    
    elif not isinstance(c_repeats, (int, np.integer)):
        raise ValueError(f"c_repeats must be an integer, got {type(c_repeats)}")
    
    else:
        c_repeats = max(c_repeats, c_repeats_calc)

    # Create the supercell transformation matrix
    supercell_matrix = np.diag([a_repeats, b_repeats, c_repeats])

    return supercell_matrix


def wrap_frac_coords_to_zero(structure: Structure,
                             frac_coords_tol: float = 1e-04) -> Structure:
    """
    Wrap periodic boundary fractional coordinates at 1 to be 0.
    
    Args:
        structure: Pymatgen Structure object
        frac_coords_tol: Tolerance for identifying coordinates close to 1 (default=1e-4)
    
    Returns:
        Structure: New structure with wrapped fractional coordinates
    """
    
    new_structure = structure.copy()

    for i, site in enumerate(new_structure):
        frac_coords = site.frac_coords
        close_to_one = np.abs(frac_coords - 1.00) < frac_coords_tol
        frac_coords[close_to_one] = frac_coords[close_to_one] - 1.0
        new_structure.replace(i, site.species_string, 
                              coords=frac_coords, 
                              coords_are_cartesian=False, 
                              properties=site.properties)
    
    return new_structure


def construct_supercell(structure: Structure, 
                        supercell_matrix: np.ndarray,
                        frac_coords_tol: float = 1e-04) -> Structure:
    """
    Using the provided transformation matrix to construct a supercell for cutting wedge.
    
    Args:
        structure: Pymatgen Structure object
        supercell_matrix: 3x3 transformation matrix
        frac_coords_tol: Tolerance for wrapping fractional coordinates close to 1 to 0 (default=1e-4)
        
    Returns:
        Structure: The transformed supercell
    """

    transformation = SupercellTransformation(supercell_matrix)
    supercell = transformation.apply_transformation(structure)

    wrap_supercell = wrap_frac_coords_to_zero(supercell, frac_coords_tol)
    
    return wrap_supercell


def get_abc_layers(structure: Structure,
                   frac_coords_decimals: int = 4) -> dict:
    
    """
    Obtain the number of layers and their fractional coordinates along a, b, and c directions.
    Args:
        structure: Pymatgen Structure object
        frac_coords_decimals: Number of decimal places to round fractional coordinates (default=4)

    Returns:
        abc_layers: Dictionary with keys 'a', 'b', 'c' and values as tuples containing
                    (number_of_layers, array_of_unique_fractional_coordinates)
    """

    abc_layers = {}

    wrap_structure = wrap_frac_coords_to_zero(structure.copy())

    # Get all frac_coordinates and round to avoid floating point comparison issues
    abc_frac_coords = np.array([site.frac_coords for site in wrap_structure])

    abc_rounded_frac_coords = np.round(abc_frac_coords, decimals=frac_coords_decimals)

    # Find unique coordinate values in each direction (a, b, c)
    unique_a_coords = np.sort(np.unique(abc_rounded_frac_coords[:, 0]))  # a-direction
    unique_b_coords = np.sort(np.unique(abc_rounded_frac_coords[:, 1]))  # b-direction  
    unique_c_coords = np.sort(np.unique(abc_rounded_frac_coords[:, 2]))  # c-direction

    num_layers_a = len(unique_a_coords)
    num_layers_b = len(unique_b_coords)
    num_layers_c = len(unique_c_coords)

    abc_layers['a'] = (num_layers_a, unique_a_coords)
    abc_layers['b'] = (num_layers_b, unique_b_coords)
    abc_layers['c'] = (num_layers_c, unique_c_coords)

    return abc_layers


def get_edges_in_layer(structure: Structure,
                       layer_direction: Literal['a', 'b', 'c'],
                       layer_number: int,
                       frac_coords_decimals: int = 4) -> dict:
    """
    Obtain the number of edges and their fractional coordinates in the specified layer.
    Args:
        structure: Pymatgen Structure object
        layer_direction: Direction along which the layer is defined ('a', 'b', or 'c')
        layer_number: Layer number (starting from 1)
        frac_coords_decimals: Number of decimal places to round fractional coordinates (default=4)

    Returns:
        edges_in_layer: Dictionary with keys as the two directions orthogonal to layer_direction,
                        and values as tuples containing (number_of_edges, array_of_unique_fractional_coordinates)
    """

    abc_layers = get_abc_layers(structure, frac_coords_decimals)    

    if layer_direction not in abc_layers.keys():
        raise ValueError(f"Direction must be one of 'a', 'b', or 'c'. Got {layer_direction}.")
    
    if layer_number < 1 or layer_number > abc_layers[layer_direction][0]:
        raise ValueError(f"Layer number must be between 1 and {abc_layers[layer_direction][0]}. Got {layer_number}.")
    
    # Get the target fractional coordinate for the specified layer
    target_coord = abc_layers[layer_direction][1][layer_number - 1]

    # Map direction to coordinate index
    direction_map = {'a': 0, 'b': 1, 'c': 2}
    target_dir_idx = direction_map[layer_direction]

    # Calculate tolerance based on decimals
    tol = 10**(-frac_coords_decimals)
    
    # Get the other two directions
    other_directions = tuple(i for i in range(3) if i != target_dir_idx)
    other_directions_labels = tuple(key for key, value in direction_map.items() if value in other_directions)

    wrap_structure = wrap_frac_coords_to_zero(structure.copy())
    
    matching_sites = np.array([site.frac_coords for site in wrap_structure if abs(site.frac_coords[target_dir_idx] - target_coord) <= tol])

    edges_in_layer = {}

    # Find unique coordinate values in other two direction (a, b, c)
    for i, other_direction in enumerate(other_directions):
        frac_coords = np.round(matching_sites[:, other_direction], decimals=frac_coords_decimals)
        unique_frac_coords = np.sort(np.unique(frac_coords))
        num_edges = len(unique_frac_coords)
        edges_in_layer[other_directions_labels[i]] = (num_edges, unique_frac_coords)

    return edges_in_layer


def get_sites_in_edge(structure: Structure,
                      layer_direction: Literal['a', 'b', 'c'],
                      layer_number: int,
                      edge_direction: Literal['a', 'b', 'c'],
                      edge_number: int,
                      frac_coords_decimals: int = 4) -> list:
    """
    Get all atoms at the intersection of a specified layer and edge along given crystallographic directions.
    Args:
        structure: Pymatgen Structure object
        layer_direction: Direction along which the layer is defined ('a', 'b', or 'c')
        layer_number: Layer number (starting from 1)
        edge_direction: Direction along which the edge is defined ('a', 'b', or 'c')
        edge_number: Edge number (starting from 1)
        frac_coords_decimals: Number of decimal places to round fractional coordinates (default=4)

    Returns:
        sites_in_edge: List of sites at the specified edge
    """

    abc_layers = get_abc_layers(structure, frac_coords_decimals)

    edges_in_layer = get_edges_in_layer(structure, layer_direction, layer_number, frac_coords_decimals)

    if edge_direction not in edges_in_layer.keys():
        raise ValueError(f"Edge direction must be one of the two directions other than {layer_direction}. Got {edge_direction}.")
    
    if edge_number < 1 or edge_number > edges_in_layer[edge_direction][0]:
        raise ValueError(f"Edge number must be between 1 and {edges_in_layer[edge_direction][0]}. Got {edge_number}.")
    
    # Get the target fractional coordinate for the specified edge
    target_edge_coord = edges_in_layer[edge_direction][1][edge_number - 1]
    
    # Get the target fractional coordinate for the specified layer
    target_layer_coord = abc_layers[layer_direction][1][layer_number - 1]
    
    # Map directions to coordinate indices
    direction_map = {'a': 0, 'b': 1, 'c': 2}
    layer_dir_idx = direction_map[layer_direction]
    edge_dir_idx = direction_map[edge_direction]
    
    # Calculate tolerance based on decimals
    tol = 10**(-frac_coords_decimals)
    
    sites_in_edge = []
    wrap_structure = wrap_frac_coords_to_zero(structure.copy())
    
    # Find sites that match both layer and edge coordinates
    for site in wrap_structure:
        layer_coord = site.frac_coords[layer_dir_idx]
        edge_coord = site.frac_coords[edge_dir_idx]
        
        # Check if the site belongs to the specified layer and edge
        if (abs(layer_coord - target_layer_coord) <= tol and 
            abs(edge_coord - target_edge_coord) <= tol):
            sites_in_edge.append(site)
    
    return sites_in_edge


def proj_distance_in_dhkl(structure: Structure, 
                          site_index: int, 
                          miller_indices: tuple) -> float:
    """
    Calculate the distance from the origin to the specified atom along the (hkl) direction.

    Despite the name, the distance is returned in Angstroms, not in units of d_hkl.

    Args:
        structure (Structure): Pymatgen Structure object
        site_index: Index of atom in structure
        miller_indices (list/tuple): Miller indices (h, k, l)

    Returns:
        float: The projected distance from origin to atom along the (hkl) direction in Angstroms
    """

    if not isinstance(site_index, (int, np.integer)):
        raise ValueError("site_index must be an atom index as an integer")
    
    if all(i == 0 for i in miller_indices):
        raise ValueError("Miller indices (h,k,l) cannot all be zero")
    
    coords = structure[site_index].coords

    g_hkl_normal = get_normal_reciprocal_vector(structure, miller_indices)

    projected_distance = np.dot(coords, g_hkl_normal)

    return projected_distance


def cut_facet(structure: Structure,
              site_index: int,
              miller_indices: tuple,
              dis_tol: float = 1e-4) -> Structure:
    """
    Cuts a structure at a specified plane defined by Miller indices,
    and removes atoms above the plane, with a tolerance to preserve atoms on the plane.
    Args:
        structure (Structure): Pymatgen Structure object
        site_index: Index of atom in structure to define the cutting plane
        miller_indices (list/tuple): Miller indices (h,k,l) of the cutting plane
        dis_tol (float): Tolerance in Angstroms. Atoms within this distance above the cutting
                         plane are preserved (not removed). A small negative value (e.g. -1e-4)
                         also removes the atoms on the plane, e.g. to expose the layer below.

    Returns:
        pymatgen.core.Structure: Modified structure with atoms above the plane removed
    """

    modified_structure = structure.copy()

    projected_distance_max = proj_distance_in_dhkl(modified_structure, site_index, miller_indices)

    g_hkl_normal = get_normal_reciprocal_vector(modified_structure, miller_indices)

    coords = modified_structure.cart_coords

    projected_distances = np.dot(coords, g_hkl_normal)

    sites_to_remove = projected_distances - projected_distance_max > dis_tol

    idx_sites_to_remove = [index for index, to_remove in enumerate(sites_to_remove) if to_remove]

    for idx in sorted(idx_sites_to_remove, reverse=True):
        modified_structure.remove_sites([idx])

    modified_structure.sort()
    
    return modified_structure


def extract_atoms_cart_coords(structure: Structure) -> np.ndarray:
    """
    Extract the Cartesian coordinates of all atoms in the structure, in the standard orientation
    of its lattice (a along x, b in the x-y plane), as built by Lattice.from_parameters.
    Args:
        structure (Structure): Pymatgen Structure object

    Returns:
        np.ndarray: Cartesian coordinates of the atoms in the standard lattice orientation
    """

    a, b, c = structure.lattice.abc
    alpha, beta, gamma = structure.lattice.angles
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)

    cart_coords = lattice.get_cartesian_coords(structure.frac_coords)

    return cart_coords


def get_structure_abc_boundaries(cart_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the minimum and maximum coordinates of the structure along a, b, and c directions.
    Args:
        cart_coords (np.ndarray): Cartesian coordinates of the atoms in the structure
    
    Returns:
        min_coords (np.ndarray): Minimum coordinates of the structure (x_min, y_min, z_min)
        max_coords (np.ndarray): Maximum coordinates of the structure (x_max, y_max, z_max)
    """

    min_coords = np.min(cart_coords, axis=0)
    max_coords = np.max(cart_coords, axis=0)

    return min_coords, max_coords


def calc_structure_size(min_coords: np.ndarray, 
                        max_coords: np.ndarray) -> np.ndarray:
    """
    Calculate the size of the structure based on its min and max coordinates.
    Args:
        min_coords (np.ndarray): Minimum coordinates of the structure (x_min, y_min, z_min)
        max_coords (np.ndarray): Maximum coordinates of the structure (x_max, y_max, z_max)

    Returns:
        np.ndarray: Size of the structure along each axis (x_size, y_size, z_size)
    """

    structure_size = max_coords - min_coords

    return structure_size


def calc_structure_center_point(min_coords: np.ndarray, 
                                max_coords: np.ndarray) -> np.ndarray:
    """
    Calculate the center point of the structure based on its min and max coordinates.
    Args:
        min_coords (np.ndarray): Minimum coordinates of the structure (x_min, y_min, z_min)
        max_coords (np.ndarray): Maximum coordinates of the structure (x_max, y_max, z_max)

    Returns:
        np.ndarray: Center point coordinates of the structure (x_center, y_center, z_center)
    """

    structure_center = (min_coords + max_coords) / 2

    return structure_center


def scale_wedge_lattice(structure: Structure, 
                        vacuum_size: tuple = (0, 13, 13)) -> Structure:
    """
    Scale the lattice of the wedge structure to add vacuum along b and c directions,
    and center the structure within the new lattice.

    The new b and c lengths are the extent of the atoms along y and z plus the vacuum, which
    assumes an orthogonal lattice with b along y and c along z (true for the rotated WZ and ZB
    cells). The a lattice parameter is kept.

    Args:
        structure (Structure): Pymatgen Structure object
        vacuum_size (tuple): Vacuum (Angstroms) along a, b and c (default=(0, 13, 13)); the value
                             for a is not used, since the wedge stays periodic along a

    Returns:
        pymatgen.core.Structure: New structure with scaled lattice and centered atoms
    """

    a = structure.lattice.a
    alpha, beta, gamma = structure.lattice.angles
    species = structure.species
    site_properties = structure.site_properties

    cart_coords = extract_atoms_cart_coords(structure)
    min_coords, max_coords = get_structure_abc_boundaries(cart_coords)
    structure_size = calc_structure_size(min_coords, max_coords)
    new_lattice = Lattice.from_parameters(a, structure_size[1]+vacuum_size[1], structure_size[2]+vacuum_size[2],
                                          alpha, beta, gamma)
    
    new_wedge = Structure(lattice=new_lattice, 
                          species=species, 
                          coords=cart_coords,
                          coords_are_cartesian=True,
                          site_properties=site_properties)
    
    structure_center = calc_structure_center_point(min_coords, max_coords)

    new_lattice_center = np.array([structure_center[0], new_lattice.b / 2, new_lattice.c / 2])

    shift_vector = new_lattice_center - structure_center

    new_wedge.translate_sites(range(len(new_wedge)), shift_vector, frac_coords=False)

    new_wedge.sort()

    return new_wedge
