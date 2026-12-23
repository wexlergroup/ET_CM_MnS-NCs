# from typing import List, Tuple, Optional, Union
import numpy as np
import itertools
from math import gcd
from functools import reduce
from pymatgen.core import Structure, SymmOp
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def get_magnetic_symmetrically_distinct_miller_indices(structure: Structure,
                                                       magmom: np.ndarray | list[float],
                                                       max_index: int,
                                                       return_hkil: bool = False,
                                                       is_collinear: bool = True) -> list:
    
    """
    Find symmetrically distinct Miller indices considering magnetic symmetry.
    
    Args:
        structure (Structure): The input structure.
        magmom: Magnetic moments. For collinear: shape (N,) or (N, 1)
               For non-collinear: shape (N, 3)
        max_index (int): Maximum Miller index to consider.
        return_hkil (bool): Whether to return 4-index notation for hexagonal.
        is_collinear (bool): Whether the magnetic structure is collinear.
    
    Returns:
        list: Symmetrically distinct Miller indices considering magnetic symmetry.
    """

    # Convert magmom to numpy array and standardize shape
    magmom = np.array(magmom)
    if is_collinear:
        magmom = magmom.reshape(-1, 1)

    else:
        if magmom.ndim == 1:
            raise ValueError("Non-collinear magnetism requires 3D magnetic moments")
        magmom = magmom.reshape(-1, 3)

    # Generate all possible Miller indices
    rng = list(range(-max_index, max_index + 1))[::-1]
    conv_hkl_list = [miller for miller in itertools.product(rng, rng, rng) 
                     if any(i != 0 for i in miller)]
    conv_hkl_list = sorted(conv_hkl_list, key=lambda x: max(np.abs(x)))
    
    # Get space group analyzer and symmetry operations
    spg_analyzer = SpacegroupAnalyzer(structure)
    conv_symm_ops = spg_analyzer.get_symmetry_operations()
    
    # Handle trigonal systems specially
    if spg_analyzer.get_crystal_system() == "trigonal":
        transf = spg_analyzer.get_conventional_to_primitive_transformation_matrix()
        miller_list = [hkl_transformation(transf, hkl) for hkl in conv_hkl_list]
        prim_structure = spg_analyzer.get_primitive_standard_structure()
        
        # Transform magnetic moments to primitive cell
        prim_magmom = transform_magmom_to_primitive(
            magmom, structure, prim_structure, is_collinear
        )
        
        # Get magnetic symmetry operations for primitive cell
        mag_symm_ops = generate_magnetic_symmetry_ops(
            prim_structure.lattice.get_recp_symmetry_operation(),
            prim_structure,
            prim_magmom,
            is_collinear
        )
    else:
        miller_list = conv_hkl_list
        mag_symm_ops = generate_magnetic_symmetry_ops(
            conv_symm_ops, structure, magmom, is_collinear
        )
    
    # Find unique Miller indices
    unique_millers = []
    unique_millers_conv = []
    
    for idx, miller in enumerate(miller_list):
        denom = abs(reduce(gcd, miller))
        miller = tuple(int(i / denom) for i in miller)
        
        if not is_magnetically_equivalent(miller, unique_millers, mag_symm_ops):
            if spg_analyzer.get_crystal_system() == "trigonal":
                unique_millers.append(miller)
                denom = abs(reduce(gcd, conv_hkl_list[idx]))
                cmiller = tuple(int(i / denom) for i in conv_hkl_list[idx])
                unique_millers_conv.append(cmiller)

            else:
                unique_millers.append(miller)
                unique_millers_conv.append(miller)
    
    if return_hkil and spg_analyzer.get_crystal_system() in {"trigonal", "hexagonal"}:
        return [(hkl[0], hkl[1], -1 * hkl[0] - hkl[1], hkl[2]) 
                for hkl in unique_millers_conv]
    
    return unique_millers_conv


def generate_magnetic_symmetry_ops(symm_ops: list[SymmOp],
                                   structure: Structure,
                                   magmom: np.ndarray,
                                   is_collinear: bool = True) -> list[tuple[SymmOp, bool]]:
    
    """
    Generate magnetic symmetry operations from conventional ones.
    
    Args:
        symm_ops: List of conventional symmetry operations
        structure: Crystal structure
        magmom: Magnetic moments array
        is_collinear: Whether the magnetic structure is collinear
        
    Returns:
        List of tuples (SymmOp, time_reversal)
    """

    mag_ops = []
    for op in symm_ops:
        # Check if operation preserves or reverses magnetic moments
        preserves_moments = check_magnetic_operation(op, structure, magmom, is_collinear)

        # Add operation with appropriate time reversal
        mag_ops.append((op, not preserves_moments))

        # For operations that reverse moments, add time-reversed version
        if not preserves_moments:
            mag_ops.append((op, True))
    
    return mag_ops


def check_magnetic_operation(symm_op: SymmOp,
                             structure: Structure,
                             magmom: np.ndarray,
                             is_collinear: bool = True) -> bool:
    
    """
    Check if symmetry operation preserves magnetic moments.
    
    Args:
        symm_op: Symmetry operation to check
        structure: Crystal structure
        magmom: Magnetic moments array
        is_collinear: Whether the magnetic structure is collinear
        
    Returns:
        bool: True if operation preserves magnetic moments
    """

    rot_matrix = symm_op.rotation_matrix
    trans_vec = symm_op.translation_vector
    
    if is_collinear:
        transformed_magmom = np.zeros((len(structure), 1))

    else:
        transformed_magmom = np.zeros((len(structure), 3))
    
    # Map sites and their magnetic moments
    for i, site in enumerate(structure):
        transformed_pos = np.dot(rot_matrix, site.coords) + trans_vec
        mapped_site_idx = find_mapped_site(transformed_pos, structure)
        
        if mapped_site_idx is not None:
            if is_collinear:
                transformed_magmom[mapped_site_idx] = magmom[i]
            else:
                transformed_magmom[mapped_site_idx] = np.dot(rot_matrix, magmom[i])
    
    # Check if magnetic moments are preserved
    return np.allclose(transformed_magmom, magmom, atol=1e-3)


def find_mapped_site(position: np.ndarray,
                     structure: Structure,
                     tolerance: float = 0.01) -> int | None:
    
    """
    Find index of site that maps to given position.
    
    Args:
        position: Position to find matching site for
        structure: Crystal structure
        tolerance: Distance tolerance for matching
        
    Returns:
        Optional[int]: Index of mapped site or None if not found
    """

    frac_coords = structure.lattice.get_fractional_coords(position)

    for i, site in enumerate(structure):
        if np.allclose(site.frac_coords, frac_coords % 1, atol=tolerance):
            return i
        
    return None


def transform_magmom_to_primitive(magmom: np.ndarray,
                                  conv_structure: Structure,
                                  prim_structure: Structure,
                                  is_collinear: bool = True) -> np.ndarray:

    """
    Transform magnetic moments from conventional to primitive cell.
    
    Args:
        magmom: Magnetic moments in conventional cell
        conv_structure: Conventional structure
        prim_structure: Primitive structure
        is_collinear: Whether the magnetic structure is collinear
        
    Returns:
        np.ndarray: Magnetic moments in primitive cell
    """

    # Create mapping between conventional and primitive sites
    conv_to_prim = {}

    for i, conv_site in enumerate(conv_structure):
        for j, prim_site in enumerate(prim_structure):
            if np.allclose(conv_site.frac_coords % 1, prim_site.frac_coords % 1):
                conv_to_prim[i] = j
                break
    
    # Transform magnetic moments
    if is_collinear:
        prim_magmom = np.zeros((len(prim_structure), 1))
    else:
        prim_magmom = np.zeros((len(prim_structure), 3))
    
    for conv_idx, prim_idx in conv_to_prim.items():
        prim_magmom[prim_idx] = magmom[conv_idx]
    
    return prim_magmom


def is_magnetically_equivalent(miller: tuple[int, int, int],
                               miller_list: list[tuple[int, int, int]],
                               mag_symm_ops: list[tuple[SymmOp, bool]]) -> bool:

    """
    Check if Miller indices are magnetically equivalent to existing ones.
    
    Args:
        miller: Miller indices to check
        miller_list: List of existing Miller indices
        mag_symm_ops: List of magnetic symmetry operations
        
    Returns:
        bool: True if magnetically equivalent to existing indices
    """

    if not miller_list:
        return False
    
    miller_array = np.array(miller)
    
    for existing_miller in miller_list:
        existing_array = np.array(existing_miller)
        
        for op, time_reversal in mag_symm_ops:
            # Apply symmetry operation
            transformed = np.dot(op.rotation_matrix, miller_array)
            
            # Apply time reversal if needed
            if time_reversal:
                transformed = -transformed
            
            # Check if equivalent up to a scale factor
            if are_parallel_vectors(transformed, existing_array):
                return True
    
    return False


def are_parallel_vectors(v1: np.ndarray,
                         v2: np.ndarray,
                         tol: float = 1e-5) -> bool:

    """
    Check if vectors are parallel (including antiparallel).
    
    Args:
        v1, v2: Vectors to compare
        tol: Tolerance for comparison
        
    Returns:
        bool: True if vectors are parallel
    """

    if np.allclose(v1, 0) or np.allclose(v2, 0):
        return False
    
    v1_norm = v1 / np.linalg.norm(v1)
    v2_norm = v2 / np.linalg.norm(v2)
    
    return np.allclose(np.abs(np.dot(v1_norm, v2_norm)), 1, atol=tol)


def hkl_transformation(transformation_matrix: np.ndarray, 
                      hkl: tuple[int, int, int]) -> tuple[int, int, int]:
    """
    Transform Miller indices using a transformation matrix.
    
    Args:
        transformation_matrix: 3x3 transformation matrix
        hkl: Miller indices to transform
        
    Returns:
        Transformed Miller indices
    """
    # Perform the transformation
    transformed = np.dot(transformation_matrix.T, hkl)
    
    # Convert to integers by finding a common multiplier
    # that makes all components nearly integral
    scaled = transformed * 1e6  # Scale up to handle small numbers
    rounded = np.round(scaled)
    
    # Only proceed if rounding error is small
    if not np.allclose(scaled, rounded, rtol=1e-4):
        raise ValueError("Transformation resulted in non-integral Miller indices")
    
    # Convert to integers
    as_ints = rounded.astype(int)
    
    # Find GCD of integers
    denom = abs(reduce(gcd, as_ints))
    
    # Return reduced form
    return tuple(int(i / denom) for i in as_ints)