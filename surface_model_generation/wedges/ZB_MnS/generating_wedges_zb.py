"""
Generate wedge structures for ZB-MnS using pymatgen.

Outputs are written to ./wedges/<facets>/NL_<L> next to this script, where facets are
given in Miller (hkl) notation as left_base_right.
"""

import sys
from pathlib import Path

import numpy as np
from monty.serialization import loadfn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
OUTPUT_DIR = SCRIPT_DIR / "wedges"
INCAR_YAML = SCRIPT_DIR.parent / "incar_wedges_r2scan.yaml"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from wedges import *
from slabs import *

INCAR_TAGS = loadfn(INCAR_YAML)


# Generating Wedges for ZB-MnS using pmg
contcar_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "ZB_MnS" / "CONTCAR"
structure = load_optimized_structure_info(str(contcar_path))


# Example to generate a wedge structure with (1,-1,1)-S, (0,0,-1)-Mn, (-1,1,1)-S facets for ZB-MnS
origin_base_mi = (0, 0, -1)
origin_left_mi = (1, -1, 1)
origin_right_mi = (-1, 1, 1)

rot_matrix = np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]])

rot_base_mi = rotation_transformed_mi(origin_base_mi, rot_matrix)
rot_left_mi = rotation_transformed_mi(origin_left_mi, rot_matrix)
rot_right_mi = rotation_transformed_mi(origin_right_mi, rot_matrix)

rot_structure = rotation_transformed_structure(structure, rot_matrix)

L_unit_cell = get_edges_in_layer(rot_structure, 'c', 1)['b'][0]         # To do list, define a function to define the species of that layer

vacuum_size = (0, 15, 18)

for b_repeats in range(4, 13):

    wedge_angles = calc_wedge_angles(rot_structure, rot_base_mi, rot_left_mi, rot_right_mi)

    supercell_matrix = calc_supercell_matrix(rot_structure, wedge_angles, b_repeats)

    sp_1 = construct_supercell(rot_structure, supercell_matrix)

    edges_in_layer_2 = get_edges_in_layer(sp_1, 'c', 2)

    sites_in_edge_1 = get_sites_in_edge(sp_1, 'c', 2, 'b', 1)
    sites_in_edge_2 = get_sites_in_edge(sp_1, 'c', 2, 'b', edges_in_layer_2['b'][0])
    site_in_edge_3 = get_sites_in_edge(sp_1, 'c', 1, 'b', L_unit_cell)

    left_corner_site_index = int(sp_1.index(sites_in_edge_1[0]))

    modified_structure = cut_facet(sp_1, left_corner_site_index, tuple(supercell_matrix@rot_left_mi))

    right_corner_site_index = int(modified_structure.index(sites_in_edge_2[0]))

    modified_structure = cut_facet(modified_structure, right_corner_site_index, tuple(supercell_matrix@rot_right_mi))

    right_corner_site_index_2 = int(modified_structure.index(site_in_edge_3[0]))

    # Cut the base through an Mn atom in layer 1, keeping the atoms on the cutting plane (default tolerance),
    # so that Mn-terminated base facet is created
    modified_structure = cut_facet(modified_structure, right_corner_site_index_2, tuple(supercell_matrix@rot_base_mi))

    wedge = scale_wedge_lattice(modified_structure, vacuum_size)

    directory = OUTPUT_DIR / "1-11_00-1_-111" / f"NL_{b_repeats*L_unit_cell}"
    directory.mkdir(parents=True, exist_ok=True)

    incar = INCAR_TAGS.copy()
    generate_vasp_inputs(wedge, directory, "r2SCAN", incar)


# Example to generate a wedge structure with (1,-1,2), (0,0,-1)-S, (-1,1,2) facets for ZB-MnS
origin_base_mi = (0, 0, -1)
origin_left_mi = (1, -1, 2)
origin_right_mi = (-1, 1, 2)

rot_matrix = np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]])

rot_base_mi = rotation_transformed_mi(origin_base_mi, rot_matrix)
rot_left_mi = rotation_transformed_mi(origin_left_mi, rot_matrix)
rot_right_mi = rotation_transformed_mi(origin_right_mi, rot_matrix)

rot_structure = rotation_transformed_structure(structure, rot_matrix)

L_unit_cell = get_edges_in_layer(rot_structure, 'c', 2)['b'][0]

vacuum_size = (0, 15, 15)

# When the bottom facet increase 4 times of its units area, the left and right facets will increase 1 unit area of theirs
for b_repeats in range(6, 23, 4):

    wedge_angles = calc_wedge_angles(rot_structure, rot_base_mi, rot_left_mi, rot_right_mi)

    supercell_matrix = calc_supercell_matrix(rot_structure, wedge_angles, b_repeats)

    sp_1 = construct_supercell(rot_structure, supercell_matrix)

    edges_in_layer_2 = get_edges_in_layer(sp_1, 'c', 2)

    sites_in_edge_1 = get_sites_in_edge(sp_1, 'c', 2, 'b', 1)
    sites_in_edge_2 = get_sites_in_edge(sp_1, 'c', 2, 'b', edges_in_layer_2['b'][0])

    left_corner_site_index = int(sp_1.index(sites_in_edge_1[0]))

    modified_structure = cut_facet(sp_1, left_corner_site_index, tuple(supercell_matrix@rot_left_mi), dis_tol=1e-03)

    right_corner_site_index = int(modified_structure.index(sites_in_edge_2[0]))

    modified_structure = cut_facet(modified_structure, right_corner_site_index, tuple(supercell_matrix@rot_right_mi))

    right_corner_site_index_2 = int(modified_structure.index(sites_in_edge_2[0]))

    modified_structure = cut_facet(modified_structure, right_corner_site_index_2, tuple(supercell_matrix@rot_base_mi))

    wedge = scale_wedge_lattice(modified_structure, vacuum_size)

    directory = OUTPUT_DIR / "1-12_00-1_-112" / f"NL_{b_repeats*L_unit_cell}"
    directory.mkdir(parents=True, exist_ok=True)

    incar = INCAR_TAGS.copy()
    generate_vasp_inputs(wedge, directory, "r2SCAN", incar)


# Example to generate a wedge structure with (2,-2,1)-S, (0,0,-1)-Mn, (-2,2,1)-S facets for ZB-MnS
origin_base_mi = (0, 0, -1)
origin_left_mi = (2, -2, 1)
origin_right_mi = (-2, 2, 1)

rot_matrix = np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]])

rot_base_mi = rotation_transformed_mi(origin_base_mi, rot_matrix)
rot_left_mi = rotation_transformed_mi(origin_left_mi, rot_matrix)
rot_right_mi = rotation_transformed_mi(origin_right_mi, rot_matrix)

rot_structure = rotation_transformed_structure(structure, rot_matrix)

L_unit_cell = get_edges_in_layer(rot_structure, 'c', 2)['b'][0]

vacuum_size = (0, 15, 18)

# When the bottom facet increase 2 times of its units area, the left and right facets will increase 1 unit area of theirs
for b_repeats in range(3, 15, 2):

    wedge_angles = calc_wedge_angles(rot_structure, rot_base_mi, rot_left_mi, rot_right_mi)

    supercell_matrix = calc_supercell_matrix(rot_structure, wedge_angles, b_repeats)

    sp_1 = construct_supercell(rot_structure, supercell_matrix)

    edges_in_layer_2 = get_edges_in_layer(sp_1, 'c', 2)

    sites_in_edge_1 = get_sites_in_edge(sp_1, 'c', 2, 'b', 1)
    sites_in_edge_2 = get_sites_in_edge(sp_1, 'c', 2, 'b', edges_in_layer_2['b'][0])

    left_corner_site_index = int(sp_1.index(sites_in_edge_1[0]))

    modified_structure = cut_facet(sp_1, left_corner_site_index, tuple(supercell_matrix@rot_left_mi), dis_tol=1e-03)

    right_corner_site_index = int(modified_structure.index(sites_in_edge_2[0]))

    modified_structure = cut_facet(modified_structure, right_corner_site_index, tuple(supercell_matrix@rot_right_mi))

    right_corner_site_index_2 = int(modified_structure.index(sites_in_edge_2[0]))

    # Use a small negative tolerance to delete the cutting plane atoms, which is S, so that Mn-terminated facet is created
    modified_structure = cut_facet(modified_structure, right_corner_site_index_2, tuple(supercell_matrix@rot_base_mi), dis_tol=-1e-3)

    # Delete the top two layers of atoms to reduce the calculation cost because they are highly uncoordinated (optional)
    c_layers = get_abc_layers(modified_structure, frac_coords_decimals=4)['c'][1]
    top_layer_atoms = [modified_structure.index(site) for site in modified_structure if np.round(site.frac_coords[2], decimals=4) == c_layers[-1]]
    second_top_layer_atoms = [modified_structure.index(site) for site in modified_structure if np.round(site.frac_coords[2], decimals=4) == c_layers[-2]]
    atoms_to_remove = top_layer_atoms + second_top_layer_atoms
    modified_structure.remove_sites(atoms_to_remove)

    wedge = scale_wedge_lattice(modified_structure, vacuum_size)

    directory = OUTPUT_DIR / "2-21_00-1_-221" / f"NL_{b_repeats*L_unit_cell-1}"
    directory.mkdir(parents=True, exist_ok=True)

    incar = INCAR_TAGS.copy()
    generate_vasp_inputs(wedge, directory, "r2SCAN", incar)
