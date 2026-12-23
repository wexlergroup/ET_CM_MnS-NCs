from pathlib import Path
import csv

from pymatgen.core.surface import Structure

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
mns_str_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "WZ_MnS" / "CONTCAR"
wz_MnS = Structure.from_file(mns_str_path)

hkl_list = {
        (0, 0, 1),
        (0, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (1, 1, 0),
        (1, 1, 1),
        (-1, -1, -1)
}

special_hkl = [(0, 0, 1), (0, 0, -1), (1, 0, 1), (-1, 0, -1), (1, 1, 1), (-1, -1, -1)]  # WZ special cases
all_hkl = []
identical_hkl = {}
recp = wz_MnS.lattice.reciprocal_lattice_crystallographic
recp_symm_ops = wz_MnS.lattice.get_recp_symmetry_operation(1e-3)

for idx, hkl in enumerate(hkl_list):
    planes = []
    for op in recp_symm_ops:
        transformed_hkl = tuple(int(x) for x in op.operate(hkl))
        if (hkl not in special_hkl or hkl[-1] == transformed_hkl[-1]) and transformed_hkl not in all_hkl:
            all_hkl.append(transformed_hkl)
            planes.append(transformed_hkl)

                
            
    identical_hkl[hkl] = planes.copy()



output_csv = SCRIPT_DIR / "identical_hkl.csv"

with output_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["{hkil}", "count" ,"symmetrically equivalent (hkil)"])
    for hkl in sorted(identical_hkl):
        planes = sorted(identical_hkl[hkl])
        i = -(hkl[0] + hkl[1])
        hkl_str = f"{{{hkl[0]} {hkl[1]} {i} {hkl[2]}}}"
        planes_str = "; ".join(
            "({} {} {} {})".format(p[0], p[1], -(p[0] + p[1]), p[2]) for p in planes
        )
        count = len(planes)
        writer.writerow([hkl_str, count, planes_str])

print(f"Saved identical_hkl to {output_csv.resolve()}")