import os
from pathlib import Path
import csv

from pymatgen.core.surface import Structure

parent_two_levels = Path.cwd().parents[1]
mns_str_path = os.path.join(parent_two_levels, "bulk_structures/RS-MnS/r2SCAN/CONTCAR")
rs_MnS = Structure.from_file(mns_str_path)

hkl_list = {
    (0, 1, 0),
    (1, 0 ,0),
    (1, 0 ,1),
    (1, 1, 0),
    (1, 1, 1),
    (1, 2, 0),
    (1, 2, 1),
    (2, 0, 1),
    (2, 1, 0),
    (2, 1, 1),
    (2, 1, 2),
    (2, 2, 1),
    (1, 3, 0),
    (1, 3, 1),
    (2, 3, 0),
    (2, 3, 1),
    (2, 3, 2),
    (3, 0, 1),
    (3, 0, 2),
    (3, 1, 0),
    (3, 1, 1),
    (3, 1, 2),
    (3, 1, 3),
    (3, 2, 0),
    (3, 2, 1),
    (3, 2, 2),
    (3, 2, 3),
    (3, 3, 1),
    (3, 3, 2),
}

all_hkl = []
identical_hkl = {}
recp = rs_MnS.lattice.reciprocal_lattice_crystallographic
recp_symm_ops = rs_MnS.lattice.get_recp_symmetry_operation(1e-5)

for idx, miller in enumerate(hkl_list):
    planes = []
    for op in recp_symm_ops:
        transformed_miller = tuple(int(x) for x in op.operate(miller))
        if transformed_miller in all_hkl:
            continue
        else:
            all_hkl.append(transformed_miller)
            planes.append(transformed_miller)
        
    identical_hkl[miller] = planes.copy()



output_csv = Path("./identical_hkl.csv")

with output_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["{hkl}", "count" ,"symmetrically equivalent (hkl)"])
    for miller in sorted(identical_hkl):
        planes = sorted(identical_hkl[miller])
        miller_str = f"{{{miller[0]} {miller[1]} {miller[2]}}}"
        planes_str = "; ".join("({} {} {})".format(*p) for p in planes)
        count = len(planes)
        writer.writerow([miller_str, count, planes_str])

print(f"Saved identical_hkl to {output_csv.resolve()}")