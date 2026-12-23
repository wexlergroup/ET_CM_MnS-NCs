from pathlib import Path
import csv

from pymatgen.core.surface import Structure

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]
mns_str_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "ZB_MnS" / "CONTCAR"
zb_MnS = Structure.from_file(mns_str_path)

hkl_list = {
        (1, 0, 0),
        (1, 1, 0),
        (1, 1 ,1),
        (-1, -1, -1),
        (2, 1, 0),
        (2, 1, 1),
        (-2, -1, -1),
        (2, 2, 1),
        (-2, -2, -1),
}

special_hkl = [(1, 1, 1), (-1, -1, -1), (2, 1, 1), (-2, -1, -1), (2, 2, 1), (-2, -2, -1)]  # ZB special case
all_hkl = []
identical_hkl = {}
recp = zb_MnS.lattice.reciprocal_lattice_crystallographic
recp_symm_ops = zb_MnS.lattice.get_recp_symmetry_operation(1e-2)

for idx, hkl in enumerate(hkl_list):
    planes = []
    for op in recp_symm_ops:
        transformed_hkl = tuple(int(x) for x in op.operate(hkl))
        if transformed_hkl not in all_hkl:
            if hkl not in special_hkl:
                all_hkl.append(transformed_hkl)
                planes.append(transformed_hkl)
            
            else:
                orig_abs = [abs(x) for x in hkl]
                rot_abs = [abs(x) for x in transformed_hkl]

                # Count negative numbers in each tuple
                orig_neg_count = sum(1 for x in hkl if x < 0)
                rot_neg_count = sum(1 for x in transformed_hkl if x < 0)

                # Check if both have odd or both have even number of negatives
                same_parity = orig_neg_count % 2 == rot_neg_count % 2

                # Check if absolute values are the same (in any order)
                same_abs_values = sorted(orig_abs) == sorted(rot_abs)

                if same_abs_values and same_parity:
                    all_hkl.append(transformed_hkl)
                    planes.append(transformed_hkl)

    identical_hkl[hkl] = planes.copy()



output_csv = SCRIPT_DIR / "identical_hkl.csv"

with output_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["{hkl}", "count" ,"symmetrically equivalent (hkl)"])
    for hkl in sorted(identical_hkl):
        planes = sorted(identical_hkl[hkl])
        miller_str = f"{{{hkl[0]} {hkl[1]} {hkl[2]}}}"
        planes_str = "; ".join("({} {} {})".format(*p) for p in planes)
        count = len(planes)
        writer.writerow([miller_str, count, planes_str])

print(f"Saved identical_hkl to {output_csv.resolve()}")