from pathlib import Path
import numpy as np
import csv

from pymatgen.core.structure import Structure


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]
mns_str_path = PROJECT_ROOT / "r2SCAN_optimized_MnS_polymorphs" / "RS_MnS" / "CONTCAR"
rs_MnS = Structure.from_file(mns_str_path)

recp_symm_ops = rs_MnS.lattice.get_recp_symmetry_operation(1e-5)


# unit transformation
eV_to_J = 1.602176634e-19
ang_to_m = 1e-10
unit_transform = eV_to_J / ang_to_m**2


# chemical potential independent
rs_010 = 0.0257327146067409             # eV/(Å^2)
rs_100 = 0.0267541375207514             # eV/(Å^2)
rs_101 = 0.0566263676155669             # eV/(Å^2)
rs_110 = 0.0571945205330619             # eV/(Å^2)

rs_120 = 0.0422008277460779             # eV/(Å^2)
rs_121 = 0.0730549458254112             # eV/(Å^2)
rs_201 = 0.0426309850923646             # eV/(Å^2)
rs_210 = 0.0425656359899241             # eV/(Å^2)
rs_211 = 0.0725737414846805             # eV/(Å^2)
rs_212 = 0.0710629853586595             # eV/(Å^2)
rs_221 = 0.0710943220764571             # eV/(Å^2)

rs_130 = 0.037618398362732             # eV/(Å^2)
rs_230 = 0.0475187117472489             # eV/(Å^2)
rs_231 = 0.0578600471873729             # eV/(Å^2)
rs_232 = 0.0710672012980855             # eV/(Å^2)
rs_301 = 0.0383491355306582             # eV/(Å^2)
rs_302 = 0.0479747847744212             # eV/(Å^2)
rs_310 = 0.0382046936145458             # eV/(Å^2)

rs_312 = 0.0586696782805688             # eV/(Å^2)
rs_320 = 0.0476953944697739             # eV/(Å^2)
rs_321 = 0.0578048809604358             # eV/(Å^2)
rs_322 = 0.0849409268300869
rs_323 = 0.0921498942179117             # eV/(Å^2)
rs_332 = 0.0801538108078753             # eV/(Å^2)


# chemical potential dependent
gamma_S_111_S = -2                      # N_Mn - N_S
A_111 = 23.4255246180017                # Å^2
rs_111_S = 0.0596638025312756           # eV/(Å^2) at Delta_mu is 0 
rs_111_Mn = 0.20295989961934           # eV/(Å^2) at Delta_mu is 0 

gamma_S_131_S = -2                      # N_Mn - N_S
A_131 = 44.845114647911                 # Å^2
rs_131_S = 0.0383091645207797           # eV/(Å^2) at Delta_mu is 0
rs_131_Mn = 0.140946838348521           # eV/(Å^2) at Delta_mu is 0 

gamma_S_311_S = -2                      # N_Mn - N_S
A_311 = 44.8621405021277                # Å^2
rs_311_S = 0.0361363469699609           # eV/(Å^2) at Delta_mu is 0
rs_311_Mn = 0.126422570602287           # eV/(Å^2) at Delta_mu is 0 

gamma_S_313_S = -2                      # N_Mn - N_S
A_313 = 58.9615778643536                # Å^2
rs_313_S = 0.0504818728197493           # eV/(Å^2) at Delta_mu is 0 
rs_313_Mn = 0.138804869568254            # eV/(Å^2) at Delta_mu is 0 

gamma_S_331_S = -2                      # N_Mn - N_S
A_331 = 58.9486283801351                # Å^2
rs_331_S = 0.0514264870668579           # eV/(Å^2) at Delta_mu is 0 
rs_331_Mn = 0.142426199823664            # eV/(Å^2) at Delta_mu is 0 


delta_mu_S_list = np.linspace(-2.2, -0.1, 100)
rows = []
csv_path = SCRIPT_DIR / "surface_energy_data.csv"

for delta_mu_S in delta_mu_S_list:
    # chemical potential independent surface energies in J/m^2
    y_010 = rs_010 * unit_transform
    y_100 = rs_100 * unit_transform
    y_101 = rs_101 * unit_transform
    y_110 = rs_110 * unit_transform
    y_120 = rs_120 * unit_transform
    y_121 = rs_121 * unit_transform
    y_201 = rs_201 * unit_transform
    y_210 = rs_210 * unit_transform
    y_211 = rs_211 * unit_transform
    y_212 = rs_212 * unit_transform
    y_221 = rs_221 * unit_transform
    y_130 = rs_130 * unit_transform
    y_230 = rs_230 * unit_transform
    y_231 = rs_231 * unit_transform
    y_232 = rs_232 * unit_transform
    y_301 = rs_301 * unit_transform
    y_302 = rs_302 * unit_transform
    y_310 = rs_310 * unit_transform
    y_312 = rs_312 * unit_transform
    y_320 = rs_320 * unit_transform
    y_321 = rs_321 * unit_transform
    y_322 = rs_322 * unit_transform
    y_323 = rs_323 * unit_transform
    y_332 = rs_332 * unit_transform


    # chemical potential dependent
    y_111_S = (rs_111_S + gamma_S_111_S*delta_mu_S/(2*A_111)) * unit_transform
    y_111_Mn = (rs_111_Mn + (-gamma_S_111_S)*delta_mu_S/(2*A_111)) * unit_transform
    y_111 = min(y_111_S, y_111_Mn)

    y_131_S = (rs_131_S + gamma_S_131_S*delta_mu_S/(2*A_131)) * unit_transform
    y_131_Mn = (rs_131_Mn + (-gamma_S_131_S)*delta_mu_S/(2*A_131)) * unit_transform
    y_131 = min(y_131_S, y_131_Mn)

    y_311_S = (rs_311_S + gamma_S_311_S*delta_mu_S/(2*A_311)) * unit_transform
    y_311_Mn = (rs_311_Mn + (-gamma_S_311_S)*delta_mu_S/(2*A_311)) * unit_transform
    y_311 = min(y_311_S, y_311_Mn)

    y_313_S = (rs_313_S + gamma_S_313_S*delta_mu_S/(2*A_313)) * unit_transform
    y_313_Mn = (rs_313_Mn + (-gamma_S_313_S)*delta_mu_S/(2*A_313)) * unit_transform
    y_313 = min(y_313_S, y_313_Mn)

    y_331_S = (rs_331_S + gamma_S_331_S*delta_mu_S/(2*A_331)) * unit_transform
    y_331_Mn = (rs_331_Mn + (-gamma_S_331_S)*delta_mu_S/(2*A_331)) * unit_transform
    y_331 = min(y_331_S, y_331_Mn)

    distinct_surface_energy = {
                                (0, 1, 0): y_010,
                                (1, 0 ,0): y_100,
                                (1, 0 ,1): y_101,
                                (1, 1, 0): y_110,
                                (1, 1, 1): y_111,
                                (1, 2, 0): y_120,
                                (1, 2, 1): y_121,
                                (2, 0, 1): y_201,
                                (2, 1, 0): y_210,
                                (2, 1, 1): y_211,
                                (2, 1, 2): y_212,
                                (2, 2, 1): y_221,
                                (1, 3, 0): y_130,
                                (1, 3, 1): y_131,
                                (2, 3, 0): y_230,
                                (2, 3, 1): y_231,
                                (2, 3, 2): y_232,
                                (3, 0, 1): y_301,
                                (3, 0, 2): y_302,
                                (3, 1, 0): y_310,
                                (3, 1, 1): y_311,
                                (3, 1, 2): y_312,
                                (3, 1, 3): y_313,
                                (3, 2, 0): y_320,
                                (3, 2, 1): y_321,
                                (3, 2, 2): y_322,
                                (3, 2, 3): y_323,
                                (3, 3, 1): y_331,
                                (3, 3, 2): y_332,
    }

    all_m_se_dic = {}

    for hkl in distinct_surface_energy.keys():
        for op in recp_symm_ops:
            op_hkl = tuple(int(x) for x in op.operate(hkl))
            if op_hkl not in all_m_se_dic.keys():
                all_m_se_dic[op_hkl] = distinct_surface_energy[hkl]

    for miller, energy in all_m_se_dic.items():
        
        rows.append([
            round(float(delta_mu_S), 4),
            f"({miller[0]}, {miller[1]}, {miller[2]})",
            round(float(energy), 6)
        ])

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    
    writer.writerow(["delta_mu_S", "miller_index", "surface_energy_J_per_m2"])
    writer.writerows(rows)

print(f"Saved to: {csv_path}  (rows={len(rows)})")