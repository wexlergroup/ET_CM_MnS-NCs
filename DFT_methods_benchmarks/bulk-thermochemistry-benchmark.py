import os
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def MnS_thermo_benckmark_plot(data):

    custom_params = {"xtick.bottom": True, "xtick.top": False, "ytick.left": True,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelsize": 30, "xtick.labelsize": 22, "ytick.labelsize": 22,
                     "legend.fontsize": 18, "legend.title_fontsize": 18}

    sns.set_theme(context='talk', style='white', font='Arial', font_scale=1, rc=custom_params)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.set_ylim(-0.35, 1.80)
    sns.barplot(data=data, x="s_functional", y="relative_E /eV", hue="species", linewidth=0.1)

    ax1.set_xlabel('')
    ax1.set_ylabel('$E_i-E_{wurtzite}$ /eV')

    ticks, labels = plt.xticks()
    plt.xticks(ticks, labels, ha='right')
    plt.xticks(rotation=25)
    ax1.set_xticklabels(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10', 'HSE06', 'HSE06+D3'])
    # ax1.set_xticklabels(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10'])
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.25))
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax1.legend(title='MnS Polymorphs', ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1), edgecolor='0.66',
               shadow=True)

    ax2 = ax1.twinx()

    y1_min, y1_max = ax1.get_ylim()
    ax2.set_ylim(96.48 * y1_min, 96.48 * y1_max)
    ax2.set_ylabel('$E_i-E_{wurtzite}$ /kJ$\cdot$mol$^{-1}$')
    ax2.yaxis.set_major_locator(plt.MultipleLocator(25))

    plt.axhline(0, color='gray', linewidth=1.5, linestyle='--')

    plt.savefig('MnS_thermo_benchmark.pdf', format='pdf', dpi=330, bbox_inches='tight')

    plt.show()

def MnS2_thermo_benckmark_plot(data):

    custom_params = {"xtick.bottom": True, "xtick.top": False, "ytick.left": True,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelsize": 30, "xtick.labelsize": 22, "ytick.labelsize": 22,
                     "legend.fontsize": 16, "legend.title_fontsize": 18}

    sns.set_theme(context='talk', style='white', font='Arial', font_scale=1, rc=custom_params)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.set_ylim(-1.1, 1.60)
    sns.barplot(data=data, x="s_functional", y="relative_E /eV", hue="species", linewidth=0.1)

    ax1.set_xlabel('')
    ax1.set_ylabel('$E_i-E_{trigonal}$ /eV')

    ticks, labels = plt.xticks()
    plt.xticks(ticks, labels, ha='right')
    plt.xticks(rotation=25)
    ax1.set_xticklabels(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10', 'HSE06', 'HSE06+D3'])
    # ax1.set_xticklabels(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10'])
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.25))
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax1.legend(title='MnS$_2$ Polymorphs', ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1), edgecolor='0.66',
               shadow=True)

    ax2 = ax1.twinx()

    y1_min, y1_max = ax1.get_ylim()
    ax2.set_ylim(96.48 * y1_min, 96.48 * y1_max)
    ax2.set_ylabel('$E_i-E_{trigonal}$ /kJ$\cdot$mol$^{-1}$')
    ax2.yaxis.set_major_locator(plt.MultipleLocator(25))

    plt.axhline(0, color='gray', linewidth=1.5, linestyle='--')

    plt.savefig('MnS2_thermo_benchmark.pdf', format='pdf', dpi=330, bbox_inches='tight')

    plt.show()

if __name__ == "__main__":
    # plt.rcParams['font.family'] = 'Arial'

    cwd = os.getcwd()
    parent_directory = os.path.dirname(cwd)
    file_name = os.path.join(parent_directory, '20240430-thermo4bulks.xlsx')

    total_data = pd.read_excel(file_name, sheet_name='bulk-thermo-plot', usecols=range(1, 7))
    MnS_data = total_data[total_data["species"].isin(['*rock salt', '*wurtzite', '*zinc blende', '*CsCl'])]
    # MnS_E_data = MnS_data[MnS_data["s_functional"].isin(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10',
    #                                                      'R2SCAN', 'R2SCAN+rVV10'])]

    MnS2_data = total_data[total_data["species"].isin(['trigonal omega-like', 'trigonal', '*marcasite', '*pyrite'])]
    # MnS2_E_data = MnS2_data[MnS2_data["s_functional"].isin(['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10',
    #                                                         'R2SCAN', 'R2SCAN+rVV10'])]

    MnS_thermo_benckmark_plot(MnS_data)

    MnS2_thermo_benckmark_plot(MnS2_data)