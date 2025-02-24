import os
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def formationE_thermo_benckmark_plot(data):

    custom_params = {"xtick.bottom": True, "xtick.top": False, "ytick.left": True,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelsize": 30, "xtick.labelsize": 20, "ytick.labelsize": 22,
                     "legend.fontsize": 14.5, "legend.title_fontsize": 12}

    sns.set_theme(context='talk', style='white', font='Arial', font_scale=1, rc=custom_params)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.set_ylim(-6.2, 1.5)
    ax1.yaxis.set_major_locator(plt.MultipleLocator(1))
    barplot = sns.barplot(data=data, x="reactions", y="delta_E /eV", hue="r_functional", linewidth=1)

    bars_EXP_298K = list(range(24, 28))
    bars_EXP_0K = list(range(28, 32))
    while bars_EXP_298K:
        i = bars_EXP_298K[0]
        barplot.patches[i].set_edgecolor('#2b8282')
        barplot.patches[i].set_facecolor('none')
        barplot.patches[i].set_linewidth(1.5)
        # barplot.patches[i].set_linestyle(':')
        del bars_EXP_298K[0]

    while bars_EXP_0K:
        j = bars_EXP_0K[0]
        barplot.patches[j].set_edgecolor('#a51417')
        barplot.patches[j].set_facecolor('none')
        barplot.patches[j].set_linewidth(1.5)
        # barplot.patches[j].set_linestyle('-.')
        del bars_EXP_0K[0]

    handles, labels = barplot.get_legend_handles_labels()  # two lists
    handles[-2] = barplot.patches[24]
    handles[-1] = barplot.patches[28]
    # print(handles)
    new_labels = ['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10',
                  r'EXP $\Delta H$(298.15K)', r'$\sim$EXP $\Delta H$(0K)']
    ax1.legend(title='', ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1), edgecolor='0.66',
               shadow=True, handles=handles, labels=new_labels)

    plt.xticks(rotation=10)
    # ticks, labels = plt.xticks()
    # plt.xticks(ticks, labels, ha='right')

    ax1.set_xticklabels([r'Mn(s) + Cl$_2$(g) $\rightarrow$ MnCl$_2$(s)', r'Mn(s) + 2I(s) $\rightarrow$ MnI$_2$(s)',
                         r'Mn(s) + S(s) $\rightarrow$ MnS(rs)', r'Mn(s) + 2S(s) $\rightarrow$ MnS$_2$(py)'])
    ax1.set_xlabel('')

    ax1.set_ylabel('$\Delta E$ /eV')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    ax2 = ax1.twinx()
    y1_min, y1_max = ax1.get_ylim()
    ax2.set_ylim(96.48 * y1_min, 96.48 * y1_max)
    ax2.yaxis.set_major_locator(plt.MultipleLocator(100))
    ax2.set_ylabel('$\Delta E$ /kJ$\cdot$mol$^{-1}$', labelpad=12)

    # handles, labels = barplot.get_legend_handles_labels()       # two lists
    # new_labels = ['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10',
    #               r'EXP $\Delta H$(298.15K)', r'$\sim$EXP $\Delta H$(0K)']
    # ax1.legend(title='', ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1), edgecolor='0.66',
    #            shadow=True, handles=handles, labels=new_labels)

    plt.axhline(0, color='gray', linewidth=1.5, linestyle='--')

    plt.savefig('formation_E_thermo_benchmark.pdf', format='pdf', dpi=330, bbox_inches='tight')

    plt.show()

def replacementE_thermo_benckmark_plot(data):

    custom_params = {"xtick.bottom": True, "xtick.top": False, "ytick.left": True,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelsize": 30, "xtick.labelsize": 20, "ytick.labelsize": 22,
                     "legend.fontsize": 12, "legend.title_fontsize": 12}

    sns.set_theme(context='talk', style='white', font='Arial', font_scale=1, rc=custom_params)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.set_ylim(-3.6, 1.3)
    barplot = sns.barplot(data=data, x="reactions", y="delta_E /eV", hue="r_functional", linewidth=1)

    bars_EXP_298K = list(range(24, 27))
    bars_EXP_0K = list(range(27, 30))
    while bars_EXP_298K:
        i = bars_EXP_298K[0]
        barplot.patches[i].set_edgecolor('#2b8282')
        barplot.patches[i].set_facecolor('none')
        barplot.patches[i].set_linewidth(1.5)
        # barplot.patches[i].set_linestyle(':')
        del bars_EXP_298K[0]

    while bars_EXP_0K:
        j = bars_EXP_0K[0]
        barplot.patches[j].set_edgecolor('#a51417')
        barplot.patches[j].set_facecolor('none')
        barplot.patches[j].set_linewidth(1.5)
        # barplot.patches[j].set_linestyle('-.')
        del bars_EXP_0K[0]


    handles, labels = barplot.get_legend_handles_labels()  # two lists
    handles[-2] = barplot.patches[24]
    handles[-1] = barplot.patches[27]
    # print(handles)
    new_labels = ['PBE', 'PBE+D3', 'SCAN', 'SCAN+rVV10', 'r$^2$SCAN', 'r$^2$SCAN+rVV10', 'HSE06', 'HSE06+D3',
                  r'EXP $\Delta H$(298.15K)', r'$\sim$EXP $\Delta H$(0K)']
    ax1.legend(title='', ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1), edgecolor='0.66',
               shadow=True, handles=handles, labels=new_labels)



    # for patch in barplot.patches:
    #     print(patch)
    # print(barplot.patches[0])

    plt.xticks(rotation=10)
    # ticks, labels = plt.xticks()
    # plt.xticks(ticks, labels, ha='right')

    ax1.set_xticklabels([r'MnS(rs) + Cl$_2$(g) $\rightarrow$ MnCl$_2$(s) + S(s)',
                         r'MnS(rs) + 2I(s) $\rightarrow$ MnI$_2$(s) + S(s)',
                         r'MnS(rs) + S(s)  $\rightarrow$ MnS$_2$(py)'])

    ax1.set_xlabel('')
    ax1.set_ylabel('$\Delta E$ /eV')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2 = ax1.twinx()
    y1_min, y1_max = ax1.get_ylim()
    ax2.set_ylim(96.48 * y1_min, 96.48 * y1_max)
    ax2.set_ylabel('$\Delta E$ /kJ$\cdot$mol$^{-1}$', labelpad=12)

    plt.axhline(0, color='gray', linewidth=1.5, linestyle='--')

    plt.savefig('replacement_E_thermo_benchmark.pdf', format='pdf', dpi=330, bbox_inches='tight')

    plt.show()


if __name__ == "__main__":
    # plt.rcParams['font.family'] = 'Arial'

    cwd = os.getcwd()
    parent_directory = os.path.dirname(cwd)
    file_name = os.path.join(parent_directory, '20240430-thermo4bulks.xlsx')

    reac_E_data = pd.read_excel(file_name, sheet_name='bulk-thermo-plot', usecols=range(7, 11))

    formation_E_data = reac_E_data[reac_E_data["r_index"] == 'formation']
    formationE_thermo_benckmark_plot(formation_E_data)

    replacement_E_data = reac_E_data[reac_E_data["r_index"] == 'replacement']
    replacementE_thermo_benckmark_plot(replacement_E_data)



