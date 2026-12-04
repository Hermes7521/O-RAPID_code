import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
import pandas as pd
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PREDICTIONS_XLSX = SCRIPT_DIR / "source_data" / "predictions.xlsx"
OUTPUT_DIR = SCRIPT_DIR / "outputs"


def main():
    if not PREDICTIONS_XLSX.exists():
        print(f"Error: {PREDICTIONS_XLSX} not found")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    test_df = pd.read_excel(PREDICTIONS_XLSX, sheet_name="violin_test")
    trans_df = pd.read_excel(PREDICTIONS_XLSX, sheet_name="violin_train")
    # file_non_generative = trans_df[trans_df['dilution'] != 'generative']
    test_df=test_df.groupby(['metadata', 'label'])['pred'].mean().reset_index()  
    trans_df=trans_df.groupby(['metadata', 'label'])['pred'].mean().reset_index()
    test_array = test_df.to_numpy()     
    trans_array = trans_df.to_numpy()
   
    train_good=[]
    train_poor=[]
    test_good=[]
    test_poor=[]
    for i , trans_e in enumerate(trans_array):
        if trans_e[1] == 0.0:
            train_good.append(trans_e[2])
        elif trans_e[1] == 1.0:
            train_poor.append(trans_e[2])    
    for i , test_e in enumerate(test_array):
        if test_e[1] == 0.0:
            test_good.append(test_e[2])
        elif test_e[1] == 1.0:
            test_poor.append(test_e[2])  
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Prepare data
    data = [train_good, train_poor, test_good, test_poor]
    labels = ['Train\nGood', 'Train\nPoor', 'Test\nGood', 'Test\nPoor']
    n_values = [len(train_good), len(train_poor), len(test_good), len(test_poor)]
    colors = ['#808080', '#D2691E', '#2E8B57', '#B22222']

    # Create violin plot
    violin_parts = ax.violinplot(data, positions=range(4), widths=0.6, showmeans=False, showmedians=False)

    # Customize violin colors
    for i, pc in enumerate(violin_parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.8)

    # Add box plots on top for better visibility of quartiles
    box_parts = ax.boxplot(data, positions=range(4), widths=0.1, patch_artist=False,
                          boxprops=dict(color='black', linewidth=1.5),
                          whiskerprops=dict(color='black', linewidth=1.5),
                          capprops=dict(color='black', linewidth=1.5),
                          medianprops=dict(color='white', linewidth=2))

    # Add mean markers (white circles)
    for i, dataset in enumerate(data):
        mean_val = np.mean(dataset)
        ax.plot(i, mean_val, 'o', color='white', markersize=8, markeredgecolor='black', markeredgewidth=1)

    # Add sample size annotations
    for i, n in enumerate(n_values):
        ax.text(i, 1.15, f'n = {n}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Customize the plot
    ax.set_ylim(0, 1.2)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold', color='black')

    # Add grid
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)

    # Set y-axis ticks
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Add subplot label
    ax.text(-0.7, 1.1, 'd', fontsize=16, fontweight='bold')

    # Adjust layout
    plt.tight_layout()

    # Save the plot as PNG
    output_path = OUTPUT_DIR / 'violin_plot.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Plot saved as '{output_path}'")

if __name__ == "__main__":
    main()