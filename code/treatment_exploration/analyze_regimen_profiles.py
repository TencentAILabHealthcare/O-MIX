# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# In silico regimen-profile normalization and subgroup analysis for TransNEO.

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from pathlib import Path
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score

# ==========================================
# User configuration
# ==========================================
CSV_PATH = "../../results/treatment_exploration/in_silico_validation_results.csv"
OUTPUT_DIR = "../../results/treatment_exploration/regimen_plots"
Treatment_color_maps = {
        0: "#d5c5eb",  # Soft lavender (T)
        1: "#f2b8c6",  # Dusty pink (T + H) - pink variant of T indicating added H
        2: "#9cbce3",  # Cornflower blue (A + H) - distinct cool blue for A + H backbone
        3: "#f2c7a7",  # Peach orange (T + H -> A) - warmer tone paired with T -> A
        4: "#f5e3bf",  # Cream yellow (T -> A)
        5: "#f8d1ee",  # Pastel lilac (A -> T + H) - distinct tone paired with A -> T
        6: "#c3f5d4"   # Mint green (A -> T)
    }
# Treatment ID to regimen label mapping
Treatment_maps = {
    0: 'T',
    1: 'T + H',
    2: 'A + H',
    3: 'T + H → A',
    4: 'T → A',
    5: 'A → T + H',
    6: 'A → T'
}

SUBTYPE_MAP = {0: 'Basal', 1: 'Her2', 2: 'LumA', 3: 'LumB', 4: 'Normal'}
TREATMENT_COLS = [f'Prob_Treatment_{i}' for i in range(7)]

# ==========================================
# Core function: dual-mode normalization
# ==========================================

def load_and_normalize_data(csv_path, mode='all'):
    """
    Load predictions and apply dual-mode fold-wise global min-max normalization.
    mode='all': normalize across all 7 treatment regimens.
    mode='non_her2': normalize only across the 3 chemotherapy regimens [0, 4, 6].
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")
    
    print(f"Loading results from {csv_path} (Mode: {mode})...")
    df = pd.read_csv(csv_path)

    # 1. Define columns to normalize
    if mode == 'non_her2':
        target_cols = [f'Prob_Treatment_{i}' for i in [0, 4, 6]]
    else:
        target_cols = [f'Prob_Treatment_{i}' for i in range(7)]

    # 2. Define fold-wise global min-max function
    def minmax_fold_global(group):
        all_values = group[target_cols].values.flatten()
        min_v = all_values.min()
        max_v = all_values.max()
        
        if max_v == min_v:
            denom = 1.0
        else:
            denom = max_v - min_v

        for col in target_cols:
            group[f'Norm_{col}'] = (group[col] - min_v) / denom
            
        return group

    print(f"Applying Global Fold-wise Min-Max Normalization on {len(target_cols)} cols...")
    df_norm = df.groupby('Fold', group_keys=False).apply(minmax_fold_global)
    
    df_norm['Subtype_Name'] = df_norm['Subtype_Code'].map(SUBTYPE_MAP)
    df_norm['Clinical_Outcome'] = df_norm['True_Label'].map({0: 'RD (Failure)', 1: 'pCR (Success)'})
    
    return df_norm

# ==========================================
# Helper function: map treatment ID to regimen name
# ==========================================
def map_treatment_name(df_plot):
    """Map Treatment_ID (int/str) to Treatment_Name."""
    df_plot['Treatment_ID'] = df_plot['Treatment_ID'].astype(int)
    df_plot['Treatment_Name'] = df_plot['Treatment_ID'].map(Treatment_maps)
    return df_plot

# ==========================================
# Plotting functions (dynamically using Treatment_maps)
# ==========================================

def plot_hypothesis_1_clean(df, save_dir):
    """Compare chemotherapy-only regimens (0, 4, 6) in Basal subtype."""
    print("Plotting Hypothesis 1 Clean (Chemo Only)...")
    df_basal = df[df['Subtype_Code'] == 0]
    
    valid_treatments = [0, 4, 6]
    valid_cols = [f'Norm_Prob_Treatment_{i}' for i in valid_treatments]
    
    df_plot = df_basal.melt(
        id_vars=['Sample_ID'], value_vars=valid_cols,
        var_name='Treatment_Raw', value_name='Norm_Score'
    )
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    
    # Map regimen names
    df_plot = map_treatment_name(df_plot)

    plt.figure(figsize=(8, 6))
    
    # Build color palette dynamically from Treatment_maps keys

    custom_pal = {
        Treatment_maps[0]: "#d5c5eb", 
        Treatment_maps[4]: "#f5e3bf", 
        Treatment_maps[6]: "#c3f5d4"
    }
    
    # Build x-axis order dynamically
    order_list = [Treatment_maps[i] for i in valid_treatments]
    
    sns.boxplot(data=df_plot, x='Treatment_Name', y='Norm_Score', palette=custom_pal, order=order_list, showfliers=False, width=0.6, saturation=1)
    
    plt.title("Basal Response for Different Thearpy Strategy", fontsize=18, fontweight='bold')
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.xlabel("")
    plt.ylim(-0.05, 1.05)

    plt.xticks(fontsize=18) # X-axis ticks (regimen names)
    plt.yticks(fontsize=16)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Hypothesis_1_Basal_Chemo_Comparison.png"), dpi=300)
    plt.close()

def plot_hypothesis_1_bonus(df, save_dir):
    """Plot Basal responder treatment trajectory with custom palette (blue, orange, pink)."""
    print("Plotting Improved Hypothesis 1 Bonus with Custom Colors...")
    
    # 1. Prepare data
    df_target = df[(df['Subtype_Code'] == 0) & (df['Original_Treatment_ID'] == 4) & (df['True_Label'] == 1)].copy()
    if len(df_target) == 0: return

    # Treatment ID order: T (0), T->A (4), A->T (6)
    valid_treats = [0, 4, 6]
    valid_cols = [f'Norm_Prob_Treatment_{i}' for i in valid_treats]
    
    df_plot = df_target.melt(id_vars=['Sample_ID'], value_vars=valid_cols, 
                             var_name='Treatment_Raw', value_name='Norm_Score')
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)
    
    # Get mapped regimen name order
    order_list = [Treatment_maps[i] for i in valid_treats]
    
    # Define custom palette
    custom_pal = {
        Treatment_maps[0]: '#5DADE2',    # T (blue)
        Treatment_maps[4]: '#EB984E',    # T->A (orange)
        Treatment_maps[6]: '#F7B2DCFF'  # A->T (pink)
    }

    # 2. Generate plot
    plt.figure(figsize=(9, 6))
    sns.set_style("white") # Remove background grid

    # --- A. Background distribution (boxplot) with translucent fill ---
    sns.boxplot(data=df_plot, x='Treatment_Name', y='Norm_Score', order=order_list,
                palette=custom_pal, width=0.25, fliersize=0, linewidth=1.5, 
                boxprops=dict(alpha=0.6), zorder=1)

    # --- B. Individual sample points ---
    sns.stripplot(data=df_plot, x='Treatment_Name', y='Norm_Score', order=order_list,
                  palette=custom_pal, alpha=0.8, size=5, jitter=0.1, zorder=2)

    # --- C. Mean trend line connecting the three regimens in dark gray ---
    sns.pointplot(data=df_plot, x='Treatment_Name', y='Norm_Score', order=order_list,
                  color='#566573', # Dark gray connecting line
                  markers='o', scale=1.1, errorbar=None, zorder=3)

    # 3. Styling
    plt.title(f"Treatment Trajectory: Basal Responders (n={len(df_target)})", fontsize=14, pad=20)
    plt.ylabel("Normalized Response Probability", fontsize=12)
    plt.xlabel("")
    plt.ylim(-0.05, 1.1)

    # Remove top and right spines
    sns.despine()
    
    # Show left y-axis tick marks
    plt.tick_params(axis='y', left=True, direction='out', length=5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Hypothesis_1_Bonus_Professional_Trajectory.png"), dpi=300)
    plt.close()

def plot_hypothesis_2(df, save_dir):
    """Plot Treatment 4 response across PAM50 subtypes."""
    print("Plotting Hypothesis 2...")
    df_t4 = df.copy()
    
    plt.figure(figsize=(8, 6))
    order = ['Basal', 'Her2', 'LumA', 'LumB', 'Normal']

    my_colors = ["#f7b8b8", "#f3c4e4", "#bbd3f0", "#a1aee0", "#b6ddb6"]
    sns.boxplot(data=df_t4, x='Subtype_Name', y='Norm_Prob_Treatment_4', order=order, palette=my_colors, saturation=1, showfliers=True)
    
    # Retrieve Treatment 4 display name
    treat_name = Treatment_maps[4]
    plt.title(f"Response for Treatment: {treat_name} \n Across PAM50 Subtypes", fontsize=18, fontweight='bold')
    plt.xlabel("PAM50 Subtypes", fontsize=18)
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.ylim(-0.05, 1.05)
    plt.xticks(fontsize=18) # X-axis ticks (subtype names)
    plt.yticks(fontsize=16)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Hypothesis_2_Treatment4_Cross_Subtype.png"), dpi=300)
    plt.close()

def plot_waterfall_final(df, save_dir):
    """Plot waterfall chart of predicted response in Basal patients treated with T -> A."""
    print("Plotting Final Waterfall Plot...")

    score_col = 'Norm_Prob_Treatment_4'
    id_col = 'Sample_ID'   # Update if sample ID column has a different name
    target_ids = ['T136', 'T008']

    target_subset = df[
        (df['Subtype_Code'] == 0) & 
        (df['Original_Treatment_ID'] == 4)
    ].copy()
    
    if len(target_subset['True_Label'].unique()) == 2:
        auc = roc_auc_score(target_subset['True_Label'], target_subset[score_col])
    else:
        auc = 0.0

    plot_data = target_subset.sort_values(
        by=score_col, 
        ascending=False
    ).reset_index(drop=True)

    plot_data['Index'] = plot_data.index
    plot_data['Rank'] = plot_data.index + 1

    print("\n========== Target Patient Ranks ==========")
    print(f"Reference subgroup: Basal patients treated with {Treatment_maps[4]}")
    print(f"Total patients = {len(plot_data)}")

    for pid in target_ids:
        matched = plot_data[plot_data[id_col].astype(str) == pid]

        if len(matched) == 0:
            print(f"{pid}: not found in this subgroup.")
            continue

        row = matched.iloc[0]
        outcome = "pCR" if row["True_Label"] == 1 else "RD"

        print(
            f"{pid}: rank {int(row['Rank'])}/{len(plot_data)}, "
            f"score = {row[score_col]:.4f}, "
            f"outcome = {outcome}"
        )

    colors = plot_data['True_Label'].map({0: '#f1beab', 1: '#84bddf'}).tolist()
    
    plt.figure(figsize=(8, 6))
    plt.bar(
        plot_data['Index'], 
        plot_data[score_col], 
        color=colors, 
        alpha=1.0, 
        width=0.8
    )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#84bddf", label=f'pCR (Success) n={len(target_subset[target_subset.True_Label == 1])}'),
        Patch(facecolor='#f1beab', label=f'RD (Failure) n={len(target_subset[target_subset.True_Label == 0])}')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=16)
    
    treat_name = Treatment_maps[4]
    plt.title(f"Basal Patients Treated with {treat_name}", fontsize=18, fontweight='bold')
    plt.xlabel("Individual Patients", fontsize=18)
    plt.ylabel("Predicted Probability", fontsize=18)

    plt.xticks([])
    plt.grid(False) 
    plt.yticks(fontsize=16)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Final_Waterfall_MinMax.png"), dpi=300)
    plt.close()


def plot_hypothesis_3(df, save_dir):
    """Plot alternative regimen efficacy for HER2 non-responders (mean + SEM style)."""
    print("Plotting Hypothesis 3 (Mean + SEM Style)...")
    
    df_her2_failed = df[(df['Subtype_Code'] == 1) & (df['Original_Treatment_ID'] == 5) & (df['True_Label'] == 0)].copy()
    if len(df_her2_failed) == 0: return

    norm_cols = [f'Norm_Prob_Treatment_{i}' for i in range(7)]
    df_plot = df_her2_failed.melt(id_vars=['Sample_ID'], value_vars=norm_cols, 
                                 var_name='Treatment_Raw', value_name='Norm_Score')
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)

    order_list = [Treatment_maps[i] for i in range(7)]
    
    # Custom palette for 7 regimens
    custom_pal_7 = ['#5DADE2', '#48C9B0', '#AF7AC5', '#EB984E', '#F7B2DCFF', '#EC7063', '#52BE80']

    plt.figure(figsize=(12, 6))
    sns.set_style("ticks")

    # --- 1. Background individual sample points ---
    sns.stripplot(data=df_plot, x='Treatment_Name', y='Norm_Score', order=order_list,
                  palette=custom_pal_7, alpha=0.3, size=3, jitter=0.2, zorder=1)

    # --- 2. Mean trend with standard error of the mean (SEM) ---
    # errorbar='se' displays SEM error bars for a cleaner summary than SD
    sns.pointplot(data=df_plot, x='Treatment_Name', y='Norm_Score', order=order_list,
                  palette=custom_pal_7, 
                  estimator='mean',     # Plot group means
                  errorbar='se',        # Show SEM error bars
                  capsize=0.1,          # Error bar cap width
                  markers='o', scale=0.8, err_kws={'linewidth': 1.5}, 
                  zorder=3)
    
    # Connecting line across group means in dark gray
    sns.lineplot(data=df_plot, x='Treatment_Name', y='Norm_Score', 
                 estimator='mean', errorbar=None, sort=False,
                 color='#5D6D7E', linewidth=1, alpha=0.8, zorder=2)

    # 3. Styling
    plt.title(f"Alternative Treatment Efficacy for Her2 Non-Responders (n={len(df_her2_failed)})", fontsize=14, pad=15)
    plt.ylabel("Mean Normalized Probability (±SEM)", fontsize=12)
    plt.xlabel("")
    plt.ylim(-0.05, 1.05)

    sns.despine()
    plt.tick_params(axis='y', left=True, direction='out')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Hypothesis_3_Her2_Failed_Mean_SEM.png"), dpi=300)
    plt.close()


def plot_hypothesis_4_luminal_B(df, save_dir):
    """Plot predicted response overview for Luminal B subtype only."""
    print("Plotting Hypothesis 4 (Luminal B only)...")
    
    # 1. Filter to Subtype_Code == 3 (Luminal B)
    df_lum = df[df['Subtype_Code'] == 3].copy()
    
    norm_cols = [f'Norm_Prob_Treatment_{i}' for i in range(7)]
    df_plot = df_lum.melt(id_vars=['Sample_ID', 'Subtype_Name'], 
                          value_vars=norm_cols, 
                          var_name='Treatment_Raw', 
                          value_name='Norm_Score')
    
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)

    plt.figure(figsize=(12, 6))
    
    order_list = [Treatment_maps[i] for i in range(7)]

    professional_palette = ['#d5c5eb', '#f2b8c6', '#9cbce3', '#f2c7a7', '#f5e3bf', "#f8d1ee", "#c3f5d4"]

    
    # 2. Center boxplots on ticks by setting hue='Treatment_Name' with legend=False
    sns.boxplot(
        data=df_plot, 
        x='Treatment_Name', 
        y='Norm_Score', 
        order=order_list,
        palette=professional_palette, # Custom regimen color palette
        hue='Treatment_Name', # Assign hue so palette maps per regimen
        saturation=1,
        legend=False          # Hide redundant legend
    )
    

    plt.title("Luminal B Response Overview", fontsize=18, fontweight='bold')
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.xlabel("")
    plt.ylim(-0.05, 1.05)

    plt.xticks(fontsize=18)
    plt.yticks(fontsize=16)
    
    # Uncomment below if x-axis labels overlap
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Hypothesis_4_LuminalB_Overview.png"), dpi=300)
    plt.close()

def plot_HER2(df, save_dir):
    df_lum = df[df['Subtype_Code'] == 1].copy()
    
    norm_cols = [f'Norm_Prob_Treatment_{i}' for i in range(7)]
    df_plot = df_lum.melt(id_vars=['Sample_ID', 'Subtype_Name'], 
                          value_vars=norm_cols, 
                          var_name='Treatment_Raw', 
                          value_name='Norm_Score')
    
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)

    plt.figure(figsize=(12, 6))
    
    order_list = [Treatment_maps[i] for i in range(7)]
    professional_palette = ['#d5c5eb', '#f2b8c6', '#9cbce3', '#f2c7a7', '#f5e3bf', "#f8d1ee", "#c3f5d4"]
    
    # 2. Center boxplots on ticks by setting hue='Treatment_Name' with legend=False
    sns.boxplot(
        data=df_plot, 
        x='Treatment_Name', 
        y='Norm_Score', 
        order=order_list,
        palette=professional_palette, # Custom regimen color palette
        hue='Treatment_Name', # Assign hue so palette maps per regimen
        legend=False, saturation=1          # Hide redundant legend
    )
    

    plt.title("HER2 Response Overview", fontsize=18, fontweight='bold')
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.xlabel("")
    plt.ylim(-0.05, 1.05)
    
    # Adjust tick font sizes
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=18)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "HER2_Response_Overview.png"), dpi=300)
    plt.close()

def plot_LuminalA(df, save_dir):
    df_lum = df[df['Subtype_Code'] == 2].copy()

    valid_treats = [0, 4, 6]
    valid_cols = [f'Norm_Prob_Treatment_{i}' for i in valid_treats]
    
    df_plot = df_lum.melt(id_vars=['Sample_ID'], value_vars=valid_cols, 
                             var_name='Treatment_Raw', value_name='Norm_Score')
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)

    plt.figure(figsize=(9, 6))
    
    order_list = [Treatment_maps[i] for i in valid_treats]
    professional_palette = ['#d5c5eb', '#f5e3bf', "#c3f5d4"]


    sns.boxplot(
        data=df_plot, 
        x='Treatment_Name', 
        y='Norm_Score', 
        order=order_list,
        palette=professional_palette, # Custom regimen color palette
        hue='Treatment_Name', # Assign hue so palette maps per regimen
        legend=False, saturation=1, showfliers=True
    )
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=18)
    
    plt.title("LuminalA Response Overview", fontsize=18, fontweight='bold')
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.xlabel("")
    plt.ylim(-0.05, 0.5)
    
    # Uncomment below if x-axis labels overlap
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "LuminalA_Response_Overview.png"), dpi=300)
    plt.close()


def plot_Normal(df, save_dir):
    df_lum = df[df['Subtype_Code'] == 4].copy()

    valid_treats = [0, 4, 6]
    valid_cols = [f'Norm_Prob_Treatment_{i}' for i in valid_treats]
    
    df_plot = df_lum.melt(id_vars=['Sample_ID'], value_vars=valid_cols, 
                             var_name='Treatment_Raw', value_name='Norm_Score')
    df_plot['Treatment_ID'] = df_plot['Treatment_Raw'].apply(lambda x: x.split('_')[-1])
    df_plot = map_treatment_name(df_plot)

    plt.figure(figsize=(9, 6))
    
    order_list = [Treatment_maps[i] for i in valid_treats]
    professional_palette = ['#d5c5eb', '#f5e3bf', "#c3f5d4"]


    sns.boxplot(
        data=df_plot, 
        x='Treatment_Name', 
        y='Norm_Score', 
        order=order_list,
        palette=professional_palette, # Custom regimen color palette
        hue='Treatment_Name', # Assign hue so palette maps per regimen
        legend=False, saturation=1, showfliers=True
    )
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=18)
    
    plt.title("Normal Response Overview", fontsize=18, fontweight='bold')
    plt.ylabel("Predicted Probability", fontsize=18)
    plt.xlabel("")
    plt.ylim(-0.05, 1.0)
    
    # Uncomment below if x-axis labels overlap
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Normal_Response_Overview.png"), dpi=300)
    plt.close()


# ==========================================
# Main execution
# ==========================================
def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    df_all = load_and_normalize_data(CSV_PATH, mode='all')
    df_nonHER2 = load_and_normalize_data(CSV_PATH, mode='non_her2')
    
    
    # plot_hypothesis_1_clean(df_nonHER2, OUTPUT_DIR)
    # plot_hypothesis_1_bonus(df_nonHER2, OUTPUT_DIR)
    # plot_hypothesis_2(df_nonHER2, OUTPUT_DIR)
    plot_waterfall_final(df_nonHER2, OUTPUT_DIR)
    
    # plot_hypothesis_3(df_all, OUTPUT_DIR)
    # plot_hypothesis_4_luminal_B(df_all, OUTPUT_DIR)

    # plot_HER2(df_all, OUTPUT_DIR)
    # plot_LuminalA(df_nonHER2, OUTPUT_DIR)
    # plot_Normal(df_nonHER2, OUTPUT_DIR)


if __name__ == "__main__":
    main()