import json
from pathlib import Path
import sys
sys.path.append("../")
import pandas as pd
from scipy.stats import zscore

with open('../../data/cellwhisper/human_disease/OMIM_gene_score.json', 'r') as f:
    omim_gene_sets = json.load(f)

used_gene_sets = omim_gene_sets.keys()

# Read parquet file
df = pd.read_parquet('../../data/cellwhisper/human_disease/gsva.parquet')

gene_set_col = df.columns[0] 
df = df.set_index(gene_set_col)

valid_cancer_sets = [gs for gs in used_gene_sets if gs in df.index]

print(f"Matched cancer gene sets in Parquet: {len(valid_cancer_sets)}")

# Extract matching rows (187, 14113)
cancer_df = df.loc[valid_cancer_sets]


save_path = "../../data/cellwhisper/human_disease/outputs/disease_similarity_matrix_youtu_omics_frozen_omix_t_pretrain_model_e5.pt.csv"


example_disease = 'wilms tumor' 
pcc_cdf_file = './figures/gsva_compare_similarity_omics_frozen_pcc_cdf.png'
cdf_path = f'./figures/gsva_cdf_{example_disease.replace(" ", "_")}_omics_frozen.png'
scatter_path = f'./figures/gsva_scatter_{example_disease.replace(" ", "_")}_omics_frozen.png'

# 187, 14113
similarity_df_ori = pd.read_csv(save_path)

# Handle similarity_df index (read_csv may load row names as the first column)
if 'Unnamed: 0' in similarity_df_ori.columns:
    similarity_df_ori = similarity_df_ori.set_index('Unnamed: 0')

similarity_df = pd.DataFrame(
    zscore(similarity_df_ori, axis=1),
    index=similarity_df_ori.index,
    columns=similarity_df_ori.columns
)
# Sanity check: values should now span both positive and negative ranges
print(f"Range before normalization: [{similarity_df_ori.iloc[0].min():.4f}, {similarity_df_ori.iloc[0].max():.4f}]")
print(f"Range after normalization: [{similarity_df.iloc[0].min():.4f}, {similarity_df.iloc[0].max():.4f}]")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import ks_2samp, pearsonr

# ==============================================================================
# 1. Data Loading & Alignment
# ==============================================================================

# Assumes cancer_df (GSVA) and similarity_df (AI) are loaded from above
# Perform alignment checks to prevent column misalignment


# 1. Take intersection to ensure rows (diseases) and columns (samples) match exactly
common_diseases = cancer_df.index.intersection(similarity_df.index)
common_samples = cancer_df.columns.intersection(similarity_df.columns)

print(f"Shapes before alignment: GSVA {cancer_df.shape}, AI {similarity_df.shape}")

# 2. Reindex data to enforce identical ordering
df_gsva = cancer_df.loc[common_diseases, common_samples].astype(float)
df_ai = similarity_df.loc[common_diseases, common_samples].astype(float)

print(f"Shape after alignment: {df_gsva.shape} (Samples: {len(common_samples)})")

# ==============================================================================
# 2. Statistical metric functions
# ==============================================================================

def calculate_signed_ks(ai_scores, gsva_scores):
    """
    Compute the signed KS-statistic.
    Splits samples into AI_score > 0 (selected) and <= 0 (others), then compares their GSVA score distributions.
    """
    # Split into groups
    mask_pos = ai_scores > 0
    gsva_pos = gsva_scores[mask_pos] # Selected samples
    gsva_neg = gsva_scores[~mask_pos] # All other samples
    
    if len(gsva_pos) == 0 or len(gsva_neg) == 0:
        return 0.0, 1.0 # Cannot compute
    
    # Compute KS statistic (distance)
    ks_stat, p_val = ks_2samp(gsva_pos, gsva_neg)
    
    # Determine sign: positive if the positive group has a higher median GSVA score
    sign = np.sign(np.median(gsva_pos) - np.median(gsva_neg))
    if sign == 0: sign = 1
    
    return ks_stat * sign, p_val

# ==============================================================================
# 3. Single-disease scatter plot and CDF
# ==============================================================================

def plot_disease_scatter_cdf(disease_name, df_ai, df_gsva):
    """
    Plot single-disease scatter plot and ECDF:
    1. Color scatter points by > 0 (red) vs <= 0 (blue)
    2. Annotate CDF plot with a vertical double-headed arrow for the KS statistic
    """
    if disease_name not in df_ai.index:
        print(f"Error: {disease_name} not found in data")
        return

    display_name = "Wilms tumor" if disease_name.lower() == "wilms tumor" else disease_name

    # 1. Extract data
    vec_ai = df_ai.loc[disease_name].values
    vec_gsva = df_gsva.loc[disease_name].values
    
    # 2. Compute metrics
    pcc, p_val_pcc = pearsonr(vec_gsva, vec_ai)
    
    # Split into groups
    mask_pos = vec_ai > 0
    gsva_pos = vec_gsva[mask_pos]   # Red group
    gsva_neg = vec_gsva[~mask_pos]  # Blue group
    
    ks_stat, p_val_ks = ks_2samp(gsva_pos, gsva_neg)
    
    # Determine sign of signed KS
    sign = np.sign(np.median(gsva_pos) - np.median(gsva_neg))
    signed_ks = ks_stat * (sign if sign != 0 else 1)

    # ==========================================
    # Plot 1: Scatter Plot
    # ==========================================
    plt.figure(figsize=(6, 5))  # Single figure size
    
    # Define colors: > 0 red, <= 0 blue
    colors = np.where(vec_ai > 0, '#d62728', '#1f77b4')
    
    # Plot scatter points
    plt.scatter(vec_gsva, vec_ai, c=colors, s=5, alpha=0.5)
    
    # Reference line and labels
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel('GSVA score for gene set', fontsize=20)
    plt.ylabel('O-MIX score', fontsize=20)
    plt.title(f'PCC for {display_name}: {pcc:.2f}', fontsize=22)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    
    # Save scatter plot
    
    plt.tight_layout()
    plt.savefig(scatter_path, dpi=300)
    plt.close() # Close current figure to avoid overlap
    print(f"Scatter plot saved to: {scatter_path}")

    # ==========================================
    # Plot 2: CDF Plot
    # ==========================================
    plt.figure(figsize=(7, 5)) # Single figure size
    
    # Plot ECDF curves
    sns.ecdfplot(gsva_neg, color='#1f77b4', label='Negative (AI score ≤ 0)', linewidth=2)
    sns.ecdfplot(gsva_pos, color='#d62728', label='Positive (AI score > 0)', linewidth=2)
    
    # --- Compute arrow position ---
    all_points = np.sort(np.concatenate([gsva_pos, gsva_neg]))
    cdf_pos = np.searchsorted(np.sort(gsva_pos), all_points, side='right') / len(gsva_pos)
    cdf_neg = np.searchsorted(np.sort(gsva_neg), all_points, side='right') / len(gsva_neg)
    
    diff = np.abs(cdf_pos - cdf_neg)
    max_idx = np.argmax(diff)
    
    arrow_x = all_points[max_idx]
    arrow_y_min = min(cdf_pos[max_idx], cdf_neg[max_idx])
    arrow_y_max = max(cdf_pos[max_idx], cdf_neg[max_idx])
    
    # Draw double-headed arrow
    plt.annotate(
        '', 
        xy=(arrow_x, arrow_y_max), 
        xytext=(arrow_x, arrow_y_min),
        arrowprops=dict(arrowstyle='<->', color='black', lw=1.5, linestyle='--')
    )
    
    # --- Text annotation ---
    text_y = (arrow_y_min + arrow_y_max) / 2
    x_min, x_max = plt.xlim() # Get current x-axis limits
    
    # Dynamically place annotation text on left or right
    if arrow_x > (x_max + x_min) / 2:
        ha_align = 'right'
        text_x = arrow_x - (x_max - x_min) * 0.05 
    else:
        ha_align = 'left'
        text_x = arrow_x + (x_max - x_min) * 0.05

    plt.text(text_x, text_y, 
             f'Signed KS-statistic: {signed_ks:.2f}', 
             fontsize=18, color='black', 
             ha=ha_align, va='center')
    
    # Labels and legend
    plt.xlabel('GSVA score for gene set', fontsize=18)
    plt.ylabel('Proportion', fontsize=18)
    plt.title(f'Separation of GSVA scores in {display_name}', fontsize=20)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    legend_elements = [
        Line2D([0], [0], color='#1f77b4', lw=2, label='negative'),
        Line2D([0], [0], color='#d62728', lw=2, label='positive')
    ]
    plt.legend(handles=legend_elements, title='O-MIX score', loc='upper left', fontsize=14, title_fontsize=16)
    
    # Save CDF plot
    
    plt.tight_layout()
    plt.savefig(cdf_path, dpi=300)
    plt.close()
    print(f"CDF plot saved to: {cdf_path}")

# ==============================================================================
# 4. Cumulative PCC distribution across all diseases
# ==============================================================================

def plot_pcc_distribution(df_ai, df_gsva):
    """
    Plot cumulative PCC distribution across all disease gene sets.
    Adjust x-axis range so the curve starts cleanly.
    """
    all_pccs = []
    disease_names = df_ai.index.tolist()
    
    for disease in disease_names:
        vec_ai = df_ai.loc[disease].values
        vec_gsva = df_gsva.loc[disease].values
        
        if np.std(vec_gsva) == 0 or np.std(vec_ai) == 0:
            continue 
            
        r, _ = pearsonr(vec_gsva, vec_ai)
        all_pccs.append({'disease': disease, 'pcc': r})
    
    res_df = pd.DataFrame(all_pccs)
    res_df = res_df.sort_values('pcc')
    
    n = len(res_df)
    # Y-axis: from 1/N to 1
    res_df['cumulative_prop'] = np.arange(1, n + 1) / n
    
    # --- Compute statistics at x = 0 ---
    # Compute proportion of diseases with PCC <= 0 (negative correlation)
    prop_neg = (res_df['pcc'] <= 0).sum() / n
    prop_pos = 1 - prop_neg
    
    # --- Start plotting ---
    plt.figure(figsize=(6, 5)) 
    
    # Plot main curve
    plt.plot(res_df['pcc'], res_df['cumulative_prop'], color='#444444', linewidth=2.5)
    

    def format_disease_name(name):
        special_names = {
            'wilms tumor': 'Wilms tumor',
            'lung cancer': 'Lung cancer',
            'alzheimer disease': 'Alzheimer disease',
        }
        return special_names.get(name.lower(), name)


    targets = ['wilms tumor', 'lung cancer', 'alzheimer disease']
    for target in targets:
        match = res_df[res_df['disease'].str.contains(target, case=False, na=False)]
        if not match.empty:
            row = match.iloc[0]
            display_target = format_disease_name(target)

            plt.scatter(
                row['pcc'], row['cumulative_prop'],
                color='black', marker='x', s=80, zorder=5, linewidth=2
            )

            # Slightly offset text to avoid overlap
            plt.text(
                row['pcc'] - 0.01,
                row['cumulative_prop'],
                f'"{display_target}"',
                ha='right', va='center',
                color='#008CBA', fontsize=14, fontweight='bold'
            )

    # --- Reference lines ---
    # 1. Vertical line at X = 0
    plt.axvline(0, color='gray', linestyle='-', linewidth=0.8)
    
    # 2. Horizontal line at Y = prop_neg (curve intersection with X = 0)
    plt.axhline(prop_neg, color='#d62728', linestyle='--', linewidth=1)
    
    # 3. Add proportion annotation text
    # Label "Positive" above the red line
    plt.text(-0.15, prop_neg + 0.05, f'Positive Correlation: {prop_pos:.1%} (n={n})', 
             color='#d62728', fontsize=14, fontweight='bold')
    
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlabel('Correlation coefficient', fontsize=16)
    plt.ylabel('Cumulative proportion', fontsize=16)
    plt.title('PCC for disease gene sets', fontsize=18)
    
    # Adjust x-axis limits
    plt.xlim(-0.15, 0.7) 
    plt.ylim(0, 1.02)
    
    plt.tight_layout()
    
    plt.savefig(pcc_cdf_file, dpi=300)
    
    return res_df # Return results for inspection

def calculate_significance_count(df_ai, df_gsva):
    """
    Count diseases meeting the "Positive and Significant" criterion.
    Criteria: Signed KS > 0 and P-value < 0.05.
    """
    results = []
    
    # Compute only over shared diseases (187 total)
    target_diseases = df_gsva.index.intersection(df_ai.index)
    print(f"Computing Signed KS across {len(target_diseases)} disease gene sets...")

    for disease in target_diseases:
        # Extract vectors for current disease
        vec_ai = df_ai.loc[disease].values
        vec_gsva = df_gsva.loc[disease].values
        
        # 1. Call calculate_signed_ks directly
        # Note: vec_ai must be z-score normalized so the >0 vs <=0 split is meaningful
        # (z-score normalization was already applied above)
        ks_stat, p_val = calculate_signed_ks(vec_ai, vec_gsva)
        
        results.append({
            'disease': disease,
            'signed_ks': ks_stat,
            'p_value': p_val
        })
    
    res_df = pd.DataFrame(results)
    
    # --- Core decision logic ---
    # Positive: Signed KS > 0
    # Significant: P-value < 0.05
    mask_significant_positive = (res_df['signed_ks'] > 0) & (res_df['p_value'] < 0.05)
    
    count_sig_pos = mask_significant_positive.sum()
    total = len(res_df)
    
    print(f"\n=== Summary Statistics (Signed KS) ===")
    print(f"Total gene sets: {total}")
    print(f"Positive & Significant count: {count_sig_pos}")
    print(f"Proportion: {count_sig_pos/total:.2%}")
    
    # Print top significant results
    print("\nTop 5 positive and significant diseases:")
    print(res_df[mask_significant_positive].sort_values('signed_ks', ascending=False).head(5))
    
    return res_df

# ==============================================================================
# Run plotting
# ==============================================================================

# 1. Plot single-disease scatter and CDF
# Fallback to the first disease if example_disease is not found
if example_disease not in df_gsva.index:
    example_disease = df_gsva.index[0]

print(f"Plotting single-disease scatter and CDF: {example_disease} ...")
plot_disease_scatter_cdf(example_disease, df_ai, df_gsva)

# 2. Plot cumulative PCC distribution across all diseases
print("Plotting cumulative PCC distribution ...")
correlation_results = plot_pcc_distribution(df_ai, df_gsva)

# Inspect top diseases with highest correlation
print("\nTop 5 diseases by correlation:")
print(correlation_results.tail(5))


per_disease_pcc = df_gsva.corrwith(df_ai, axis=1)

mean_pcc = per_disease_pcc.mean()
median_pcc = per_disease_pcc.median()

print(f"=== Method 1: Per-disease Average (Macro-average) ===")
print(f"Mean PCC:   {mean_pcc:.4f}")
print(f"Median PCC: {median_pcc:.4f}")
print(f"Worst disease: {per_disease_pcc.idxmin()} ({per_disease_pcc.min():.4f})")
print(f"Best disease: {per_disease_pcc.idxmax()} ({per_disease_pcc.max():.4f})")


# ==========================================
# Method 2: Global PCC
# Flatten the (187, 14113) matrix into a (2639131,) vector and compute overall PCC
# ==========================================

# flatten() converts the matrix to a 1D array
flat_gsva = df_gsva.values.flatten()
flat_ai = df_ai.values.flatten()

global_pcc, _ = pearsonr(flat_gsva, flat_ai)

print(f"\n=== Method 2: Global Correlation ===")
print(f"Global PCC: {global_pcc:.4f}")


sig_results = calculate_significance_count(df_ai, df_gsva)
