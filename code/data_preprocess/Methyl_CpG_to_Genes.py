import pandas as pd
import os

def map_cpg_to_gene(
    cpg_matrix_file: str,
    probe_to_gene_file: str,
    output_file: str,
    gene_col: str = "final_gene_name_hg38",
    probe_col: str = "IlmnID",
    sample_id_col: str = "sample_id",
    agg: str = "mean",
):
    """
    Map a CpG-level methylation matrix CSV to a gene-level matrix CSV.
    """

    # 1) Load data
    cpg_df = pd.read_csv(cpg_matrix_file)
    map_df = pd.read_csv(probe_to_gene_file, sep="\t")

    # 2) Validate required columns
    if sample_id_col not in cpg_df.columns:
        raise ValueError(f"Sample ID column not found in cpg_matrix_file: {sample_id_col}")

    if probe_col not in map_df.columns:
        raise ValueError(f"Probe column not found in probe_to_gene_file: {probe_col}")

    if gene_col not in map_df.columns:
        raise ValueError(f"Gene column not found in probe_to_gene_file: {gene_col}")

    # 3) Drop mappings with missing gene names
    map_df = map_df.dropna(subset=[gene_col])

    # 4) Keep only probes present in the CpG matrix
    all_probe_cols = [c for c in cpg_df.columns if c != sample_id_col]
    map_df = map_df[map_df[probe_col].isin(all_probe_cols)].copy()

    if map_df.empty:
        raise ValueError("None of the probes in probe_to_gene_file were found in cpg_matrix_file.")

    # 5) Build gene -> probes mapping
    gene_to_probes = map_df.groupby(gene_col)[probe_col].apply(list).to_dict()

    # 6) Build gene-level matrix
    result_df = pd.DataFrame()
    result_df[sample_id_col] = cpg_df[sample_id_col]

    for gene, probes in gene_to_probes.items():
        valid_probes = [p for p in probes if p in cpg_df.columns]

        if len(valid_probes) == 0:
            result_df[gene] = pd.NA
            continue

        if agg == "mean":
            result_df[gene] = cpg_df[valid_probes].to_numpy().mean(axis=1)
        else:
            raise ValueError(f"Unsupported aggregation method: {agg}")

    gene_order = list(gene_to_probes.keys())
    result_df = result_df[[sample_id_col] + gene_order]

    result_df.to_csv(output_file, index=False)

    print(f"Input CpG matrix shape: {cpg_df.shape}")
    print(f"Valid probe count: {len(set(map_df[probe_col]))}")
    print(f"Output gene matrix shape: {result_df.shape}")
    print(f"Saved to: {output_file}")


data_dir = "../../data"

if __name__ == "__main__":
    map_cpg_to_gene(
        cpg_matrix_file=os.path.join(data_dir, "example_input/cpg_matrix.csv"),
        probe_to_gene_file=os.path.join(data_dir, "gene_name_mapping/probe_to_gene.csv"),
        output_file=os.path.join(data_dir, "example_input/gene_matrix.csv"),
        gene_col="final_gene_name_hg38",
        sample_id_col="sample_id",
        agg="mean",
    )