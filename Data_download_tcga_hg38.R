# Working directory
setwd("Project_v2/")

#Getting TPM values for cancer types
library(TCGAbiolinks)
library(SummarizedExperiment)

# The cancer types to include (Kidney cancers added)
tcga_types = c("BLCA", "BRCA", "GBM", "LGG", "ESCA", "STAD", "COAD", "READ", "HNSC", "LUAD", "LUSC", "OV", "PCPG", "PRAD", "SKCM", "KICH", "KIRC", "KIRP")
prefix = "TCGA"

# Loading the rna-seq tpm values for the cancer types at hand
query_exp <- GDCquery(
  project = paste(prefix, tcga_types, sep = "-"),
  data.category = "Transcriptome Profiling",
  data.type = "Gene Expression Quantification"
)

GDCdownload(query_exp)
exp <- GDCprepare(
  query = query_exp
)

# Some code to only get the TPM arrays
# Needs to also use the gene names instead of IDs for compatibility with the other databases
# Save the arrays with the gene names into files (pref separate files for each cancer type)

# Separating TPM assay
tpm_assay = assays(exp)[['tpm_unstrand']]

# Changing gene ids to names
library(limma)

gene_name = rowData(meth)$gene_name
gene_symbol = alias2SymbolTable(gene_name)
rownames(tpm_assay) = gene_symbol


# Splitting data according to TCGA project
coldata = colData(exp)
project_id = coldata$project_id
assay_groups <- split(tpm_assay, project_id)


# Saving each TPM dataframe into a separate file

save_directory <- "raw_data/TCGA_hg38"

if (!dir.exists(save_directory)) {
  dir.create(save_directory, recursive = TRUE)
}

for (sample_type in names(assay_groups)) {
  # Define the file name using the sample type
  tcga_type <- gsub("TCGA-", "", sample_type)
  file_name <- paste0(save_directory, "/", tcga_type, "_assay.txt")
  
  # Save the assay to the file (assuming CSV format)
  write.csv(assay_groups[[sample_type]], file_name, row.names = FALSE)
}


