# Working directory
setwd("Project_v2/")

#Getting cancer subtype labels
library(TCGAbiolinks)
library(SummarizedExperiment)

# Getting some subtype labels from the PanCancerAtlas and others using TCGAquery_subtype (since all are not included in the PanCancerAtlas)
pan_types <- c("BRCA", "GBM", "LGG", "ESCA", "STAD", "COAD", "READ", "HNSC", "LUSC", "OVCA", "PCPG", "PRAD", "SKCM", "KICH")
pan_types_columns <- c("Subtype_mRNA","Subtype_other","Subtype_other","Subtype_other","Subtype_other","Subtype_other","Subtype_other","Subtype_mRNA",
                       "Subtype_mRNA", "Subtype_mRNA", "Subtype_mRNA", "Subtype_other", "Subtype_mRNA", "Subtype_other")
query_types <- c("BLCA", "LUAD", "KIRP")
query_types_columns <- c("mRNA cluster", "expression_subtype", "tumor_type.KIRP.path.")

# Saving subtypes for the types using TCGAquery_subtype
df = data.frame(type = query_types, column = query_types_columns)
for(i in seq_len(nrow(df))) {
  temp = TCGAbiolinks::TCGAquery_subtype(tumor = df[i,"type"])
  temp_df = data.frame(row.names = temp$patient, subtype = temp[df[i,"column"]])
  colnames(temp_df) = c("Subtype")
  
  file_name <- paste0("raw_data/TCGA_subtypes/", df[i,"type"], "_subtypes.txt")
  write.table(temp_df, file_name)
}

# Saving subtypes for the subtypes in PanCancerAtlas_subtypes
pancancer_subtypes <- PanCancerAtlas_subtypes()

pan_df = data.frame(type = pan_types, column = pan_types_columns)
for(i in seq_len(nrow(pan_df))) {
  temp = pancancer_subtypes[pancancer_subtypes$cancer.type == pan_df[i,"type"], ]
  temp_df = data.frame(row.names = temp$pan.samplesID, subtype = temp[pan_df[i,"column"]])
  colnames(temp_df) = c("Subtype")
  
  file_name <- paste0("raw_data/TCGA_subtypes/", pan_df[i,"type"], "_subtypes.txt")
  write.table(temp_df, file_name)
}

# Saving alternative subtypings manually
lgg = TCGAbiolinks::TCGAquery_subtype(tumor = "LGG")
temp_df = data.frame(row.names = lgg$patient, Subtype = lgg$Original.Subtype)
file_name <- paste0("raw_data/TCGA_subtypes/LGG_subtypes_alt.txt")
write.table(temp_df, file_name)

skcm = TCGAbiolinks::TCGAquery_subtype(tumor = "skcm")
temp_df = data.frame(row.names = skcm$patient, Subtype = skcm$MUTATIONSUBTYPES)
file_name <- paste0("raw_data/TCGA_subtypes/SKCM_subtypes_alt.txt")
write.table(temp_df, file_name)

esca = TCGAquery_subtype(tumor = "ESCA")
esca2 = esca[esca$`Disease code`=="ESCA",] # ESCA contains also STAD tumours to removing them
temp_df = data.frame(row.names = esca2$patient, Subtype = esca2$`Histological Type - Oesophagus`)
file_name <- paste0("raw_data/TCGA_subtypes/ESCA_subtypes_alt.txt")
write.table(temp_df, file_name)


# Creating a subtype file for KIRC that only contains KIRC for all samples
df <- read.csv("raw_data/TCGA/KIRC_RNASeq2Gene-20160128.txt", sep = " ", check.names = FALSE)
temp_df <- data.frame(patient = colnames(df), Subtype = "KIRC")
rownames(temp_df) <- colnames(df)
temp_df$patient <- NULL
file_name <- paste0("raw_data/TCGA_subtypes/KIRC_subtypes.txt")
write.table(temp_df, file_name)

# Printing the subtypes:
for (type in pan_types){print(unique(molecular_subtypes[molecular_subtypes$cancer.type == type, ]$Subtype_mRNA))}
for (type in pan_types){print(unique(molecular_subtypes[molecular_subtypes$cancer.type == type, ]$Subtype_other))}

# Printing subtypes for the types using TCGAquery_subtype
test = data.frame(type = separate_types, column = separate_types_columns)
for(i in seq_len(nrow(test))) {
  print(unique(TCGAbiolinks::TCGAquery_subtype(tumor = test[i,"type"])[test[i,"column"]]))
}

#Getting healthy cell line data from hpar
library(hpar)

write.table(rnaGeneCellLine,file="hpar_data.txt")

#Getting labels for cell line data
library(depmap)
library(ExperimentHub)

cell_line_metadata <- depmap::depmap_metadata()
write.table(cell_line_metadata,file="cell_line_metadata.txt")

#Getting breast biomarkers
#genefu package
#sig.endoPredict, sig.gene70, st.gallen?
#library(genefu)

#test2 <- genefu::data(sig.gene70)



library(limma)
# Investigating non_overlapping gene names
ccle = read.csv('raw_data/CCLE/OmicsExpressionProteinCodingGenesTPMLogp1.csv')
ccle_genes <- gsub("\\..*$", "", colnames(ccle)) # Removing the gene id numbers

tcga_genes <- rownames(read.table("raw_data/TCGA/COAD_RNASeq2Gene-20160128.txt"))
#tcga_genes = rowData(exp_lgg)$gene_name

gdsc <- read.table("raw_data/GDSC/E-MTAB-3983-query-results.tpms.tsv", skip=4, header = TRUE, row.names = 1, sep = "\t")
gdsc_genes = gdsc$Gene.Name

gtex = read.table("raw_data/GTEx/gene_tpm_2017-06-05_v8_bladder.gct", skip = 2)
gtex_genes = gtex[[3]]

vector_list = list(ccle_genes, tcga_genes, gdsc_genes, gtex_genes)

# Create sets of unique gene names
ccle_set <- setNames(rep(1, length(ccle_genes)), ccle_genes)
tcga_set <- setNames(rep(1, length(tcga_genes)), tcga_genes)

# Compare the gene names
overlap <- intersect(names(ccle_set), names(tcga_set))
ccle_unique <- setdiff(names(ccle_set), overlap)
tcga_unique <- setdiff(names(tcga_set), overlap)

# Getting official names for the unique genes using alias2Symbol
ccle_official = alias2Symbol(ccle_unique)
tcga_official = alias2Symbol(tcga_unique)
length(intersect(names(ccle_official), names(tcga_official)))

overlap <- intersect(intersect(gtex_genes, ccle_genes), intersect(tcga_genes, gdsc_genes))
length(overlap)

# Best overlap is achieved when all sets get the official gene names
overlap <- intersect(intersect(alias2SymbolTable(gtex_genes), alias2SymbolTable(ccle_genes)), 
                     intersect(alias2SymbolTable(tcga_genes), alias2SymbolTable(gdsc_genes)))
length(overlap)

# Printing the number of genes with no aliases
print_missing_values <- function(vector1, vector2, vector3, vector4) {
  # Combine all vectors into a list
  vectors <- list(vector1, vector2, vector3, vector4)
  
  # Get the maximum length among the vectors
  max_length <- max(lengths(vectors))
  
  # Iterate over each vector
  for (i in seq_along(vectors)) {
    vector <- vectors[[i]]
    missing_values <- sum(is.na(vector))
    
    # Print the missing values
    cat("Missing values in vector", i, ":", ifelse(length(missing_values) > 0, missing_values, "None"), "\n")
  }
}
print_missing_values(alias2SymbolTable(gtex_genes), alias2SymbolTable(ccle_genes), alias2SymbolTable(tcga_genes), alias2SymbolTable(gdsc_genes))

# Function for adding official labels to the gene names, while filling the missing values with the original gene names (no actual benefit, since they do not overlap with all databases)
turn_official <- function(vector) {
  ifelse(is.na(alias2SymbolTable(vector)), vector, alias2SymbolTable(vector))
}

# Saving all official gene name vectors into files. Includes missing values.
write.table(alias2SymbolTable(gtex_genes), file = "raw_data/gene_names/gtex_gene_names.txt", row.names = FALSE, col.names = FALSE)
write.table(alias2SymbolTable(ccle_genes), file = "raw_data/gene_names/ccle_gene_names.txt", row.names = FALSE, col.names = FALSE)
write.table(alias2SymbolTable(tcga_genes), file = "raw_data/gene_names/tcga_gene_names.txt", row.names = FALSE, col.names = FALSE)
write.table(alias2SymbolTable(gdsc_genes), file = "raw_data/gene_names/gdsc_gene_names.txt", row.names = FALSE, col.names = FALSE)

# TCGA has unique gene names that do not match with CCLE. 
# Official tcga names match with original CCLE, but not the other way around. 
# Still not all matching
# Matching can be maxed by only updating the unique identifiers
# Final version: All gene names updated -> 18092 genes shared by all 4 repositories

# Downloading an oncotree mapping of cell lines

ccle_model <- read.csv(paste0("raw_data/CCLE/", "Model.csv"), row.names = NULL, header = TRUE)
oncotree <- jsonlite::fromJSON("http://oncotree.mskcc.org/api/tumorTypes", 
                               flatten = TRUE)
oncotree_parent_map <- oncotree$parent
names(oncotree_parent_map) <- oncotree$code
oncotree_level_map <- oncotree$level
names(oncotree_level_map) <- oncotree$code
#table(oncotree_level_map[ccle_model$OncotreeCode])

oncotree_level_map

ccle_model_oncotree <- data.frame(ModelID = ccle_model$ModelID)
codesi <- ccle_model$OncotreeCode
for (i in rev(sort(unique(oncotree$level)))) {
  levelsi <- oncotree_level_map[codesi]
  ccle_model_oncotree[[paste0("level_", i)]] <- ifelse(levelsi == i, codesi, NA)
  codesi <- ifelse(levelsi == i, oncotree_parent_map[codesi], codesi)
}

write.csv(ccle_model_oncotree, file = paste0("raw_data/CCLE/", "Model_oncotree.csv"))


sessionInfo()
