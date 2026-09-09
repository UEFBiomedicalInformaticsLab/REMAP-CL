# HiSACS - Hierarchical Supervised Alignment of Cancer cell lines to tumor Subtypes

This repository contains the source code for processing TCGA, GTEx, CCLE and GDSC data, building hierarchical models for predicting the tissue and subtype origins of cancer cell lines and analyzing the predictions. 

# Publications
The following publications refer to this repository  
[1] Mikkonen J, Rintala TJ, Fortino V. Hierarchical modeling of tumor subtypes in cell lines using large-scale genomic datasets. iScience. 2026;29(9):117315. https://www.cell.com/action/showFullText?pii=S2589004226026933. doi:10.1016/j.isci.2026.117315
  

# Environment
The file container.def contains an Apptainer Definition File file for building a container with the necessary Python environment for running the Python code. Instructions for building and using the container are found [here.](https://apptainer.org/docs/user/main/build_a_container.html#building-containers-from-apptainer-definition-files)

Required R packages are listed in R_requirements.txt.

# Usage
Suggested order of executing scripts is:
- Data download (Using R)
  - Data_download_tcga_hg38.R
  - Subtype_data_download.R
- Data processing
  - Data_preparation.ipynb
  - scRNA_preprocessing.ipynb
- Model training and results
  - model_training_script.py
- Result analysis
  - Uncertainty_analysis.ipynb
  - batch_correction_quantification.ipynb
  - biomarker_analysis.ipynb
  - computational_biomarker_analysis.ipynb
  - Feature_selection_post_hoc.ipynb
  - Applicability_domain_analysis.ipynb
- Visualizations
  - Data_visualization.ipynb
- Ablation analysis
  - Data preparation and visualization: Ablation_analysis.ipynb
  - Ablation model training: select_features_classify_ablation.py
- External dataset preprocessing, model training and performance analysis
  - External_validation_OV.ipynb
  - Training using: select_features_classify_external.py
- Cell line prediction analysis
  - CL_pred_analysis.ipynb
 
Modify the paths as needed and follow other instructions contained in the notebooks.

# Preprocessed data
 The data collection and preprocessing may be skipped by downloading the processed data from Zenodo: https://doi.org/10.5281/zenodo.21531844

# Contacts
- Juho Mikkonen (juho.mikkonen@uef.fi)
- Vittorio Fortino (vittorio.fortino@uef.fi)
