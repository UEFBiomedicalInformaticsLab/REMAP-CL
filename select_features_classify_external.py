import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import time
import pickle
from collections import defaultdict
import warnings

# Hierarchical classification
from sklearn_hierarchical_classification.classifier import HierarchicalClassifier
from sklearn_hierarchical_classification.constants import ROOT

# Feature selection
from mlxtend.feature_selection import SequentialFeatureSelector

# Sklearn utilities
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.base import clone
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import RobustScaler

# import models
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def load_data(data_path):
    return pd.read_csv(data_path, index_col=0)

def separate_data(data, metadata):
    data_tissues = data[metadata.Database.isin(["TCGA", "GTEx"])]
    metadata_tissues = metadata[metadata.Database.isin(["TCGA", "GTEx"])]

    if metadata.Database.isin(["CCLE", "GDSC"]).sum() > 0:
        data_cl = data[metadata.Database.isin(["CCLE", "GDSC"])]
        metadata_cl = metadata[metadata.Database.isin(["CCLE", "GDSC"])]
    else:
        data_cl = None
        metadata_cl = None

    if metadata.Database.isin(["CellxGene"]).sum() > 0:
        data_sc = data[metadata.Database.isin(["CellxGene"])]
        metadata_sc = metadata[metadata.Database.isin(["CellxGene"])]
    else:
        data_sc = None
        metadata_sc = None
    
    return data_tissues, data_cl, data_sc, metadata_tissues, metadata_cl, metadata_sc

def load_folds(filepath):
    with open(filepath) as f:
        folds = json.load(f)
    return folds

def calculate_top_quartile_genes(mutual_information, fold, top_quartile_fraction=0.2):
    sorted_genes = mutual_information[f"Fold_{str(fold)}"].sort_values(ascending=False)
    num_genes_top_quartile = int(len(sorted_genes) * top_quartile_fraction)
    return sorted_genes.head(num_genes_top_quartile).index

def make_directories(folders, parent_folder):
    for folder in folders:
        path = os.path.join(parent_folder, folder)
        os.makedirs(path, exist_ok=True)

def calculate_classwise_balanced_accuracy(y_true, y_pred):
    unique_classes = set(y_true)
    classwise_balanced_accuracy = {}

    for class_label in sorted(unique_classes):
        class_indices = (y_true == class_label)
        class_true = y_true[class_indices]
        class_pred = y_pred[class_indices]
        accuracy = balanced_accuracy_score(class_true, class_pred)
        classwise_balanced_accuracy[class_label] = accuracy

    return classwise_balanced_accuracy

def classification_report_bacc(y_true, y_pred):
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    balanced_accuracy_dict = calculate_classwise_balanced_accuracy(y_true, y_pred)

    for class_name, balanced_accuracy in balanced_accuracy_dict.items():
        report[class_name]['balanced accuracy'] = balanced_accuracy

    return report

# Relevant for when using HiClass library
def flatten_target(data):
    new_array_values = []

    for row in data:
        for value in reversed(row):
            if value != "":
                new_array_values.append(value)
                break

    return np.array(new_array_values)

def test_hc_fold_encoder(classifier, X, y, X_cl, X_sc, y_sc, mutual_information, fold, external_data=None, y_external=None):
    results_dict = defaultdict(list)
    
    top_quartile_genes = calculate_top_quartile_genes(mutual_information, fold)
    
    if isinstance(fold, int):
        fold = int(fold)
        train_index = [item for sublist in nested_folds_list[:fold] + nested_folds_list[fold + 1:] for item in sublist]
        test_index = nested_folds_list[fold]
        
        X_train = X[top_quartile_genes].iloc[train_index]
        X_test = X[top_quartile_genes].iloc[test_index]
        y_train = y[train_index]
        y_test = y[test_index]
        
    else:
        X_train = X[top_quartile_genes]
        y_train = y

    label_encoder = LabelEncoder()
    
    start_time = time.time()
    classifier.fit(X_train, label_encoder.fit_transform(y_train))
    end_time = time.time()
    runtime = end_time - start_time

    preds_train = label_encoder.inverse_transform(classifier.predict(X_train))
    probs_train = classifier.predict_proba(X_train)
    report_train = classification_report_bacc(y_train, preds_train)
    bacc_train = balanced_accuracy_score(y_train, preds_train)
    
    preds_test = None
    probs_test = None
    report_test = None
    bacc_test = None
    
    if isinstance(fold, int):
        preds_test = label_encoder.inverse_transform(classifier.predict(X_test))
        probs_test = classifier.predict_proba(X_test)
        report_test = classification_report_bacc(y_test, preds_test)
        bacc_test = balanced_accuracy_score(y_test, preds_test)
    
    # Cell line predictions
    X_cl = X_cl[top_quartile_genes]
    preds_cl = label_encoder.inverse_transform(classifier.predict(X_cl))
    probs_cl = classifier.predict_proba(X_cl)

    # Single cell / validation set predictions
    if isinstance(X_sc, pd.DataFrame):
        X_sc = X_sc[top_quartile_genes]
        preds_sc = label_encoder.inverse_transform(classifier.predict(X_sc))
        probs_sc = classifier.predict_proba(X_sc)
        
        na_bool = y_sc.isna()
        report_sc = classification_report_bacc(y_sc[~na_bool], preds_sc[~na_bool]) # ignore missing values in sc labels
        bacc_sc = balanced_accuracy_score(y_sc[~na_bool], preds_sc[~na_bool])

        results_dict["preds_sc"] = preds_sc
        results_dict["probs_sc"] = probs_sc
        results_dict["reports_sc"] = report_sc
        results_dict["balanced_accuracy_sc"].append(bacc_sc)

    # Optional external dataset predictions
    if external_data is not None:
        X_external = external_data[top_quartile_genes]
        preds_external = label_encoder.inverse_transform(classifier.predict(X_external))
        probs_external = classifier.predict_proba(X_external)

        results_dict["preds_external"] = preds_external
        results_dict["probs_external"] = probs_external

        # If labels are provided for the external dataset, calculate metrics
        if y_external is not None:
            na_bool_external = y_external.isna()
            report_external = classification_report_bacc(y_external[~na_bool_external], preds_external[~na_bool_external]) # ignore missing values in external labels
            bacc_external = balanced_accuracy_score(y_external[~na_bool_external], preds_external[~na_bool_external])
            results_dict["reports_external"] = report_external
            results_dict["balanced_accuracy_external"].append(bacc_external)

    results_dict["balanced_accuracy_train"].append(bacc_train)
    results_dict["balanced_accuracy_test"].append(bacc_test)
    results_dict["runtime_sec"].append(runtime)
    results_dict["reports_train"] = report_train
    results_dict["reports_test"] = report_test
    results_dict["preds_cl"] = preds_cl
    results_dict["probs_cl"] = probs_cl
    results_dict["preds_train"] = preds_train
    results_dict["probs_train"] = probs_train
    results_dict["preds_test"] = preds_test
    results_dict["probs_test"] = probs_test
    
    feature_names_in = X_train.columns
    
    return results_dict, classifier, feature_names_in

def test_hc_fold(classifier, X, y, X_cl, X_sc, y_sc, mutual_information, fold, external_data=None, y_external=None):
    results_dict = defaultdict(list)
    
    top_quartile_genes = calculate_top_quartile_genes(mutual_information, fold)
    
    if isinstance(fold, int):
        fold = int(fold)
        train_index = [item for sublist in nested_folds_list[:fold] + nested_folds_list[fold + 1:] for item in sublist]
        test_index = nested_folds_list[fold]
        
        X_train = X[top_quartile_genes].iloc[train_index]
        X_test = X[top_quartile_genes].iloc[test_index]
        y_train = y[train_index]
        y_test = y[test_index]
        
    else:
        X_train = X[top_quartile_genes]
        y_train = y
    
    start_time = time.time()
    classifier.fit(X_train, y_train)
    end_time = time.time()
    runtime = end_time - start_time

    preds_train = classifier.predict(X_train)
    probs_train = classifier.predict_proba(X_train)
    report_train = classification_report_bacc(y_train, preds_train)
    bacc_train = balanced_accuracy_score(y_train, preds_train)
    
    preds_test = None
    probs_test = None
    report_test = None
    bacc_test = None
    
    if isinstance(fold, int):
        preds_test = classifier.predict(X_test)
        probs_test = classifier.predict_proba(X_test)
        report_test = classification_report_bacc(y_test, preds_test)
        bacc_test = balanced_accuracy_score(y_test, preds_test)
    
    # Cell line predictions
    X_cl = X_cl[top_quartile_genes]
    preds_cl = classifier.predict(X_cl)
    probs_cl = classifier.predict_proba(X_cl)

    # Single cell / validation set predictions
    if isinstance(X_sc, pd.DataFrame):
        X_sc = X_sc[top_quartile_genes]
        preds_sc = classifier.predict(X_sc)
        probs_sc = classifier.predict_proba(X_sc)
        
        na_bool = y_sc.isna()
        report_sc = classification_report_bacc(y_sc[~na_bool], preds_sc[~na_bool]) # ignore missing values in sc labels
        bacc_sc = balanced_accuracy_score(y_sc[~na_bool], preds_sc[~na_bool])

        results_dict["preds_sc"] = preds_sc
        results_dict["probs_sc"] = probs_sc
        results_dict["reports_sc"] = report_sc
        results_dict["balanced_accuracy_sc"].append(bacc_sc)

        # Optional external dataset predictions
    if external_data is not None:
        X_external = external_data[top_quartile_genes]
        preds_external = classifier.predict(X_external)
        probs_external = classifier.predict_proba(X_external)

        results_dict["preds_external"] = preds_external
        results_dict["probs_external"] = probs_external

        # If labels are provided for the external dataset, calculate metrics
        if y_external is not None:
            na_bool_external = y_external.isna()
            report_external = classification_report_bacc(y_external[~na_bool_external], preds_external[~na_bool_external]) # ignore missing values in external labels
            bacc_external = balanced_accuracy_score(y_external[~na_bool_external], preds_external[~na_bool_external])
            results_dict["reports_external"] = report_external
            results_dict["balanced_accuracy_external"].append(bacc_external)

    results_dict["balanced_accuracy_train"].append(bacc_train)
    results_dict["balanced_accuracy_test"].append(bacc_test)
    results_dict["runtime_sec"].append(runtime)
    results_dict["reports_train"] = report_train
    results_dict["reports_test"] = report_test
    results_dict["preds_cl"] = preds_cl
    results_dict["probs_cl"] = probs_cl
    results_dict["preds_train"] = preds_train
    results_dict["probs_train"] = probs_train
    results_dict["preds_test"] = preds_test
    results_dict["probs_test"] = probs_test
    
    feature_names_in = X_train.columns
    
    return results_dict, classifier, feature_names_in


# In[2]:


def plot_prob_heatmap(probs, classes, plt_title=""):
    
    lineages_len = len(metadata["OncotreeLineage"].unique())
    plt.figure(figsize=(20,10))

    fig = sns.heatmap(probs, cmap='Blues',
                xticklabels=classes, 
                yticklabels=False, annot=False, fmt='.2f')

    plt.xlabel('Class')
    plt.ylabel('Sample')
    plt.title(plt_title)

    for pos in range(1, len(classes)):
        plt.axvline(pos, color='black', lw=0.4)
        
    length_1 = 0
    length_2 = 0
    length_3 = 0
    
    for i in class_hierarchy_3_alt[ROOT]:
        length_1 += 1
        for j in class_hierarchy_3_alt[i]:
            length_2 += 1
            if "Tumor" in j:
                for k in class_hierarchy_3_alt[j]:
                    length_3 += 1
    unique_strings = set()
    for key, item in class_hierarchy.items():
        for string in item:
            unique_strings.add(string)
        counter = len(unique_strings)
        if counter > (length_1+length_2):
            plt.axvline(x=counter, color='purple', linewidth=2)

    plt.axvline(x=length_1, color='red', linewidth=2)
    plt.axvline(x=(length_1+length_2), color='red', linewidth=2)
    plt.axvline(x=(length_1+length_2+length_3), color='red', linewidth=2)   
    
    return fig


# In[3]:


def plot_and_save_heatmaps(result_dict, class_labels, key, fold, save_path):
    probs_sorted = sorting_function(result_dict, key, 'OncotreeLineage', fold)
    if probs_sorted is not None:
        plot_prob_heatmap(probs_sorted, class_labels)
        plt.tight_layout()
        plt.savefig(f"{save_path}/{key}_lineage.png", dpi=600)
        plt.close()
        
    probs_sorted = sorting_function(result_dict, key, 'Subtype', fold)
    if probs_sorted is not None and key!= "probs_cl":
        plot_prob_heatmap(probs_sorted, class_labels)
        plt.tight_layout()
        plt.savefig(f"{save_path}/{key}_subtype.png", dpi=600)
        plt.close()
        
    # Sorted according to predictions
    preds_key = f"preds_{key.split('_')[1]}"
    if not (key == "probs_test" and fold == "final"):
        probs_sorted = result_dict[key][result_dict[preds_key].argsort()]
        plot_prob_heatmap(probs_sorted, class_labels)
        plt.tight_layout()
        plt.savefig(f"{save_path}/{key}_prediction.png", dpi=600)
        plt.close()


# In[4]:

# Function that sorts the probabilities for added clarity in visualizations
def sorting_function(result_dict, prob_key, sort_by, fold):
    
    if prob_key == "probs_cl":
        probs_sorted = result_dict[prob_key][metadata_cl['OncotreeLineage'].argsort()]

    if prob_key == "probs_sc":
        probs_sorted = result_dict[prob_key][metadata_sc['OncotreeLineage'].argsort()]
            
    if fold!="final":
        if prob_key == "probs_train":
            train_index = [item for sublist in nested_folds_list[:fold] + nested_folds_list[fold + 1:] for item in sublist]
            probs_sorted = result_dict[prob_key][metadata_tissues.iloc[train_index][sort_by].argsort()]
        if prob_key == "probs_test":
            probs_sorted = result_dict[prob_key][metadata_tissues.iloc[nested_folds_list[fold]][sort_by].argsort()]
    else:
        probs_sorted = None

        if prob_key == "probs_train":
            probs_sorted = result_dict[prob_key][metadata_tissues[sort_by].argsort()]

    return probs_sorted


# In[5]:


def plot_classwise(reports, method_name, metric):

    # Initialize dictionaries to store metric values for each subtype across folds
    subtype_metrics = {}

    # Iterate over the reports dictionary
    for fold_report in reports.values():
        for subtype, metrics_dict in fold_report.items():
            # Check if the subtype exists in the subtype_metrics dictionary
            if subtype not in subtype_metrics:
                subtype_metrics[subtype] = []

            # Check if the value is a dictionary and the metric exists
            if isinstance(metrics_dict, dict) and metric in metrics_dict:
                metric_value = metrics_dict[metric]
                subtype_metrics[subtype].append(metric_value)

            if subtype == 'accuracy':
                # For accuracy, handle the case when it's a single float value
                if isinstance(metrics_dict, float):
                    subtype_metrics[subtype].append(metrics_dict)

    # Calculate the mean and standard deviation for each subtype
    mean_values = {subtype: np.mean(values) for subtype, values in subtype_metrics.items()}
    std_values = {subtype: np.std(values) for subtype, values in subtype_metrics.items()}

    # Create a bar plot with error bars
    subtypes = list(mean_values.keys())
    mean_metric_values = list(mean_values.values())
    std_metric_values = list(std_values.values())

    plt.figure(figsize = (16,6))
    fig = plt.bar(subtypes, mean_metric_values, yerr=std_metric_values, capsize=5)
    plt.ylabel(metric.capitalize())
    plt.title('{}: Mean {} with Standard Deviation'.format(method_name, metric.capitalize()))
    plt.xticks(rotation=90)
    plt.ylim(0, None)
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.grid(axis='y', linestyle='-', linewidth=0.4)
    plt.tight_layout()
    
    return fig


# In[6]:


# Method for loading classification reports from folders

def load_report_dicts(path):
    # Set dict of dicts
    train_dict = {}
    test_dict = {}

    # Select folds to be loaded
    for folder in os.scandir(path):
        if "Fold" in folder.name and "final" not in folder.name:
            # Define file paths
            train_report_path = os.path.join(folder.path, "Metrics/reports_train.csv")
            test_report_path = os.path.join(folder.path, "Metrics/reports_test.csv")
            
            # Check if train report exists
            if os.path.exists(train_report_path):
                train_dict[folder.name] = pd.read_csv(train_report_path, index_col=0).to_dict()

            # Check if test report exists
            if os.path.exists(test_report_path):
                test_dict[folder.name] = pd.read_csv(test_report_path, index_col=0).to_dict()
    
    return train_dict, test_dict


def plot_and_save_classwise(parent_folder, classifier_name):
    metrics = ["balanced accuracy", "recall", "precision", "f1-score", "support"]
    path = os.path.join(parent_folder, "..")

    # Load train and test sets
    train_set, test_set = load_report_dicts(path)
    sets = {"Train_set": train_set, "Test_set": test_set}

    for metric in metrics:
        for set_name, reports in sets.items():
            if reports:  # Only proceed if the reports dict is not empty
                fig = plot_classwise(reports, classifier_name, metric)

                # Create path for saving
                plot_path = f"{path}/Visualizations/classwise/{set_name}"
                os.makedirs(plot_path, exist_ok=True)

                # Save the plot
                plt.savefig(f"{plot_path}/{metric}.png", dpi=600)
                plt.close()


# In[8]:


def extract_inner_scores(clf):
    scores = {}
    
    for key, estimator in clf.estimators_.items():
        if isinstance(estimator, Pipeline):
            scores[key] = estimator[0].k_score_
        elif isinstance(estimator, GridSearchCV):
            estimator = estimator.best_estimator_
            scores[key] = estimator[0].k_score_
        else:
            scores[key] = None

    
    return pd.Series(scores)


# In[9]:


# The features are not automatically in the order they have been selected
# This function sorts them based on each set
# Work on both pipelines feature selection and without feature selection (returns all features)

def get_feature_idx(metric_dict):    
    ar_ref = []
    for key, inner_dict in sorted(metric_dict.items()):
        # Extract the 'feature_idx' value from the inner dictionary
        ar_test = inner_dict['feature_idx']

        new_feature = np.setdiff1d(ar_test, ar_ref)
        # Add the feature indices to the cumulative list
        ar_ref.extend(new_feature)

    return ar_ref

# Extracts the features from the inner selectors
def extract_inner_features(clf, feature_names):
     
    features_selected = {}
    
    for key, estimator in clf.estimators_.items():
        if isinstance(estimator, Pipeline):
            if "sequentialfeatureselector" in estimator.named_steps.keys():
                with warnings.catch_warnings(): # Filters runtimewarnings due to metric_dict having zeroes
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    features_selected_idx = get_feature_idx(estimator[0].get_metric_dict())
                    features_selected[key] = feature_names[features_selected_idx]
            if "mrmr" in estimator.named_steps.keys():
                features_selected_idx = estimator.named_steps["mrmr"].selected_features
                features_selected[key] = feature_names[features_selected_idx]

        if isinstance(estimator, GridSearchCV):
            estimator = estimator.best_estimator_
            if "sequentialfeatureselector" in estimator.named_steps.keys():
                with warnings.catch_warnings(): # Filters runtimewarnings due to metric_dict having zeroes
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    features_selected_idx = get_feature_idx(estimator[0].get_metric_dict())
                    features_selected[key] = feature_names[features_selected_idx]
            if "mrmr" in estimator.named_steps.keys():
                features_selected_idx = estimator.named_steps["mrmr"].selected_features
                features_selected[key] = feature_names[features_selected_idx]

        """
        else: 
            features_selected[key] = feature_names
        """
        
        # Allows for different numbers of features across nodes
        df = pd.DataFrame(dict([ (k,pd.Series(v)) for k,v in features_selected.items() ]))
    
    return df


# In[10]:


def save_result_dict(result_dict, classes, metric_path, heatmap_path):
    for key, value in result_dict.items():
        filepath = os.path.join(metric_path, key)
        if "probs" in key:
            if "sc" in key:
                pd.DataFrame(result_dict[key], columns=classes,
                             index = metadata_sc.index).to_csv(f"{filepath}.csv", index=True)
                plot_and_save_heatmaps(result_dict, classes, key, fold, f"{heatmap_path}")
            if "cl" in key:  
                pd.DataFrame(result_dict[key], columns=classes,
                             index = metadata_cl.index).to_csv(f"{filepath}.csv", index=True)
                plot_and_save_heatmaps(result_dict, classes, key, fold, f"{heatmap_path}")
            else:
                pd.DataFrame(result_dict[key], columns=classes,
                             ).to_csv(f"{filepath}.csv", index=True)

        if key== "preds_cl":
            pd.DataFrame(zip(result_dict["preds_cl"],metadata_cl["TCGA_type"]), 
             columns = ["Prediction","TCGA_type_true"], index= metadata_cl.index
                        ).to_csv(f"{filepath}.csv", index=True)

        else:
            pd.DataFrame(value).to_csv(f"{filepath}.csv", index=True)

# In[11]:


def save_inner_metrics(clf, feature_names_in, path):
    inner_scores = extract_inner_scores(clf)
    inner_features = extract_inner_features(clf, feature_names_in)
    
    inner_scores.to_csv(f"{path}/inner_scores.csv", index=True)
    inner_features.to_csv(f"{path}/inner_features.csv", index=True)

def get_classifiers(models, classifiers_dict):
    found_classifiers = {}
    for model in models:
        if model in classifiers_dict:
            found_classifiers[model] = classifiers_dict[model]

    return found_classifiers


# In[12]:

def extract_inner_fs_scores(estimators):
     with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        df = pd.DataFrame()
        for key1,item in estimators.items():
            # Needs to handle cases with a dummy classifier --> no performance metrics
            if isinstance(item, Pipeline):
                if "sequentialfeatureselector" in item.named_steps.keys():
                    metric_dict = item.named_steps["sequentialfeatureselector"].get_metric_dict()
                    for key2,item in metric_dict.items():
                        df.loc[key2, key1] = item["avg_score"]
                if "mrmr" in item.named_steps.keys():
                    break
            else:
                df.loc[:, key1] = None
        return df

def plot_inner_perf(df, save_path):
    df.plot(cmap="tab20")
    plt.legend(bbox_to_anchor=(1,1))
    plt.xlabel("N features")
    plt.ylabel("Balanced accuracy")
    plt.savefig(f"{save_path}/inner_perf_lineplot.png", dpi=600, bbox_inches='tight')


from scipy.sparse import issparse
import mrmr
import functools
from mrmr.pandas import f_classif
from mrmr.pandas import correlation
from mrmr.main import mrmr_base
from sklearn.base import TransformerMixin

def mrmr_classif(
        X, y, K,
        relevance='f', redundancy='c', denominator='mean',
        cat_features=None, cat_encoding='leave_one_out',
        only_same_domain=False, return_scores=False,
        n_jobs=-1, show_progress=True
):
    if issparse(X):
        X = pd.DataFrame(X.toarray())
        y = pd.Series(y).reset_index(drop=True)
    

    if cat_features:
        X = encode_df(X=X, y=y, cat_features=cat_features, cat_encoding=cat_encoding)

    if relevance == "f":
        relevance_func = functools.partial(f_classif, n_jobs=n_jobs)
    elif relevance == "ks":
        relevance_func = functools.partial(ks_classif, n_jobs=n_jobs)
    elif relevance == "rf":
        relevance_func = random_forest_classif
    else:
        relevance_func = relevance

    redundancy_func = functools.partial(correlation, n_jobs=n_jobs) if redundancy == 'c' else redundancy
    denominator_func = np.mean if denominator == 'mean' else (
        np.max if denominator == 'max' else denominator)

    relevance_args = {'X': X, 'y': y}
    redundancy_args = {'X': X}

    return mrmr_base(K=K, relevance_func=relevance_func, redundancy_func=redundancy_func,
                     relevance_args=relevance_args, redundancy_args=redundancy_args,
                     denominator_func=denominator_func, only_same_domain=only_same_domain,
                     return_scores=return_scores, show_progress=show_progress)




class MRMRClassifier(BaseEstimator, TransformerMixin):
    def __init__(self, K=10, relevance="f"):
        self.K = K
        self.relevance = relevance
        self.selected_features = None

    def fit(self, X, y):
        self.selected_features = mrmr_classif(X, y, K=self.K, relevance=self.relevance)
        return self  # Return self to enable method chaining

    def transform(self, X):
        if self.selected_features is None:
            raise ValueError("The model is not fitted yet. Please fit the model before calling transform.")
        if isinstance(X, pd.DataFrame):
            X_transformed = X.loc[:, self.selected_features]
        else:
            X_transformed = X[:, self.selected_features]
        return X_transformed

    def get_params(self, deep=True):
        return {'K': self.K}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

def extract_grid_search_info(clf):
    """
    Takes as input a classifier (sklearn pipeline)
    Extracts the cross-validation results from any gridsearchCV object contained in the pipeline
    Returns the results as a pandas dataframe
    """

    dfs = {}
    
    for key, i in clf.estimators_.items(): # This loop needs to handle dummy classifier objects that do not contain gridsearchCV
        try:
            df = pd.DataFrame(i.cv_results_)
        except:
            df = pd.DataFrame()

        df["node"] = key
        dfs[key] = df
    
    return pd.concat(dfs.values())

def plot_and_save_gs_plots(grid_search_result):

    try:
        sns.lineplot(extract_grid_search_info(classifier), x="param_mrmr__K", y="mean_test_score", hue="node")
        plt.legend(bbox_to_anchor=(1, 1))
        plt.savefig(f"{parent_folder}/Visualizations/gridsearch_test.png", bbox_inches='tight')
    except:
        print("No test set scores to plot")
        
    try:
        sns.lineplot(extract_grid_search_info(classifier), x="param_mrmr__K", y="mean_train_score", hue="node")
        plt.legend(bbox_to_anchor=(1, 1))
        plt.savefig(f"{parent_folder}/Visualizations/gridsearch_train.png", bbox_inches='tight')
    except:
        print("No train set scores to plot")
    

# Loading settings from environment variables

# Set dataset based on evironment variable. Default to batch corrected
env_variable_dataset = os.environ.get('dataset')
if env_variable_dataset:
    dataset = env_variable_dataset
else:
    dataset = "gene_exp_cov.csv"

# Choose whether to include normal samples
env_variable_include_normals = os.environ.get('include_normals')
if env_variable_include_normals == 'False':
    include_normals = False
else:
    include_normals = True

# Set levels via environment variable. Default to 2 levels
env_variable_levels = os.environ.get('levels')
if env_variable_levels:
    levels = env_variable_levels
else:
    levels = "2"

# Same with folds. Default to all folds
env_variable_folds  = os.environ.get('folds')
if env_variable_folds:
    my_list = env_variable_folds.split('/')
    # Convert strings of numbers to integers
    folds = [int(value) if value.isdigit() else value for value in my_list]
    
else:
    folds = [0,1,2,3,4,"final"]

# Also model names
env_variable_models  = os.environ.get('models')
if env_variable_models:
    model_names = env_variable_models.split('/')
    
else:
    print("No model specified")

# Also external dataset
env_variable_external_dataset = os.environ.get('external_dataset')
if env_variable_external_dataset:
    external_dataset = env_variable_external_dataset
else:
    external_dataset = None

# Also model names
env_variable_models  = os.environ.get('models')
if env_variable_models:
    model_names = env_variable_models.split('/')
    
else:
    print("No model specified")

# Load your data
work_dir = "processed_data/"
output_dir = "Results/external/"

data = load_data(f"{work_dir}exp/{dataset}")
metadata = load_data(f"{work_dir}metadata/metadata_primary.csv")

k_features_list = [10, 20, 40, 80, 160, 320, 640, 1000]

# Remove all non cancerous samples if include_normals is set to False
if not include_normals:
    data = data[metadata.Tumor_Normal == "Tumor"]
    metadata = metadata[metadata.Tumor_Normal == "Tumor"]
    nested_folds_list = load_folds(f'{work_dir}test_folds_tumor_only.json')
else:
    nested_folds_list = load_folds(f'{work_dir}test_folds.json')

# Separate data
data_tissues, data_cl, data_sc, metadata_tissues, metadata_cl, metadata_sc = separate_data(data, metadata)

if external_dataset:
    data_external = load_data(f"{work_dir}exp/{external_dataset}")

    dataset_name = external_dataset.lower()

    if "gse26712" in dataset_name:
        metadata_external = load_data(
            f"{work_dir}metadata/gse26712_metadata.csv"
        )
        mutual_information = load_data(
            f"{work_dir}mutual_information/foldwise_mutual_information_corrected_gse26712.csv"
        )
        if "z" in dataset_name:
            mutual_information = load_data(
                f"{work_dir}mutual_information/foldwise_mutual_information_corrected_gse26712_z.csv"
            )
    
    else:
        metadata_external = load_data(
            f"{work_dir}metadata/hgcc_metadata.csv"
        )
        mutual_information = load_data(
            f"{work_dir}mutual_information/foldwise_mutual_information_corrected_external.csv"
        )
else:
    data_external = None
    metadata_external = None
    mutual_information = load_data(
        f"{work_dir}mutual_information/foldwise_mutual_information_cov.csv"
    )

# Setting 2 level hierarchy (globality corp package)
class_hierarchy_2 = {
    ROOT: list(metadata_tissues["OncotreeLineage"].unique())
}

# Setting the second level
for lineage in metadata_tissues["OncotreeLineage"].unique():
    class_hierarchy_2[lineage] = list(metadata_tissues[metadata_tissues["OncotreeLineage"]== lineage]["Subtype"].unique())
    
# Setting up 3 level hierarchy
# 1st level:Tumor or normal
class_hierarchy_3 = {
    ROOT: list(metadata_tissues["Tumor_Normal"].unique())
}

# 2nd level: Organ of origin for normal tissues and TCGA types for tumor tissues
class_hierarchy_3["Normal"] = list(metadata_tissues["OncotreeLineage"].unique()+"_Normal")

tcga_types = list(metadata_tissues[metadata_tissues["Tumor_Normal"]== "Tumor"]["TCGA_type"].unique())
class_hierarchy_3["Tumor"] = tcga_types


# 3rd level: Subtype
for TCGA_type in tcga_types:
    class_hierarchy_3[TCGA_type] = list(metadata_tissues[(metadata_tissues['TCGA_type'] == TCGA_type) & 
                                      (metadata_tissues['Tumor_Normal'] == "Tumor")]
                                     ["Subtype"].unique())

# Alternate 3 level hierarchy (Tumor normal differentiation for each tissue separately)
class_hierarchy_3_alt = {
    ROOT: list(metadata_tissues["OncotreeLineage"].unique())
}

# Second level : Tumor Normal
level_2_unique = []
for lineage in metadata_tissues["OncotreeLineage"].unique():
    temp_list = list(lineage + "_" + metadata_tissues[metadata_tissues.OncotreeLineage == lineage].Tumor_Normal.unique())
    class_hierarchy_3_alt[lineage] = temp_list
    level_2_unique += temp_list

# Third level: Subtype
for value in level_2_unique:
    if "_Tumor" in value:
        value_trim = value.replace("_Tumor", "")
        class_hierarchy_3_alt[value] = list(metadata_tissues[(metadata_tissues.OncotreeLineage == value_trim) & (metadata_tissues.Tumor_Normal == "Tumor")].Subtype.unique())

# Alternate alternate hierarchy
class_hierarchy_3_alt_alt = {
    ROOT: list(metadata_tissues["OncotreeLineage"].unique())
}

# Second level : Tumor Normal
for lineage in metadata_tissues["OncotreeLineage"].unique():
    temp_list = list(metadata_tissues[metadata_tissues.OncotreeLineage == lineage].TCGA_type.value_counts().index)
    temp_list.append(lineage + "_Normal")
    class_hierarchy_3_alt_alt[lineage] = temp_list

# Third level: Subtype
for type in metadata_tissues.TCGA_type.value_counts().index:
    class_hierarchy_3_alt_alt[type] = list(metadata_tissues[metadata_tissues.TCGA_type == type].Subtype.unique())

    
if levels == "2":
    class_hierarchy = class_hierarchy_2
elif levels == "3":
    class_hierarchy = class_hierarchy_3
elif levels == "3_alt":
    class_hierarchy = class_hierarchy_3_alt
elif levels == "3_alt_alt":
    class_hierarchy = class_hierarchy_3_alt_alt

else:
    raise Exception(f"No level hierachy called {levels}")


# Setting the target and feature variables

#define target
y = metadata_tissues["Subtype"]

# Define training and testing data
X = data_tissues

# Define cell line data
X_cl = data_cl

# Define validation data
X_sc = data_sc
y_sc = metadata_sc.Subtype

# External dataset
external_data = data_external
external_target = metadata_external.Subtype if metadata_external is not None else None

# Selecting inner models

random_seed = 42

models_dict = {
    "gnb": GaussianNB(),
    "logistic_l1": LogisticRegression(penalty='l1', solver='liblinear', random_state=random_seed),
    "logistic_l2": LogisticRegression(penalty='l2', solver="liblinear", random_state=random_seed),
    "logistic_no_penalty": LogisticRegression(penalty=None, solver="saga", random_state=random_seed),
    "decision_tree": DecisionTreeClassifier(random_state=random_seed),
    "random_forest": RandomForestClassifier(random_state=random_seed, n_jobs=-1),
    "svm_linear": SVC(kernel='linear', probability=True, random_state=random_seed, cache_size=600),
    "svm_rbf": SVC(kernel='rbf', probability=True, random_state=random_seed, cache_size=600),
    "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "gradient_boosting": GradientBoostingClassifier(random_state=random_seed),
    "mlp": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=random_seed),
    "gaussian_process": GaussianProcessClassifier(kernel=1.0 * RBF(1.0), random_state=random_seed),
    "adaboost": AdaBoostClassifier(random_state=random_seed),
    "lda": LinearDiscriminantAnalysis(),
    "qda": QuadraticDiscriminantAnalysis(),
    "xgboost": XGBClassifier(objective='multi:softprob'),
    "lgbm": LGBMClassifier(random_state=random_seed),
    "elastic_net": LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, random_state=random_seed)
}

algorithms = ["lcpn", 
              #"lcn"
             ]
             
param_grids = {
    "gnb": {},
    "logistic_l1": {
        'C': [0.01, 0.1, 1, 10, 100]
    },
    "logistic_l2": {
        'C': [0.01, 0.1, 1, 10, 100]
    },
    "logistic_no_penalty": {},
    "decision_tree": {
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    "random_forest": {
        'n_estimators': [10, 50, 100],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    "svm_linear": {
        'C': [0.01, 0.1, 1, 10, 100]
    },
    "svm_rbf": {
        'C': [0.01, 0.1, 1, 10, 100],
        'gamma': ["scale"]
    },
    "knn": {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance']
    },
    "gradient_boosting": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    },
    "mlp": {
        'hidden_layer_sizes': [(50,), (100,), (100, 50)],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive']
    },
    "gaussian_process": {
        'max_iter_predict': [100, 200]
    },
    "adaboost": {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1]
    },
    "lda": {
        'solver': ['svd', 'lsqr', 'eigen']
    },
    "qda": {
        'reg_param': [0.0, 0.1, 0.5, 1.0]
    },
    "xgboost": {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.1, 0.3],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    },
    "lgbm": {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.1, 0.3], 
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
    },
    "elastic_net": {
        'C': [0.01, 0.1, 1, 10, 100],
        'l1_ratio': [0.25, 0.5, 0.75]
    }
}

def get_classifiers_with_grids(models, classifiers_dict, param_grids):
    found_classifiers = {}
    for model in models:
        if model in classifiers_dict:
            found_classifiers[model] = {
                "classifier": classifiers_dict[model],
                "param_grid": param_grids[model]
            }
    return found_classifiers

inner_models = get_classifiers_with_grids(model_names, models_dict, param_grids)

for algorithm in algorithms:
    for classifier_name, inner_model in inner_models.items():

        # Clone the classifier model
        inner_model2 = clone(inner_model["classifier"])
        
        # Define the pipeline
        pipeline = Pipeline([
            ("mrmr", MRMRClassifier(relevance="f")),  # Feature selection step
            #("scaler", RobustScaler(with_centering=False)), # Scaler that is robust against outliers
            ("classifier", inner_model2)  # Classifier step
        ], verbose=False)
        
        # Define the parameter grid for mrmr step
        param_grid = {
            'mrmr__K': k_features_list
        }
        
        # Extract the classifier's parameter grid from the inner_model dictionary
        if "param_grid" in inner_model:
            classifier_param_grid = inner_model["param_grid"]
            
            # Prefix classifier parameter names with 'classifier__' to match the pipeline
            classifier_param_grid_prefixed = {f'classifier__{key}': value for key, value in classifier_param_grid.items()}
            
            # Merge classifier param grid with the MRMR parameter grid
            param_grid.update(classifier_param_grid_prefixed)
        
        # Set up GridSearchCV
        grid_search = GridSearchCV(
            pipeline, 
            param_grid, 
            cv=5, 
            scoring='balanced_accuracy', 
            verbose=0,
            n_jobs=20,
            return_train_score=True
        )
        
        # Wrap GridSearchCV within the HierarchicalClassifier
        classifier_hc = HierarchicalClassifier(
            base_estimator=grid_search,
            class_hierarchy=class_hierarchy,
            algorithm=algorithm
        )
        
        for fold in folds:

            # Making directories for the results
            folders = ["Metrics","Visualizations", "Inner_metrics", "Inner_model", "Inner_model_fs"]
            folder_name = "normals_included" if include_normals else "tumor_only"
            parent_folder = f"{output_dir}{dataset}/{folder_name}/{algorithm}/{classifier_name}/Hierarchy_num_levels_{levels}/Fold_{str(fold)}"
            make_directories(folders, parent_folder)
            result_file = os.path.join(parent_folder, "Metrics", "balanced_accuracy_test.csv")
            
            # Skipping hierarhical models for lgbm and xgboost
            if classifier_name not in ("lgbm", "xgboost"):
                if os.path.exists(result_file):
                    print(f"Skipping Hierarchical classifier training for {classifier_name} at fold {fold}, as results already exist.")
                else:
                    result_dict, classifier, feature_names_in = test_hc_fold(classifier_hc, X, y, X_cl, X_sc, y_sc, mutual_information, fold, external_data, external_target)
                
                    # Extracting and saving inner model metrics + features
                    #save_inner_metrics(classifier, feature_names_in, f"{parent_folder}/Inner_metrics")
                    #inner_scores_fs = extract_inner_fs_scores(classifier.estimators_)
                    #inner_scores_fs.to_csv(parent_folder + "/Inner_metrics/inner_scores_fs.csv")
                    #plot_inner_perf(inner_scores_fs, parent_folder + "/Visualizations")
                    inner_features = extract_inner_features(classifier, feature_names_in)
                    inner_features.to_csv(f"{parent_folder}/Inner_metrics/inner_features.csv", index=True)
                    
                    #Saving the results into folders
                    save_result_dict(result_dict, classifier.classes_, os.path.join(parent_folder, "Metrics"), os.path.join(parent_folder, "Visualizations"))
                    
                    try:
                        plot_and_save_classwise(parent_folder, classifier_name)
                    
                        # Grid search results
                        gs_info = extract_grid_search_info(classifier)
                        gs_info.to_csv(f"{parent_folder}/Inner_metrics/grid_search_cv_results.csv", index=False)
                        plot_and_save_gs_plots(gs_info)
                        
                    except:
                        parent_folder = f"/sratch/{algorithm}/{classifier_name}/Hierarchy_num_levels_{levels}/Fold_{str(fold)}"
                        make_directories(folders, parent_folder)
                        plot_and_save_classwise(parent_folder, classifier_name)
                        # Grid search results
                        gs_info = extract_grid_search_info(classifier)
                        gs_info.to_csv(f"{parent_folder}/Inner_metrics/grid_search_cv_results.csv", index=False)
                        plot_and_save_gs_plots(gs_info)
                    

                    
                    # Saving the final model (only save the model from the final fold)
                    """
                    if fold == "final":
                        filename = os.path.join(parent_folder,"final_model.sav")
                        pickle.dump(classifier, open(filename, 'wb'))
                    """

            result_file = os.path.join(parent_folder, "Inner_model", "balanced_accuracy_test.csv")
            if os.path.exists(result_file):
                print(f"Skipping Inner classifier training for {classifier_name} at fold {fold}, as results already exist.")
            else:
                result_dict, classifier_inner, _ = test_hc_fold_encoder(inner_model2, X, y, X_cl, X_sc, y_sc, mutual_information, fold, external_data, external_target)
                try:
                    save_result_dict(result_dict, classifier_inner.classes_, os.path.join(parent_folder, "Inner_model"), os.path.join(parent_folder, "Inner_model"))
                except:
                    parent_folder = f"/sratch/{algorithm}/{classifier_name}/Hierarchy_num_levels_{levels}/Fold_{str(fold)}"
                    make_directories(folders, parent_folder)
                    save_result_dict(result_dict, classifier_inner.classes_, os.path.join(parent_folder, "Inner_model"), os.path.join(parent_folder, "Inner_model"))

            result_file = os.path.join(parent_folder, "Inner_model_fs", "balanced_accuracy_test.csv")
            if os.path.exists(result_file):
                print(f"Skipping Inner classifier with feature selection training for {classifier_name} at fold {fold}, as results already exist.")
            else:
                #Results using only the inner model with feature selection for comparison
                result_dict, classifier, feature_names_in = test_hc_fold_encoder(grid_search, X, y, X_cl, X_sc, y_sc, mutual_information, fold, external_data, external_target)
                features_selected = classifier.best_estimator_.named_steps["mrmr"].selected_features
                pd.DataFrame(features_selected).to_csv(parent_folder +"/Inner_model_fs/features.csv")
                #features = pd.DataFrame(classifier.named_steps["sequentialfeatureselector"].k_feature_names_)
                #features.to_csv(parent_folder +"/Inner_model_fs/features.csv")
                try:
                    save_result_dict(result_dict, classifier.classes_, os.path.join(parent_folder, "Inner_model_fs"), os.path.join(parent_folder, "Inner_model_fs"))
                except:
                    parent_folder = f"/sratch/{algorithm}/{classifier_name}/Hierarchy_num_levels_{levels}/Fold_{str(fold)}"
                    make_directories(folders, parent_folder)
                    save_result_dict(result_dict, classifier.classes_, os.path.join(parent_folder, "Inner_model_fs"), os.path.join(parent_folder, "Inner_model_fs"))