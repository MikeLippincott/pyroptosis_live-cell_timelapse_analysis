# Run the analysis modules. Notebooks are the source; `convert` writes the

set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

module0_download_data:
    bash 0.download_data/run.sh

module1_assess_photobleaching_and_clean:
    bash 1.assess_photobleaching_and_clean/run.sh

module2_extract_features_and_train_classifiers:
    bash 2.extract_features_and_train_classifiers/run.sh

module3_cell_fate_prediction:
    bash 3.cell_fate_prediction/run.sh

module4_predicting_death_mode:
    bash 4.predicting_death_mode/run.sh

all:
    @just convert
    @just module0_download_data
    @just module1_assess_photobleaching_and_clean
    @just module2_extract_features_and_train_classifiers
    @just module3_cell_fate_prediction
    @just module4_predicting_death_mode