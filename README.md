# Machine Learning-Based Intrusion Detection for Cloud Networks

MCA minor project comparing Logistic Regression, Decision Tree,
Random Forest, XGBoost and a Neural Network (MLP) for binary
network intrusion detection on UNSW-NB15 and NSL-KDD.

## Datasets (download separately)
- UNSW-NB15: [add link to the source you used]
- NSL-KDD: [add link to the source you used]

## How to run
pip install -r requirements.txt
python cloud_ids_experiment.py \
  --unsw-train <training file> --unsw-test <testing file> \
  --nsl-train KDDTrain+.txt --nsl-test KDDTest+.txt \
  --out results

## Outputs
The `results/` folder holds the metrics tables (CSV) and charts (PNG).

## Author
Rohini
