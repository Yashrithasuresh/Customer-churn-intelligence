# Data folder

`WA_Fn-UseC_-Telco-Customer-Churn.csv` is the IBM Telco Customer Churn dataset
(7,043 customers, 21 columns; the `Churn` column is the target).

Official page: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

A copy of the same table from a public GitHub mirror was placed here when this project
was built. If the file is ever missing, download it from Kaggle and save it in this folder
with exactly that file name, or point to another path:

```
python run_all.py --data path/to/your_file.csv
```

To test the code without the real data, generate a synthetic file (for checking that the
code runs only; never report results from it):

```
python -m src.make_sample_data --out data/sample_telco_synthetic.csv
python run_all.py --fast --data data/sample_telco_synthetic.csv
```
