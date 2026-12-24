# Data

The datasets are not redistributed here. Download each one from its official source and place it as shown:

| Folder | File(s) | Source |
|---|---|---|
| `data/cc/` | `creditcard.csv` | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| `data/ieee/` | `train_transaction.csv` | https://www.kaggle.com/c/ieee-fraud-detection |
| `data/paysim/` | `PS_20174392719_1491204439457_log.csv` | https://www.kaggle.com/datasets/ealaxi/paysim1 |
| `data/sparkov/` | `fraudTrain.csv`, `fraudTest.csv` | https://www.kaggle.com/datasets/kartik2112/fraud-detection |
| `data/baf/` | `Base.csv`, `Variant I.csv` … `Variant V.csv` | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 |

Check that your files match the versions we used:

```
cd data
sha256sum -c SHA256SUMS.txt          # Linux / macOS
```
On Windows (PowerShell): `Get-FileHash .\cc\creditcard.csv -Algorithm SHA256` and compare with `SHA256SUMS.txt`.
