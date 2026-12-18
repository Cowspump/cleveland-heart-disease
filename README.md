# Cleveland heart disease classification

RetakeRunners · Team 62

[Инструкция на русском — публикация, запуск и демонстрация](INSTRUCTIONS.md)

The exam app uses 13 measurements to predict one of five recorded classes in the UCI Cleveland dataset. Class 0 means no diagnosed heart disease in the record. Classes 1–4 are four disease categories. This is a classroom demonstration and should never be used for medical decisions.

## Run the Streamlit app

Use Python 3.12. From the repository root on macOS or Linux, run the following once.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the live demo or an offline backup, run the command below from the repository root and open [localhost:8501](http://localhost:8501).

```sh
.venv/bin/python -m streamlit run app.py
```

The app loads the saved logistic regression pipeline from `week4.joblib` using joblib and caches it. Test examples and slider ranges come from `src/cleveland-model.json`. No training or dataset download runs at startup. Only load trusted joblib files.

## Streamlit Community Cloud

Use the [Streamlit deployment form](https://share.streamlit.io/deploy) with these settings.

| Setting | Value |
| --- | --- |
| Repository | Cowspump/cleveland-heart-disease |
| Branch | main |
| Main file | app.py |
| Python | 3.12 |
| Access | Public |

Keep the full repository structure, including `src/cleveland-model.json`. No secrets are required. Check the deployed URL on a phone without signing in. Open it 15–30 minutes before the demo and keep the local copy running.

## Live demo

1. Select **Record #57** and click **Predict**. The model predicts class 0 at 66.1%. The recorded class is 1. This is a false negative.
2. Change **Major vessels** from 0 to 1. The prediction changes to class 1 at 40.2%. This is a modified example. Its true label is unknown.
3. Select **Record #157** and click **Predict**. The model predicts class 1 at 58.5%, matching the record.

The display compares the current inputs with the selected test record. Probability changes are in percentage points. Feature effects show changes in the score difference between the new and previous leaders, or the two highest scoring classes if the leader stays the same. Each effect is the change in a processed feature multiplied by the difference in the two class coefficients. One-hot components are grouped by input. These effects explain the calculation only.

## Model and evaluation

The original stratified split uses seed 42 with 242 training and 61 test records. Preprocessing flags missing ca or thal, applies log1p to cholesterol and ST depression, fills missing values with training modes, standardizes six numeric features and one-hot encodes four categorical features. The Streamlit app prepares the flag and logarithms before calling the saved pipeline. The remaining transformations are part of the pipeline.

| Logistic regression | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Original, C = 1 | 37/61 | 60.7% | 0.357 |
| Tuned, C = 0.3 | 38/61 | 62.3% | 0.337 |

The exam app uses the original model because it scored higher on the project's main metric, macro F1. It classified 29 of 33 class 0 records correctly but missed the exact label for all three class 4 records. The optional React comparison uses C selected by five-fold cross-validation on the training split. Its small accuracy gain on this test set does not establish a general improvement.

Run `python -m unittest test_app` in the activated environment to check all test records and the demo interactions. The separate `train.py` script is only for reproducing the experiment. Running it overwrites the saved artifacts.

## React version

Use Node 24. Run `npm ci`, then `npm run dev -- --host 127.0.0.1`. With Chrome installed and the development server listening on port 5173, run `npm test` in another terminal. The React version runs in the browser using the saved JSON export. For Vercel use the Vite preset, build command `npm run build` and output folder `dist`.

## Data

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) by A. Janosi, W. Steinbrunn, M. Pfisterer and R. Detrano. DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes the processed Cleveland file and derived test examples, ranges and predictions.
