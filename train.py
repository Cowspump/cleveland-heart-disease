"""Reproduce Week 4 using the original split and preprocessing."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from export_model import export

columns = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
df = pd.read_csv("processed.cleveland.data", names=columns, na_values="?")
X = df.drop(columns="num").copy()
y = df["num"]
# Keep the original missingness before the pipeline fills these values.
missing = X[["ca", "thal"]].isna().any(axis=1)
X["ca_thal_missing"] = missing.astype(int)
for col in ["chol", "oldpeak"]:
    X[col + "_log1p"] = np.log1p(X.pop(col))
split = dict(test_size=0.2, stratify=y, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, **split)
numeric = "age trestbps thalach ca chol_log1p oldpeak_log1p".split()
categorical = ["cp", "restecg", "slope", "thal"]


def build_model(classifier):
    fill = SimpleImputer(strategy="most_frequent")
    numbers = make_pipeline(fill, StandardScaler())
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore")
    categories = make_pipeline(SimpleImputer(strategy="most_frequent"), encoder)
    steps = [("numbers", numbers, numeric), ("categories", categories, categorical)]
    prep = ColumnTransformer(steps, remainder="passthrough")
    return make_pipeline(prep, classifier)


folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Choose regularization using only the 242 training observations.
cv = {}
for C in [1, 0.01, 0.03, 0.1, 0.3, 3, 10]:
    pipeline = build_model(LogisticRegression(C=C, max_iter=2000))
    scores = cross_validate(pipeline, X_train, y_train, cv=folds,
                            scoring=["f1_macro", "accuracy"])
    cv[C] = [float(scores["test_"+k].mean()) for k in ("f1_macro", "accuracy")]
print(cv)
best = max(cv, key=cv.get)
artifacts = []
for C in dict.fromkeys([1, best]):
    pipeline = build_model(LogisticRegression(C=C, max_iter=2000))
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    matrix = confusion_matrix(y_test, pred).tolist()
    if C == 1:
        assert matrix == [[29,3,1,0,0],[5,4,2,0,0],[2,1,1,3,0],[0,1,2,3,1],[0,2,0,1,0]]
    print(C, matrix, (pred == y_test).mean(), f1_score(y_test,pred,average="macro"))
    stem = "week4" if C == 1 else "tuned"
    joblib.dump(pipeline, stem+".joblib")
    export(pipeline[0], pipeline[-1], stem+".json")
    params = json.loads(Path(stem+".json").read_text())
    prep = pipeline[0].named_transformers_
    artifacts.append(dict(**params,C=C,cv=cv[C],matrix=matrix,
        fill=[prep["numbers"][0].statistics_[3],prep["categories"][0].statistics_[3]],
        f1=f1_score(y_test,pred,average="macro"),
        probabilities=pipeline.predict_proba(X_test).tolist()))

raw = df.drop(columns="num")
cases = [dict(id=int(i), actual=int(y.loc[i]), x=json.loads(raw.loc[i].to_json()))
         for i in X_test.index]
bounds = {k:[raw[k].min(),raw[k].max()] for k in raw}
Path("src/cleveland-model.json").write_text(json.dumps(dict(cases=cases,bounds=bounds,models=artifacts),
                                           allow_nan=False))
