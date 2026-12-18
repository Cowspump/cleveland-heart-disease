"""Export an existing fitted Week 4 pipeline without training."""
import json
from pathlib import Path


def export(prep, lr, filename="week4.json"):
    if type(lr).__name__ != "LogisticRegression" or list(lr.classes_) != list(range(5)):
        raise ValueError("Expected Week 4 logistic regression")
    names = list(prep.get_feature_names_out())
    expected = ["numbers__" + k for k in "age trestbps thalach ca chol_log1p oldpeak_log1p".split()]
    for key, codes in [("cp",[2,3,4]),("restecg",[1,2]),("slope",[2,3]),("thal",[6,7])]:
        expected.extend(f"categories__{key}_{code}" for code in codes)
    expected.extend("remainder__"+k for k in ["sex","fbs","exang","ca_thal_missing"])
    if [n.removesuffix(".0") for n in names] != expected:
        raise ValueError(f"Unexpected feature order: {names}")
    scaler = prep.named_transformers_["numbers"][-1]
    params = dict(mean=scaler.mean_, scale=scaler.scale_, weights=lr.coef_, bias=lr.intercept_)
    Path(filename).write_text(json.dumps({k:v.tolist() for k,v in params.items()}, allow_nan=False))


if __name__ == "__main__":
    import sys
    import joblib
    # Only load trusted local artifacts.
    pipeline = joblib.load(sys.argv[1])
    export(pipeline[0], pipeline[-1])
