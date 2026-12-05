import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import load_data, preprocess_data, train_and_evaluate

def test_data_loading():
    df = load_data()
    assert not df.empty
    assert "air_quality" in df.columns

def test_preprocessing():
    df = load_data()
    X, y, prep = preprocess_data(df)
    assert X.shape[1] == 6
    assert y.nunique() == 3

def test_training():
    results = train_and_evaluate()
    assert len(results) == 2
    assert all(0 <= r["accuracy"] <= 1 for r in results)
    assert all(r["macro_f1"] >= 0 for r in results)
