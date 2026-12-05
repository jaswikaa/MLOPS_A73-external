"""Simple orchestration pipeline: load -> preprocess -> train -> evaluate."""
from train import load_data, preprocess_data, train_and_evaluate

def run_pipeline():
    print("1. DATA LOADING")
    df = load_data()
    print("Loaded shape:", df.shape)
    print("2. PREPROCESSING")
    X, y, prep = preprocess_data(df)
    print("Features:", X.shape, "Target:", y.shape)
    print("3. MODEL TRAINING AND 4. EVALUATION")
    train_and_evaluate()
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    run_pipeline()
