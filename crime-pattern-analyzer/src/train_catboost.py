from src.pipeline import train_catboost_regression

if __name__ == "__main__":
    result = train_catboost_regression(states=None)
    print("✅ Training complete:", result)