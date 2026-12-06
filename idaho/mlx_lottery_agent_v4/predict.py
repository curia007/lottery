import argparse
from generic_engine import predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run predictions with a saved MLX CSV model")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--input", required=True, help="New CSV containing configured feature columns")
    parser.add_argument("--output", default="prediction_results.csv")
    args = parser.parse_args()
    predict(args.config, args.input, args.output)
