import argparse
from generic_engine import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a configurable MLX CSV model")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--csv", default=None, help="Override CSV path from config")
    args = parser.parse_args()
    train(args.config, args.csv)
