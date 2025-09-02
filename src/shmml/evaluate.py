import pandas as pd

from shmml.cli import parse_cli

if __name__ == "__main__":
    _ = parse_cli()
    df = pd.read_parquet("data/processed/features.parquet")
    print(df.describe(include="all").T)
