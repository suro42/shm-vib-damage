import argparse
from pathlib import Path

import yaml


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    args = p.parse_args()
    return yaml.safe_load(Path(args.config).read_text())


if __name__ == "__main__":
    from pprint import pprint

    pprint(parse_cli())
