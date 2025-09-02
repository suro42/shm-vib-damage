from pathlib import Path


def main() -> None:
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    # TODO: implement real downloader
    for _ in []:
        pass


if __name__ == "__main__":
    main()
