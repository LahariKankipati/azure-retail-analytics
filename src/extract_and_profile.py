from pathlib import Path
import zipfile
import pandas as pd

ZIP_PATH = Path("8451_The_Complete_Journey_2_Sample.zip")
EXTRACT_DIR = Path("data/raw")

REQUIRED_FILES = [
    "400_households.csv",
    "400_transactions.csv",
    "400_products.csv",
]

def find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} inside {root}")
    return matches[0]

def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Please place {ZIP_PATH.name} in the project folder."
        )

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)

    print("Zip extracted successfully into:", EXTRACT_DIR.resolve())

    for filename in REQUIRED_FILES:
        path = find_file(EXTRACT_DIR, filename)
        df = pd.read_csv(path, nrows=5, dtype=str)

        print("\n" + "=" * 80)
        print(f"File: {filename}")
        print(f"Path: {path}")
        print("Columns:")
        print(list(df.columns))
        print("Sample rows:")
        print(df.head().to_string(index=False))

if __name__ == "__main__":
    main()