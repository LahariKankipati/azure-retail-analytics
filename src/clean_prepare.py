from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/cleaned")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

def find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} inside {root}")
    return matches[0]

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.upper()
        .str.replace(" ", "_", regex=False)
    )
    return df

def strip_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({
            "nan": None,
            "NaN": None,
            "None": None,
            "null": None,
            "": None
        })
    return df

def clean_households(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df = clean_column_names(df)
    df = strip_text_columns(df)

    df = df.rename(columns={
        "L": "LOYALTY_FLAG",
        "MARITAL": "MARITAL_STATUS",
        "HOMEOWNER": "HOMEOWNER_DESC"
    })

    df["HSHD_NUM"] = pd.to_numeric(df["HSHD_NUM"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["HSHD_NUM"])
    df = df.drop_duplicates(subset=["HSHD_NUM"])

    expected_cols = [
        "HSHD_NUM",
        "LOYALTY_FLAG",
        "AGE_RANGE",
        "MARITAL_STATUS",
        "INCOME_RANGE",
        "HOMEOWNER_DESC",
        "HSHD_COMPOSITION",
        "HH_SIZE",
        "CHILDREN"
    ]

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing household columns: {missing_cols}")

    return df[expected_cols]

def clean_products(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df = clean_column_names(df)
    df = strip_text_columns(df)

    df["PRODUCT_NUM"] = df["PRODUCT_NUM"].astype(str).str.strip().str.zfill(8)

    df = df.dropna(subset=["PRODUCT_NUM"])
    df = df.drop_duplicates(subset=["PRODUCT_NUM"])

    expected_cols = [
        "PRODUCT_NUM",
        "DEPARTMENT",
        "COMMODITY",
        "BRAND_TY",
        "NATURAL_ORGANIC_FLAG"
    ]

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing product columns: {missing_cols}")

    return df[expected_cols]

def clean_transactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df = clean_column_names(df)
    df = strip_text_columns(df)

    df = df.rename(columns={
        "PURCHASE_": "PURCHASE_DATE",
        "STORE_R": "STORE_REGION",
        "YEAR": "YEAR_NUM"
    })

    df["HSHD_NUM"] = pd.to_numeric(df["HSHD_NUM"], errors="coerce").astype("Int64")
    df["BASKET_NUM"] = pd.to_numeric(df["BASKET_NUM"], errors="coerce").astype("Int64")
    df["PRODUCT_NUM"] = df["PRODUCT_NUM"].astype(str).str.strip().str.zfill(8)

    df["PURCHASE_DATE"] = pd.to_datetime(df["PURCHASE_DATE"], errors="coerce")

    df["SPEND"] = pd.to_numeric(df["SPEND"], errors="coerce")
    df["UNITS"] = pd.to_numeric(df["UNITS"], errors="coerce")
    df["WEEK_NUM"] = pd.to_numeric(df["WEEK_NUM"], errors="coerce").astype("Int64")
    df["YEAR_NUM"] = pd.to_numeric(df["YEAR_NUM"], errors="coerce").astype("Int64")

    df = df.dropna(subset=[
        "HSHD_NUM",
        "BASKET_NUM",
        "PRODUCT_NUM",
        "PURCHASE_DATE"
    ])

    df = df.drop_duplicates()

    expected_cols = [
        "HSHD_NUM",
        "BASKET_NUM",
        "PURCHASE_DATE",
        "PRODUCT_NUM",
        "SPEND",
        "UNITS",
        "STORE_REGION",
        "WEEK_NUM",
        "YEAR_NUM"
    ]

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing transaction columns: {missing_cols}")

    return df[expected_cols]

def main():
    household_path = find_file(RAW_DIR, "400_households.csv")
    transaction_path = find_file(RAW_DIR, "400_transactions.csv")
    product_path = find_file(RAW_DIR, "400_products.csv")

    households = clean_households(household_path)
    transactions = clean_transactions(transaction_path)
    products = clean_products(product_path)

    households.to_csv(CLEAN_DIR / "households_clean.csv", index=False)
    transactions.to_csv(CLEAN_DIR / "transactions_clean.csv", index=False)
    products.to_csv(CLEAN_DIR / "products_clean.csv", index=False)

    print("Cleaned files created successfully in:", CLEAN_DIR.resolve())
    print("Households shape:", households.shape)
    print("Transactions shape:", transactions.shape)
    print("Products shape:", products.shape)

    if len(transactions) >= 10000:
        print("Transaction requirement satisfied: 10K+ records available.")
    else:
        print("Warning: Transactions file has fewer than 10K records.")

    print("\nDate range:")
    print(transactions["PURCHASE_DATE"].min(), "to", transactions["PURCHASE_DATE"].max())

    print("\nHouseholds columns:")
    print(list(households.columns))

    print("\nTransactions columns:")
    print(list(transactions.columns))

    print("\nProducts columns:")
    print(list(products.columns))

if __name__ == "__main__":
    main()