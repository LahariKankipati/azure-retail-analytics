from pathlib import Path
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

load_dotenv()

CLEAN_DIR = Path("data/cleaned")
SQL_FILE = Path("sql/create_tables.sql")

def get_engine():
    server = os.getenv("AZURE_SQL_SERVER")
    database = os.getenv("AZURE_SQL_DATABASE")
    username = os.getenv("AZURE_SQL_USERNAME")
    password = os.getenv("AZURE_SQL_PASSWORD")
    driver = os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

    missing = [
        key for key, value in {
            "AZURE_SQL_SERVER": server,
            "AZURE_SQL_DATABASE": database,
            "AZURE_SQL_USERNAME": username,
            "AZURE_SQL_PASSWORD": password,
        }.items()
        if not value
    ]

    if missing:
        raise ValueError(f"Missing values in .env: {missing}")

    params = quote_plus(
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        f"UID={username};"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Connection Timeout=30;"
    )

    return create_engine(
        f"mssql+pyodbc:///?odbc_connect={params}",
        fast_executemany=True
    )

def run_sql_file(engine, sql_path: Path):
    sql_script = sql_path.read_text()

    statements = [
        statement.strip()
        for statement in sql_script.split(";")
        if statement.strip()
    ]

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))

def main():
    engine = get_engine()

    households_path = CLEAN_DIR / "households_clean.csv"
    products_path = CLEAN_DIR / "products_clean.csv"
    transactions_path = CLEAN_DIR / "transactions_clean.csv"

    if not households_path.exists():
        raise FileNotFoundError("Missing households_clean.csv. Run 02_clean_prepare.py first.")

    if not products_path.exists():
        raise FileNotFoundError("Missing products_clean.csv. Run 02_clean_prepare.py first.")

    if not transactions_path.exists():
        raise FileNotFoundError("Missing transactions_clean.csv. Run 02_clean_prepare.py first.")

    households = pd.read_csv(households_path)
    products = pd.read_csv(products_path, dtype={"PRODUCT_NUM": str})
    transactions = pd.read_csv(transactions_path, dtype={"PRODUCT_NUM": str})

    transactions["PURCHASE_DATE"] = pd.to_datetime(
        transactions["PURCHASE_DATE"],
        errors="coerce"
    ).dt.date

    print("Creating SQL tables...")
    run_sql_file(engine, SQL_FILE)

    print("Loading Households...")
    households.to_sql(
        "Households",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=1000
    )

    print("Loading Products...")
    products.to_sql(
        "Products",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=1000
    )

    print("Loading Transactions. This may take a few minutes...")
    transactions.to_sql(
        "Transactions",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=5000
    )

    print("\nRow counts:")
    with engine.connect() as conn:
        for table in ["Households", "Products", "Transactions"]:
            result = conn.execute(text(f"SELECT COUNT(*) FROM dbo.{table}"))
            print(f"{table}: {result.scalar()} rows")

    print("\nData successfully loaded to Azure SQL.")

if __name__ == "__main__":
    main()