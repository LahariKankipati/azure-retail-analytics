import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from urllib.parse import quote_plus

load_dotenv()

def get_engine():
    driver = os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

    params = quote_plus(
        f"DRIVER={{{driver}}};"
        f"SERVER={os.getenv('AZURE_SQL_SERVER')};"
        f"DATABASE={os.getenv('AZURE_SQL_DATABASE')};"
        f"UID={os.getenv('AZURE_SQL_USERNAME')};"
        f"PWD={os.getenv('AZURE_SQL_PASSWORD')};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Connection Timeout=30;"
    )

    return create_engine(f"mssql+pyodbc:///?odbc_connect={params}")

def main():
    engine = get_engine()

    query = """
    SELECT TOP 100
        h.HSHD_NUM,
        t.BASKET_NUM,
        t.PURCHASE_DATE AS [DATE],
        t.PRODUCT_NUM,
        p.DEPARTMENT,
        p.COMMODITY,
        t.SPEND,
        t.UNITS,
        t.STORE_REGION,
        t.WEEK_NUM,
        t.YEAR_NUM,
        h.LOYALTY_FLAG,
        h.AGE_RANGE,
        h.MARITAL_STATUS,
        h.INCOME_RANGE,
        h.HOMEOWNER_DESC,
        h.HSHD_COMPOSITION,
        h.HH_SIZE,
        h.CHILDREN,
        p.BRAND_TY,
        p.NATURAL_ORGANIC_FLAG
    FROM dbo.Transactions t
    INNER JOIN dbo.Households h
        ON t.HSHD_NUM = h.HSHD_NUM
    INNER JOIN dbo.Products p
        ON t.PRODUCT_NUM = p.PRODUCT_NUM
    WHERE h.HSHD_NUM = 10
    ORDER BY
        h.HSHD_NUM,
        t.BASKET_NUM,
        t.PURCHASE_DATE,
        t.PRODUCT_NUM,
        p.DEPARTMENT,
        p.COMMODITY;
    """

    df = pd.read_sql(query, engine)

    print("Sample pull for HSHD_NUM = 10")
    print("Rows returned:", len(df))
    print(df.head(25).to_string(index=False))

    output_path = "sample_pull_hshd_10.csv"
    df.to_csv(output_path, index=False)

    print(f"\nSaved output file: {output_path}")

if __name__ == "__main__":
    main()