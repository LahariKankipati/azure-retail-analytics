import os

# Important for Mac + Homebrew ODBC driver
os.environ["ODBCSYSINI"] = "/opt/homebrew/etc"
os.environ["ODBCINSTINI"] = "odbcinst.ini"

from urllib.parse import quote_plus

import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Retail Analytics Web App",
    page_icon="🛒",
    layout="wide"
)

load_dotenv()


# ---------------------------------------------------------
# Login Session State
# ---------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "email" not in st.session_state:
    st.session_state.email = ""


# ---------------------------------------------------------
# Database Connection
# ---------------------------------------------------------
@st.cache_resource
def get_engine():
    server = os.getenv("AZURE_SQL_SERVER")
    database = os.getenv("AZURE_SQL_DATABASE")
    username = os.getenv("AZURE_SQL_USERNAME")
    password = os.getenv("AZURE_SQL_PASSWORD")
    driver = os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

    if not all([server, database, username, password]):
        st.error("Missing Azure SQL connection details in .env file.")
        st.stop()

    # Azure SQL works best with full server name and tcp port
    if not server.endswith(".database.windows.net"):
        st.error(
            "AZURE_SQL_SERVER should be the full server name, like: "
            "your-server-name.database.windows.net"
        )
        st.stop()

    params = quote_plus(
        f"DRIVER={{{driver}}};"
        f"SERVER=tcp:{server},1433;"
        f"DATABASE={database};"
        f"UID={username};"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Connection Timeout=60;"
        "LoginTimeout=60;"
    )

    return create_engine(
        f"mssql+pyodbc:///?odbc_connect={params}",
        fast_executemany=True,
        pool_pre_ping=True,
        pool_recycle=300
    )


def run_query(query, params=None):
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


# ---------------------------------------------------------
# Joined Household Data Pull
# ---------------------------------------------------------
def get_household_data(hshd_num: int, limit: int = 500):
    query = f"""
        SELECT TOP {limit}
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
        WHERE h.HSHD_NUM = :hshd_num
        ORDER BY
            h.HSHD_NUM,
            t.BASKET_NUM,
            t.PURCHASE_DATE,
            t.PRODUCT_NUM,
            p.DEPARTMENT,
            p.COMMODITY;
    """
    return run_query(query, {"hshd_num": hshd_num})


# ---------------------------------------------------------
# Dashboard Query Functions
# ---------------------------------------------------------
@st.cache_data(ttl=600)
def get_dashboard_kpis():
    query = """
        SELECT
            COUNT(DISTINCT HSHD_NUM) AS total_households,
            COUNT(DISTINCT BASKET_NUM) AS total_baskets,
            COUNT(*) AS total_transactions,
            SUM(SPEND) AS total_spend,
            SUM(UNITS) AS total_units,
            AVG(SPEND) AS avg_transaction_spend
        FROM dbo.Transactions;
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_monthly_sales():
    query = """
        SELECT
            YEAR(PURCHASE_DATE) AS year_num,
            MONTH(PURCHASE_DATE) AS month_num,
            CONCAT(
                YEAR(PURCHASE_DATE),
                '-',
                RIGHT('0' + CAST(MONTH(PURCHASE_DATE) AS VARCHAR(2)), 2)
            ) AS year_month,
            SUM(SPEND) AS total_spend,
            SUM(UNITS) AS total_units,
            COUNT(DISTINCT BASKET_NUM) AS basket_count,
            COUNT(DISTINCT HSHD_NUM) AS household_count
        FROM dbo.Transactions
        GROUP BY
            YEAR(PURCHASE_DATE),
            MONTH(PURCHASE_DATE)
        ORDER BY
            YEAR(PURCHASE_DATE),
            MONTH(PURCHASE_DATE);
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_department_sales():
    query = """
        SELECT TOP 15
            p.DEPARTMENT,
            SUM(t.SPEND) AS total_spend,
            SUM(t.UNITS) AS total_units,
            COUNT(DISTINCT t.BASKET_NUM) AS basket_count
        FROM dbo.Transactions t
        INNER JOIN dbo.Products p
            ON t.PRODUCT_NUM = p.PRODUCT_NUM
        WHERE p.DEPARTMENT IS NOT NULL
        GROUP BY p.DEPARTMENT
        ORDER BY total_spend DESC;
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_commodity_sales():
    query = """
        SELECT TOP 15
            p.COMMODITY,
            SUM(t.SPEND) AS total_spend,
            SUM(t.UNITS) AS total_units,
            COUNT(DISTINCT t.BASKET_NUM) AS basket_count
        FROM dbo.Transactions t
        INNER JOIN dbo.Products p
            ON t.PRODUCT_NUM = p.PRODUCT_NUM
        WHERE p.COMMODITY IS NOT NULL
        GROUP BY p.COMMODITY
        ORDER BY total_spend DESC;
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_brand_preference():
    query = """
        SELECT
            p.BRAND_TY,
            SUM(t.SPEND) AS total_spend,
            SUM(t.UNITS) AS total_units,
            COUNT(DISTINCT t.BASKET_NUM) AS basket_count
        FROM dbo.Transactions t
        INNER JOIN dbo.Products p
            ON t.PRODUCT_NUM = p.PRODUCT_NUM
        WHERE p.BRAND_TY IS NOT NULL
        GROUP BY p.BRAND_TY
        ORDER BY total_spend DESC;
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_region_sales():
    query = """
        SELECT
            STORE_REGION,
            SUM(SPEND) AS total_spend,
            SUM(UNITS) AS total_units,
            COUNT(DISTINCT BASKET_NUM) AS basket_count,
            COUNT(DISTINCT HSHD_NUM) AS household_count
        FROM dbo.Transactions
        WHERE STORE_REGION IS NOT NULL
        GROUP BY STORE_REGION
        ORDER BY total_spend DESC;
    """
    return run_query(query)


@st.cache_data(ttl=600)
def get_month_name_sales():
    query = """
        SELECT
            MONTH(PURCHASE_DATE) AS month_num,
            DATENAME(MONTH, PURCHASE_DATE) AS month_name,
            SUM(SPEND) AS total_spend,
            SUM(UNITS) AS total_units,
            COUNT(DISTINCT BASKET_NUM) AS basket_count
        FROM dbo.Transactions
        GROUP BY
            MONTH(PURCHASE_DATE),
            DATENAME(MONTH, PURCHASE_DATE)
        ORDER BY month_num;
    """
    return run_query(query)


# ---------------------------------------------------------
# Upload / Cleaning Functions
# ---------------------------------------------------------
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
            "NULL": None,
            "": None
        })

    return df


def clean_households_uploaded(file) -> pd.DataFrame:
    df = pd.read_csv(file, dtype=str)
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


def clean_products_uploaded(file) -> pd.DataFrame:
    df = pd.read_csv(file, dtype=str)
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


def clean_transactions_uploaded(file) -> pd.DataFrame:
    df = pd.read_csv(file, dtype=str)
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

    df["PURCHASE_DATE"] = pd.to_datetime(
        df["PURCHASE_DATE"],
        format="%d-%b-%y",
        errors="coerce"
    )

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


def recreate_sql_tables():
    create_table_sql = """
    DROP TABLE IF EXISTS dbo.Transactions;
    DROP TABLE IF EXISTS dbo.Products;
    DROP TABLE IF EXISTS dbo.Households;

    CREATE TABLE dbo.Households (
        HSHD_NUM INT NOT NULL PRIMARY KEY,
        LOYALTY_FLAG VARCHAR(10),
        AGE_RANGE VARCHAR(100),
        MARITAL_STATUS VARCHAR(50),
        INCOME_RANGE VARCHAR(100),
        HOMEOWNER_DESC VARCHAR(100),
        HSHD_COMPOSITION VARCHAR(100),
        HH_SIZE VARCHAR(100),
        CHILDREN VARCHAR(100)
    );

    CREATE TABLE dbo.Products (
        PRODUCT_NUM VARCHAR(20) NOT NULL PRIMARY KEY,
        DEPARTMENT VARCHAR(100),
        COMMODITY VARCHAR(100),
        BRAND_TY VARCHAR(50),
        NATURAL_ORGANIC_FLAG VARCHAR(10)
    );

    CREATE TABLE dbo.Transactions (
        TRANSACTION_ID INT IDENTITY(1,1) PRIMARY KEY,
        HSHD_NUM INT NOT NULL,
        BASKET_NUM BIGINT NOT NULL,
        PURCHASE_DATE DATE NOT NULL,
        PRODUCT_NUM VARCHAR(20) NOT NULL,
        SPEND DECIMAL(10,2),
        UNITS DECIMAL(10,2),
        STORE_REGION VARCHAR(100),
        WEEK_NUM INT,
        YEAR_NUM INT,

        CONSTRAINT FK_Transactions_Households 
            FOREIGN KEY (HSHD_NUM)
            REFERENCES dbo.Households(HSHD_NUM),

        CONSTRAINT FK_Transactions_Products 
            FOREIGN KEY (PRODUCT_NUM)
            REFERENCES dbo.Products(PRODUCT_NUM)
    );

    CREATE INDEX IX_Transactions_HSHD_NUM
    ON dbo.Transactions(HSHD_NUM);

    CREATE INDEX IX_Transactions_PRODUCT_NUM
    ON dbo.Transactions(PRODUCT_NUM);

    CREATE INDEX IX_Transactions_BASKET_NUM
    ON dbo.Transactions(BASKET_NUM);
    """

    statements = [
        statement.strip()
        for statement in create_table_sql.split(";")
        if statement.strip()
    ]

    engine = get_engine()

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def load_uploaded_data_to_sql(households_df, products_df, transactions_df):
    engine = get_engine()

    transactions_df = transactions_df.copy()
    transactions_df["PURCHASE_DATE"] = pd.to_datetime(
        transactions_df["PURCHASE_DATE"],
        errors="coerce"
    ).dt.date

    recreate_sql_tables()

    households_df.to_sql(
        "Households",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=1000
    )

    products_df.to_sql(
        "Products",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=1000
    )

    transactions_df.to_sql(
        "Transactions",
        engine,
        schema="dbo",
        if_exists="append",
        index=False,
        chunksize=5000
    )

    st.cache_data.clear()


# ---------------------------------------------------------
# Login Page
# ---------------------------------------------------------
def show_login_page():
    st.title("🛒 Retail Analytics Web Application")

    st.write(
        "This web application analyzes 84.51° / Kroger retail transaction data "
        "using Azure SQL Database and Python."
    )

    st.subheader("User Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    email = st.text_input("Email")

    col1, col2 = st.columns(2)

    with col1:
        login_clicked = st.button("Login", type="primary", use_container_width=True)

    with col2:
        demo_clicked = st.button("Demo Login", use_container_width=True)

    if login_clicked:
        if username and password and email:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.email = email
            st.rerun()
        else:
            st.error("Please enter Username, Password, and Email.")

    if demo_clicked:
        st.session_state.logged_in = True
        st.session_state.username = "demo_user"
        st.session_state.email = "demo@retail.com"
        st.rerun()

    st.markdown("---")

    st.subheader("Project Objective")

    st.write(
        "The goal of this project is to create a cloud-based retail analytics solution "
        "that helps understand customer engagement, spending behavior, product preferences, "
        "and opportunities to improve the shopper experience."
    )


# ---------------------------------------------------------
# Login Gate
# ---------------------------------------------------------
if not st.session_state.logged_in:
    show_login_page()
    st.stop()


# ---------------------------------------------------------
# Sidebar Navigation After Login
# ---------------------------------------------------------
st.sidebar.title("Retail Analytics")
st.sidebar.success(f"Logged in as {st.session_state.username}")

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.email = ""
    st.rerun()

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Sample Data Pull - Household 10",
        "Search Household Data",
        "Database Health Check",
        "Retail Dashboard",
        "Data Loading Web App",
        "ML Placeholder"
    ]
)


# ---------------------------------------------------------
# Home Page After Login
# ---------------------------------------------------------
if page == "Home":
    st.title(f"Welcome, {st.session_state.username} 👋")

    st.write(
        "You are now logged in. Use the sidebar to access the data pull, household search, "
        "database health check, retail dashboard, data loading page, and ML analysis."
    )

    st.subheader("Available App Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("📄 Sample Data Pull for Household #10")
        st.info("🔍 Search Household Data")

    with col2:
        st.info("🩺 Database Health Check")
        st.info("📊 Retail Dashboard")

    with col3:
        st.info("📤 Data Loading Web App")
        st.info("🤖 Machine Learning Analysis")


# ---------------------------------------------------------
# Sample Data Pull Page
# ---------------------------------------------------------
elif page == "Sample Data Pull - Household 10":
    st.title("Sample Data Pull for Household #10")

    st.write(
        "This page displays the required joined data pull for HSHD_NUM = 10. "
        "The query joins Households, Transactions, and Products using HSHD_NUM and PRODUCT_NUM."
    )

    try:
        df = get_household_data(10, limit=500)

        st.metric("Rows Returned", len(df))

        if df.empty:
            st.warning("No records found for HSHD_NUM = 10.")
        else:
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Household 10 Data Pull as CSV",
                data=csv,
                file_name="sample_pull_hshd_10.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error("Could not load sample data pull.")
        st.exception(e)


# ---------------------------------------------------------
# Interactive Search Page
# ---------------------------------------------------------
elif page == "Search Household Data":
    st.title("Search Household Data Pull")

    st.write(
        "Enter a household number to generate a joined data pull from Households, "
        "Transactions, and Products."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        hshd_num = st.number_input(
            "Enter HSHD_NUM",
            min_value=1,
            max_value=9999,
            value=10,
            step=1
        )

    with col2:
        limit = st.selectbox(
            "Maximum rows to display",
            [100, 500, 1000, 5000],
            index=1
        )

    if st.button("Search", type="primary"):
        try:
            df = get_household_data(int(hshd_num), limit=int(limit))

            st.metric("Rows Returned", len(df))

            if df.empty:
                st.warning(f"No records found for HSHD_NUM = {hshd_num}.")
            else:
                st.dataframe(df, use_container_width=True)

                total_spend = df["SPEND"].sum()
                total_units = df["UNITS"].sum()
                basket_count = df["BASKET_NUM"].nunique()

                kpi1, kpi2, kpi3 = st.columns(3)

                kpi1.metric("Total Spend", f"${total_spend:,.2f}")
                kpi2.metric("Total Units", f"{total_units:,.0f}")
                kpi3.metric("Unique Baskets", basket_count)

                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Search Result as CSV",
                    data=csv,
                    file_name=f"household_{hshd_num}_data_pull.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error("Could not search household data.")
            st.exception(e)


# ---------------------------------------------------------
# Database Health Check Page
# ---------------------------------------------------------
elif page == "Database Health Check":
    st.title("Database Health Check")

    st.write("This page confirms that the Azure SQL tables are loaded correctly.")

    try:
        counts_query = """
            SELECT 'Households' AS table_name, COUNT(*) AS row_count FROM dbo.Households
            UNION ALL
            SELECT 'Products' AS table_name, COUNT(*) AS row_count FROM dbo.Products
            UNION ALL
            SELECT 'Transactions' AS table_name, COUNT(*) AS row_count FROM dbo.Transactions;
        """

        counts_df = run_query(counts_query)

        st.subheader("Table Row Counts")
        st.dataframe(counts_df, use_container_width=True)

        date_query = """
            SELECT
                MIN(PURCHASE_DATE) AS min_purchase_date,
                MAX(PURCHASE_DATE) AS max_purchase_date
            FROM dbo.Transactions;
        """

        date_df = run_query(date_query)

        st.subheader("Transaction Date Range")
        st.dataframe(date_df, use_container_width=True)

    except Exception as e:
        st.error("Database health check failed.")
        st.exception(e)


# ---------------------------------------------------------
# Retail Dashboard Page
# ---------------------------------------------------------
elif page == "Retail Dashboard":
    st.title("Retail Dashboard")

    st.write(
        "This dashboard explores customer engagement, spending behavior, product category performance, "
        "brand preference, regional patterns, and seasonal trends using the 84.51° / Kroger retail dataset."
    )

    try:
        kpis = get_dashboard_kpis()
        monthly_sales = get_monthly_sales()
        department_sales = get_department_sales()
        commodity_sales = get_commodity_sales()
        brand_preference = get_brand_preference()
        region_sales = get_region_sales()
        month_name_sales = get_month_name_sales()

        st.subheader("Executive KPI Summary")

        total_households = int(kpis.loc[0, "total_households"])
        total_baskets = int(kpis.loc[0, "total_baskets"])
        total_transactions = int(kpis.loc[0, "total_transactions"])
        total_spend = float(kpis.loc[0, "total_spend"])
        total_units = float(kpis.loc[0, "total_units"])
        avg_transaction_spend = float(kpis.loc[0, "avg_transaction_spend"])

        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Total Households", f"{total_households:,}")
        kpi2.metric("Total Baskets", f"{total_baskets:,}")
        kpi3.metric("Total Transactions", f"{total_transactions:,}")

        kpi4, kpi5, kpi6 = st.columns(3)
        kpi4.metric("Total Spend", f"${total_spend:,.2f}")
        kpi5.metric("Total Units", f"{total_units:,.0f}")
        kpi6.metric("Avg Transaction Spend", f"${avg_transaction_spend:,.2f}")

        st.markdown("---")

        st.subheader("1. Customer Engagement Over Time")

        fig_monthly = px.line(
            monthly_sales,
            x="year_month",
            y="total_spend",
            markers=True,
            title="Monthly Total Spend Trend",
            labels={"year_month": "Month", "total_spend": "Total Spend"}
        )
        st.plotly_chart(fig_monthly, use_container_width=True)

        fig_baskets = px.line(
            monthly_sales,
            x="year_month",
            y="basket_count",
            markers=True,
            title="Monthly Basket Count Trend",
            labels={"year_month": "Month", "basket_count": "Basket Count"}
        )
        st.plotly_chart(fig_baskets, use_container_width=True)

        st.info(
            "Business interpretation: Monthly spend and basket count help identify whether customer engagement "
            "is increasing, decreasing, or fluctuating over time."
        )

        st.markdown("---")

        st.subheader("2. Product Category Performance")

        col1, col2 = st.columns(2)

        with col1:
            fig_dept = px.bar(
                department_sales,
                x="total_spend",
                y="DEPARTMENT",
                orientation="h",
                title="Top Departments by Spend",
                labels={"total_spend": "Total Spend", "DEPARTMENT": "Department"}
            )
            fig_dept.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_dept, use_container_width=True)

        with col2:
            fig_comm = px.bar(
                commodity_sales,
                x="total_spend",
                y="COMMODITY",
                orientation="h",
                title="Top Commodities by Spend",
                labels={"total_spend": "Total Spend", "COMMODITY": "Commodity"}
            )
            fig_comm.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_comm, use_container_width=True)

        st.info(
            "Business interpretation: Top departments and commodities show where customers spend the most. "
            "These categories can be prioritized for inventory planning and promotions."
        )

        st.markdown("---")

        st.subheader("3. Brand Preference: Private vs National")

        fig_brand = px.pie(
            brand_preference,
            names="BRAND_TY",
            values="total_spend",
            title="Spend Share by Brand Type"
        )
        st.plotly_chart(fig_brand, use_container_width=True)

        st.dataframe(brand_preference, use_container_width=True)

        st.info(
            "Business interpretation: Brand preference helps retailers understand whether shoppers lean more toward "
            "private label or national brand products."
        )

        st.markdown("---")

        st.subheader("4. Regional Spending Patterns")

        fig_region = px.bar(
            region_sales,
            x="STORE_REGION",
            y="total_spend",
            title="Total Spend by Store Region",
            labels={"STORE_REGION": "Store Region", "total_spend": "Total Spend"}
        )
        st.plotly_chart(fig_region, use_container_width=True)

        st.dataframe(region_sales, use_container_width=True)

        st.info(
            "Business interpretation: Regional sales differences help identify location-based shopping patterns."
        )

        st.markdown("---")

        st.subheader("5. Seasonal Spending Trends")

        fig_seasonal = px.bar(
            month_name_sales,
            x="month_name",
            y="total_spend",
            title="Total Spend by Month Across Two Years",
            labels={"month_name": "Month", "total_spend": "Total Spend"}
        )
        st.plotly_chart(fig_seasonal, use_container_width=True)

        st.dataframe(month_name_sales, use_container_width=True)

        st.info(
            "Business interpretation: Seasonal spending trends can guide inventory planning and promotional timing."
        )

        st.markdown("---")

        st.subheader("Dashboard Summary Insights")

        st.write(
            """
            Based on this dashboard, the retailer can monitor customer engagement through monthly spend and basket activity,
            identify the highest-performing departments and commodities, compare private versus national brand preferences,
            understand regional demand differences, and prepare for seasonal changes in customer spending.

            These insights support the project goal of making the customer’s life easier by improving product availability,
            personalizing promotions, and helping the retailer make more informed merchandising and engagement decisions.
            """
        )

    except Exception as e:
        st.error("Could not load retail dashboard.")
        st.exception(e)


# ---------------------------------------------------------
# Data Loading Web App Page
# ---------------------------------------------------------
elif page == "Data Loading Web App":
    st.title("Data Loading Web App")

    st.write(
        "Upload the latest Households, Products, and Transactions CSV files. "
        "The app will clean the files, recreate the Azure SQL tables, and load the updated data."
    )

    st.warning(
        "Important: Loading new data will replace the existing Households, Products, "
        "and Transactions tables in Azure SQL."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        households_file = st.file_uploader(
            "Upload Households CSV",
            type=["csv"],
            key="households_upload"
        )

    with col2:
        products_file = st.file_uploader(
            "Upload Products CSV",
            type=["csv"],
            key="products_upload"
        )

    with col3:
        transactions_file = st.file_uploader(
            "Upload Transactions CSV",
            type=["csv"],
            key="transactions_upload"
        )

    if households_file and products_file and transactions_file:
        st.success("All three files uploaded. Ready to validate and load.")

        if st.button("Validate Files"):
            try:
                households_file.seek(0)
                products_file.seek(0)
                transactions_file.seek(0)

                households_preview = clean_households_uploaded(households_file)
                products_preview = clean_products_uploaded(products_file)
                transactions_preview = clean_transactions_uploaded(transactions_file)

                st.subheader("Validation Summary")

                v1, v2, v3 = st.columns(3)
                v1.metric("Households Rows", f"{len(households_preview):,}")
                v2.metric("Products Rows", f"{len(products_preview):,}")
                v3.metric("Transactions Rows", f"{len(transactions_preview):,}")

                if len(transactions_preview) >= 10000:
                    st.success("Transaction requirement satisfied: 10K+ records available.")
                else:
                    st.error("Transactions file has fewer than 10K records.")

                st.subheader("Households Preview")
                st.dataframe(households_preview.head(10), use_container_width=True)

                st.subheader("Products Preview")
                st.dataframe(products_preview.head(10), use_container_width=True)

                st.subheader("Transactions Preview")
                st.dataframe(transactions_preview.head(10), use_container_width=True)

            except Exception as e:
                st.error("File validation failed.")
                st.exception(e)

        st.markdown("---")

        confirm_reload = st.checkbox(
            "I understand this will replace the current Azure SQL tables."
        )

        if confirm_reload:
            if st.button("Load Uploaded Data to Azure SQL"):
                try:
                    households_file.seek(0)
                    products_file.seek(0)
                    transactions_file.seek(0)

                    with st.spinner("Cleaning uploaded files..."):
                        households_clean = clean_households_uploaded(households_file)
                        products_clean = clean_products_uploaded(products_file)
                        transactions_clean = clean_transactions_uploaded(transactions_file)

                    with st.spinner("Loading data into Azure SQL. This may take a few minutes..."):
                        load_uploaded_data_to_sql(
                            households_clean,
                            products_clean,
                            transactions_clean
                        )

                    st.success("Uploaded data successfully loaded into Azure SQL.")

                    st.subheader("New Row Counts")

                    counts_query = """
                        SELECT 'Households' AS table_name, COUNT(*) AS row_count FROM dbo.Households
                        UNION ALL
                        SELECT 'Products' AS table_name, COUNT(*) AS row_count FROM dbo.Products
                        UNION ALL
                        SELECT 'Transactions' AS table_name, COUNT(*) AS row_count FROM dbo.Transactions;
                    """

                    counts_df = run_query(counts_query)
                    st.dataframe(counts_df, use_container_width=True)

                    st.info(
                        "Next step: Go to the Search Household Data page and search for HSHD_NUM = 10 "
                        "to confirm the updated data is working."
                    )

                except Exception as e:
                    st.error("Data load failed.")
                    st.exception(e)

    else:
        st.info("Please upload all three files to continue.")


# ---------------------------------------------------------
# ML Placeholder Page
# ---------------------------------------------------------
elif page == "ML Placeholder":
    st.title("Machine Learning Analysis")

    st.info("This page will be completed in Phase 5.")

    st.write(
        "Planned ML sections: CLV prediction, basket analysis, and churn-risk analysis."
    )