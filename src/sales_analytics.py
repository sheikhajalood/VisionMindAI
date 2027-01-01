from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Locate the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Input dataset and output folder
DATA_FILE = PROJECT_DIR / "data" / "raw" / "sales.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def analyze_sales():

    # 1. Check whether the dataset exists
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Sales dataset not found: {DATA_FILE}"
        )

    # 2. Read the sales dataset
    df = pd.read_csv(DATA_FILE)

    # 3. Validate required columns
    required_columns = [
        "date", "product", "quantity", "unit_price"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # 4. Check for empty values
    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values in sales dataset.")

    if df.empty:
        raise ValueError("Sales dataset is empty.")

    # 5. Convert and validate data types
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="raise")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="raise")

    if (df["quantity"] <= 0).any():
        raise ValueError("Quantity must be positive.")

    if (df["unit_price"] < 0).any():
        raise ValueError("Unit price cannot be negative.")

    # 6. Calculate revenue for each record
    df["revenue"] = df["quantity"] * df["unit_price"]

    # 7. Calculate overall sales metrics
    total_revenue = df["revenue"].sum()
    total_units = df["quantity"].sum()

    # 8. Product-wise sales analysis
    product_summary = (
        df.groupby("product")
        .agg(
            units_sold=("quantity", "sum"),
            revenue=("revenue", "sum")
        )
        .sort_values("revenue", ascending=False)
    )

    # 9. Daily revenue analysis
    daily_revenue = (
        df.groupby("date")["revenue"].sum().sort_index()
    )

    # 10. Identify highest-revenue product
    best_product = product_summary["revenue"].idxmax()

    # 11. Create consolidated sales report
    sales_report = pd.DataFrame({
        "total_revenue": [total_revenue],
        "total_units_sold": [total_units],
        "best_product_by_revenue": [best_product]
    })

    # 12. Create output folder
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 13. Save structured CSV reports
    sales_report.to_csv(
        OUTPUT_DIR / "sales_report.csv", index=False
    )

    product_summary.to_csv(
        OUTPUT_DIR / "product_summary.csv"
    )

    daily_revenue.to_csv(
        OUTPUT_DIR / "daily_revenue.csv"
    )

    # 14. Generate daily revenue chart
    daily_revenue.plot(
        kind="line",
        marker="o",
        title="Daily Retail Revenue"
    )

    plt.xlabel("Date")
    plt.ylabel("Revenue (Rs.)")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "daily_revenue.png")
    plt.close()

    # 15. Display results
    print("\n===== VISIONMIND AI SALES REPORT =====")
    print(f"Total revenue: Rs. {total_revenue:,.2f}")
    print(f"Total units sold: {total_units}")

    print("\nProduct-wise sales:")
    print(product_summary.to_string())

    print("\nDaily revenue:")
    print(daily_revenue.to_string())

    print(f"\nHighest-revenue product: {best_product}")
    print(f"\nReports saved in: {OUTPUT_DIR}")

    # 16. Return results for backend integration
    return sales_report, product_summary, daily_revenue


if __name__ == "__main__":
    analyze_sales()