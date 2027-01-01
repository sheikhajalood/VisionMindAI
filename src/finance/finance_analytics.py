
import pandas as pd
import os

# Project folder paths
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


# Reusable Financial Analysis Function
def get_financial_summary():

    # 1. Read datasets
    expenses = pd.read_csv(
        os.path.join(DATA_DIR, "raw", "expenses.csv")
    )

    product_costs = pd.read_csv(
        os.path.join(DATA_DIR, "raw", "product_costs.csv")
    )

    # 2. Sample sales data (temporary)
    sales_data = {
        "Milk": 91,
        "Bread": 63,
        "Eggs": 130
    }

    total_revenue = 6290

    # 3. Calculate operating expenses
    total_expenses = expenses["amount"].sum()

    # 4. Calculate COGS
    total_cogs = 0

    for product, units_sold in sales_data.items():

        cost = product_costs.loc[
            product_costs["product"].str.lower() == product.lower(),
            "purchase_cost"
        ]

        if cost.empty:
            raise ValueError(f"Cost not found for {product}")

        total_cogs += units_sold * cost.iloc[0]

    # 5. Calculate gross profit
    gross_profit = total_revenue - total_cogs

    # 6. Calculate estimated net profit
    net_profit = gross_profit - total_expenses

    # 7. Calculate profit margin
    if total_revenue > 0:
        profit_margin = (net_profit / total_revenue) * 100
    else:
        profit_margin = 0

    # 8. Financial status
    if net_profit > 0:
        status = "Positive estimated profit"
    elif net_profit < 0:
        status = "Negative estimated profit"
    else:
        status = "Break-even"

    # 9. Return financial summary
    return {
        "total_revenue": float(total_revenue),
        "total_cogs": float(total_cogs),
        "gross_profit": float(gross_profit),
        "operating_expenses": float(total_expenses),
        "net_profit": float(net_profit),
        "profit_margin": round(float(profit_margin), 2),
        "financial_status": status
    }


# Main program
if __name__ == "__main__":

    summary = get_financial_summary()

    print("\n===== VISIONMIND AI =====")
    print("     FINANCIAL REPORT")
    print("=========================")

    print("Total Revenue: Rs.", summary["total_revenue"])
    print("Cost of Goods Sold: Rs.", summary["total_cogs"])
    print("Gross Profit: Rs.", summary["gross_profit"])
    print("Operating Expenses: Rs.", summary["operating_expenses"])
    print("Estimated Net Profit: Rs.", summary["net_profit"])
    print("Profit Margin:", summary["profit_margin"], "%")
    print("Financial Status:", summary["financial_status"])

    # Save financial report
    report = pd.DataFrame({
        "Metric": [
            "Total Revenue",
            "Cost of Goods Sold",
            "Gross Profit",
            "Operating Expenses",
            "Estimated Net Profit",
            "Profit Margin",
            "Financial Status"
        ],
        "Value": [
            summary["total_revenue"],
            summary["total_cogs"],
            summary["gross_profit"],
            summary["operating_expenses"],
            summary["net_profit"],
            summary["profit_margin"],
            summary["financial_status"]
        ]
    })

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    report.to_csv(
        os.path.join(OUTPUT_DIR, "finance_report.csv"),
        index=False
    )

    print("\nFinancial report saved successfully!")
