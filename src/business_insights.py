from pathlib import Path
import pandas as pd

# Locate the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate generated reports
OUTPUT_DIR = PROJECT_DIR / "outputs"

SUMMARY_FILE = OUTPUT_DIR / "product_summary.csv"
DAILY_FILE = OUTPUT_DIR / "daily_revenue.csv"
INVENTORY_FILE = OUTPUT_DIR / "inventory_report.csv"
RECOMMENDATION_FILE = OUTPUT_DIR / "recommendations.csv"


def generate_insights():

    # Check whether required sales reports exist
    if not SUMMARY_FILE.exists() or not DAILY_FILE.exists():
        raise FileNotFoundError(
            "Sales reports not found. "
            "Run sales_analytics.py first."
        )

    # Read generated sales reports
    df = pd.read_csv(SUMMARY_FILE)
    daily_df = pd.read_csv(DAILY_FILE)

    recommendations = []

    # ----------------------------------
    # 1. Highest revenue product
    # ----------------------------------

    top = df.loc[df["revenue"].idxmax()]

    recommendations.append({
        "issue": "Highest revenue product",
        "evidence": (
            f"{top['product']} generated "
            f"Rs. {top['revenue']:,.2f}"
        ),
        "action": (
            "Review stock availability to support "
            "continued sales."
        ),
        "priority": "HIGH"
    })

    # ----------------------------------
    # 2. Lowest revenue product
    # ----------------------------------

    low = df.loc[df["revenue"].idxmin()]

    recommendations.append({
        "issue": "Lowest revenue product",
        "evidence": (
            f"{low['product']} generated "
            f"Rs. {low['revenue']:,.2f}"
        ),
        "action": (
            "Investigate pricing, demand and "
            "product visibility."
        ),
        "priority": "MEDIUM"
    })

    # ----------------------------------
    # 3. Most sold product
    # ----------------------------------

    popular = df.loc[df["units_sold"].idxmax()]

    recommendations.append({
        "issue": "Most sold product",
        "evidence": (
            f"{popular['product']} sold "
            f"{int(popular['units_sold'])} units."
        ),
        "action": (
            "Monitor stock levels to prevent "
            "potential shortages."
        ),
        "priority": "HIGH"
    })

    # ----------------------------------
    # 4. Least sold product
    # ----------------------------------

    least = df.loc[df["units_sold"].idxmin()]

    recommendations.append({
        "issue": "Least sold product",
        "evidence": (
            f"{least['product']} sold "
            f"{int(least['units_sold'])} units."
        ),
        "action": (
            "Review customer demand and consider "
            "a suitable promotional strategy."
        ),
        "priority": "MEDIUM"
    })

    # ----------------------------------
    # 5. Daily revenue comparison
    # ----------------------------------

    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.sort_values("date")

    if len(daily_df) >= 2:

        first_revenue = daily_df.iloc[0]["revenue"]
        last_revenue = daily_df.iloc[-1]["revenue"]

        if first_revenue > 0:

            change = (
                (last_revenue - first_revenue)
                / first_revenue
            ) * 100

            if change > 0:
                trend = "Revenue increased"
                action = (
                    "Investigate the factors behind "
                    "revenue growth."
                )

            elif change < 0:
                trend = "Revenue decreased"
                action = (
                    "Investigate the reasons for "
                    "the revenue decline."
                )

            else:
                trend = "Revenue remained unchanged"
                action = "Continue monitoring sales."

            recommendations.append({
                "issue": "Daily revenue comparison",
                "evidence": (
                    f"{trend} by {abs(change):.2f}% "
                    "between the first and last "
                    "recorded days."
                ),
                "action": action,
                "priority": "MEDIUM"
            })

    # ----------------------------------
    # 6. Inventory intelligence
    # ----------------------------------

    if INVENTORY_FILE.exists():

        inventory_df = pd.read_csv(INVENTORY_FILE)

        low_stock = inventory_df[
            inventory_df["status"] == "Low Stock"
        ]

        for _, item in low_stock.iterrows():

            product = str(item["product"]).strip()

            recommendations.append({
                "issue": "Low inventory stock",
                "evidence": (
                    f"{product} has only "
                    f"{item['quantity']} units remaining. "
                    f"Reorder level is "
                    f"{item['reorder_level']}."
                ),
                "action": (
                    f"Prioritize restocking {product}."
                ),
                "priority": "HIGH"
            })

            # ----------------------------------
            # 7. Sales + Inventory integration
            # ----------------------------------

            sales_match = df[
                df["product"].astype(str).str.strip().str.lower()
                == product.lower()
            ]

            if not sales_match.empty:

                revenue = sales_match.iloc[0]["revenue"]

                units_sold = sales_match.iloc[0]["units_sold"]

                recommendations.append({
                    "issue": "Sales and inventory alert",
                    "evidence": (
                        f"{product} generated "
                        f"Rs. {revenue:,.2f} in revenue "
                        f"and sold {int(units_sold)} units, "
                        f"but current stock is only "
                        f"{item['quantity']} units."
                    ),
                    "action": (
                        f"Prioritize restocking {product} "
                        "to reduce the risk of lost sales."
                    ),
                    "priority": "HIGH"
                })

    else:

        print(
            "\nInventory report not found. "
            "Run inventory_management.py first."
        )

    # ----------------------------------
    # 8. Convert recommendations to DataFrame
    # ----------------------------------

    insights_df = pd.DataFrame(recommendations)

    # ----------------------------------
    # 9. Save recommendations
    # ----------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    insights_df.to_csv(
        RECOMMENDATION_FILE,
        index=False
    )

    # ----------------------------------
    # 10. Display recommendations
    # ----------------------------------

    print("\n===== VISIONMIND AI DECISION ENGINE =====")

    for i, row in insights_df.iterrows():

        print(f"\n{i + 1}. {row['issue']}")
        print(f"   Evidence: {row['evidence']}")
        print(f"   Action: {row['action']}")
        print(f"   Priority: {row['priority']}")

    print("\nRecommendations saved successfully.")
    print(f"File: {RECOMMENDATION_FILE}")

    print(
        "\nNote: Recommendations are based on "
        "sales and available inventory data."
    )

    return insights_df


if __name__ == "__main__":
    generate_insights()