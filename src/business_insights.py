from pathlib import Path
import pandas as pd

# Locate the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate generated sales reports
OUTPUT_DIR = PROJECT_DIR / "outputs"

SUMMARY_FILE = OUTPUT_DIR / "product_summary.csv"
DAILY_FILE = OUTPUT_DIR / "daily_revenue.csv"
RECOMMENDATION_FILE = OUTPUT_DIR / "recommendations.csv"


def generate_insights():

    # Check whether required files exist
    if not SUMMARY_FILE.exists() or not DAILY_FILE.exists():
        raise FileNotFoundError(
            "Sales reports not found. "
            "Run sales_analytics.py first."
        )

    # Read generated reports
    df = pd.read_csv(SUMMARY_FILE)
    daily_df = pd.read_csv(DAILY_FILE)

    recommendations = []

    # Find highest revenue product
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

    # Find lowest revenue product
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

    # Find most sold product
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

    # Find least sold product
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

    # Compare first and last recorded daily revenue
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

    # Convert recommendations into DataFrame
    insights_df = pd.DataFrame(recommendations)

    # Save recommendations
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    insights_df.to_csv(
        RECOMMENDATION_FILE,
        index=False
    )

    # Display recommendations
    print("\n===== VISIONMIND AI DECISION ENGINE =====")

    for i, row in insights_df.iterrows():

        print(f"\n{i + 1}. {row['issue']}")
        print(f"   Evidence: {row['evidence']}")
        print(f"   Action: {row['action']}")
        print(f"   Priority: {row['priority']}")

    print("\nRecommendations saved successfully.")
    print(f"File: {RECOMMENDATION_FILE}")

    print(
        "\nNote: Recommendations are currently "
        "based on sales data only."
    )

    return insights_df


if __name__ == "__main__":
    generate_insights()