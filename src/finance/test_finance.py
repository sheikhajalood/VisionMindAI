from finance_analytics import get_financial_summary

# Get financial results
summary = get_financial_summary()

# Display results
print("Financial Summary from Another File")
print("-----------------------------------")

for key, value in summary.items():
    print(key, ":", value)