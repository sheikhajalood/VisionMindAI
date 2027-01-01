from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "raw"/ "inventory.csv")

df["status"] = "Sufficient"
df.loc[df["quantity"] < df["reorder_level"], "status"] = "Low Stock"

for row in df[df["status"] == "Low Stock"].itertuples():
    print(f"{row.product} stock is low. Current quantity: {row.quantity}. "
          f"Reorder level: {row.reorder_level}. "
          f"Recommended action: Restock {row.product.lower()}.")

output = ROOT / "outputs"
output.mkdir(exist_ok=True)
df.to_csv(output / "inventory_report.csv", index=False)
print(df.to_string(index=False))