"""End-to-end test of preprocessing.clean against intentionally dirty data."""
from io import StringIO
import pandas as pd

from preprocessing import clean


# Synthesized to exercise every cleaning step.
DIRTY_CSV = """title,price,rating,availability,num_reviews,category,upc,description,url
A Light in the Attic,51.77,3,22,0,Poetry,a897fe39b1053632,A classic.,https://x/a
  Tipping the Velvet  ,53.74,1,20,5,Historical Fiction,90fa61229261140a,,https://x/b
Soumission,£50.10,1,20,0,Fiction,6957f44c3847a760,,https://x/c
Sharp Objects,47.82,4,,0,Mystery,e00eb4fd7b871a48,A thriller,https://x/d
Sapiens,54.23,5,15,200,History,4165285e1663650f,Big history,https://x/e
A Light in the Attic,51.77,3,22,0,Poetry,a897fe39b1053632,A classic.,https://x/a
,99.00,2,5,1,Misc,ffffffffffffffff,No title,https://x/f
Free Sample,0,3,5,0,Misc,1111111111111111,Zero priced,https://x/g
Negative,-5,3,5,0,Misc,2222222222222222,Negative priced,https://x/h
Quiet,29.99,,12,3,,3333333333333333,No rating no category,https://x/i
"""


def test_full_pipeline():
    raw = pd.read_csv(StringIO(DIRTY_CSV))
    print(f"Input: {len(raw)} rows")
    out = clean(raw)
    print(f"Output: {len(out)} rows\n")
    print(out.to_string(index=False))
    print()

    # 10 input rows, expect:
    #   - 1 dropped duplicate (A Light in the Attic appears twice with same UPC)
    #   - 1 dropped (no title)
    #   - 1 dropped (zero price)
    #   - 1 dropped (negative price)
    # => 6 rows out
    assert len(out) == 6, f"expected 6 rows, got {len(out)}"

    # Price column should be numeric and the £-prefixed value is parsed.
    assert pd.api.types.is_numeric_dtype(out["price"])
    soumission = out[out["title"] == "Soumission"].iloc[0]
    assert soumission["price"] == 50.10, soumission["price"]

    # Whitespace stripped from title.
    assert "Tipping the Velvet" in out["title"].values
    assert "  Tipping the Velvet  " not in out["title"].values

    # Missing availability -> 0; missing num_reviews already 0.
    sharp = out[out["title"] == "Sharp Objects"].iloc[0]
    assert sharp["availability"] == 0, sharp["availability"]

    # Empty description -> "" (not NaN).
    assert (out["description"].notna()).all()
    tipping = out[out["title"] == "Tipping the Velvet"].iloc[0]
    assert tipping["description"] == "", repr(tipping["description"])

    # Category fillna -> "Unknown".
    quiet = out[out["title"] == "Quiet"].iloc[0]
    assert quiet["category"] == "Unknown", quiet["category"]

    # rating_norm scales 1-5 -> 0-1; NaN rating stays NaN.
    sapiens = out[out["title"] == "Sapiens"].iloc[0]
    assert sapiens["rating_norm"] == 1.0, sapiens["rating_norm"]
    a_light = out[out["title"] == "A Light in the Attic"].iloc[0]
    assert abs(a_light["rating_norm"] - 0.5) < 1e-9, a_light["rating_norm"]
    assert pd.isna(quiet["rating_norm"]), quiet["rating_norm"]

    # No duplicates by UPC.
    assert out["upc"].is_unique, "UPC duplicates remain"

    print("All assertions passed.")


def test_discount_column_passthrough():
    """Verify clean_discount handles a real-e-commerce-style discount column."""
    csv = """title,price,rating,url,discount
A,10,3,https://x/a,20%
B,20,4,https://x/b,0.15
C,30,5,https://x/c,50
D,40,2,https://x/d,
"""
    raw = pd.read_csv(StringIO(csv))
    out = clean(raw)
    print(out[["title", "discount"]].to_string(index=False))
    # 20% -> 0.20, 0.15 -> 0.15, 50 (>1, no %) -> 0.50, blank -> NaN
    assert abs(out.loc[out.title == "A", "discount"].iloc[0] - 0.20) < 1e-9
    assert abs(out.loc[out.title == "B", "discount"].iloc[0] - 0.15) < 1e-9
    assert abs(out.loc[out.title == "C", "discount"].iloc[0] - 0.50) < 1e-9
    assert pd.isna(out.loc[out.title == "D", "discount"].iloc[0])
    print("Discount-column normalization works.")


if __name__ == "__main__":
    print("=== test_full_pipeline ===")
    test_full_pipeline()
    print("\n=== test_discount_column_passthrough ===")
    test_discount_column_passthrough()
    print("\nAll tests passed.")
