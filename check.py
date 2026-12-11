import os

print("Files in your folder:")
for f in os.listdir('.'):
    print(f"  {f}")

print("\nChecking libraries:")
try:
    import pandas, sklearn, nltk, scipy, matplotlib, numpy
    print("  All OK")
except ImportError as e:
    print(f"  Missing: {e}")