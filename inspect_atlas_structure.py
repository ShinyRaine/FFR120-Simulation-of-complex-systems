import pandas as pd

try:
    df = pd.read_excel('data/bna_atlas.xlsx')
    # Print first few rows to see structure
    print("First 10 rows:")
    print(df.head(10))
    
    # Print columns
    print("\nColumns:", df.columns.tolist())
    
    # Try to extract labels from row 3 onwards (as per data.py)
    print("\nExtracted Labels (first 20):")
    labels = df.iloc[3:, 0].astype(str).tolist()
    for i, label in enumerate(labels[:20]):
        print(f"{i}: {label}")
        
except Exception as e:
    print(f"Error: {e}")
