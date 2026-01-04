import pandas as pd

data = {
    'location': ['Mumbai', 'Bangalore', 'Chennai', 'Hyderabad', 'Pune'],
    'rents': [10000, 20000, 30000, 40000, 50000],
    'area': [1200, 1500, 1100, 1300, 1400],
    'bedrooms': [2, 3, 2, 3, 2]
}

df = pd.DataFrame(data)
print(df, end=" ")
print(df.head(2))