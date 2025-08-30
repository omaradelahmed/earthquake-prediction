import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(data_path):
    df = pd.read_csv(data_path)
    # Combine Date + Time into Timestamp
    import datetime
    timestamps = []
    for _, row in df.iterrows():
        try:
            d, t = row['Date'], row['Time']
            full_date_string = d + ' ' + t
            ts = datetime.datetime.strptime(full_date_string, "%Y-%m-%d %H:%M:%S").timestamp()
            timestamps.append(ts)
        except Exception:
            timestamps.append(None)
    df['Timestamp'] = timestamps
    df = df.dropna(subset=['Timestamp'])
    df = df.drop(['Date','Time'], axis=1)

    X = df[['Latitude', 'Longitude', 'Timestamp']].values
    y = df[['Depth', 'Magnitude']].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler
