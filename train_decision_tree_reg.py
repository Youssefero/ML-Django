import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import joblib

df = pd.read_csv("gold_selected_features2.csv")

df = df.dropna(subset=["gold close"])
df = df.fillna(df.mean(numeric_only=True))

X = df[
    [
        "nasdaq open",
        "nasdaq_high_low",
        "nasdaq close",
        "oil open",
        "oil_high_low",
        "oil close",
        "gold open",
        "gold_high_low",
    ]
]

y = df["gold close"]

model = DecisionTreeRegressor()
model.fit(X, y)

joblib.dump(model, "decision_tree_reg.pkl")

print("Modèle sauvegardé !")
