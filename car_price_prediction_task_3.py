# TASK 3: Car Price Prediction with Machine Learning
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# 1. LOAD AND CLEAN
df = pd.read_csv("car_data.csv")
print("Shape:", df.shape, "| Missing:", df.isna().sum().sum(), "| Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
df["Car_Name"] = df.Car_Name.str.strip()

# 2. FEATURE ENGINEERING
cars = {"Maruti": ["ritz","sx4","ciaz","wagon r","swift","vitara brezza","s cross","alto 800",
                   "ertiga","dzire","alto k10","ignis","800","baleno","omni"],
        "Toyota": ["fortuner","innova","corolla altis","etios cross","etios g","etios liva",
                   "corolla","etios gd","camry","land cruiser"],
        "Hyundai": ["i20","grand i10","i10","eon","xcent","elantra","creta","verna"],
        "Honda": ["city","brio","amaze","jazz"]}
car_brand = {model: brand for brand, models in cars.items() for model in models}

def brand(name):
    if name in car_brand: return car_brand[name]
    if name.startswith("Royal Enfield"): return "Royal Enfield"
    if name.startswith("Activa"): return "Honda"
    return name.split()[0]

df["Brand"] = df.Car_Name.apply(brand)               # stands in for brand goodwill
df["Vehicle_Type"] = np.where(df.Car_Name.isin(car_brand), "Car", "Bike")
df["Age"] = df.Year.max() - df.Year
df["Km_per_Year"] = df.Driven_kms / (df.Age + 1)
print(df.Vehicle_Type.value_counts())

num = ["Present_Price", "Driven_kms", "Age", "Km_per_Year", "Owner"]
cat = ["Brand", "Vehicle_Type", "Fuel_Type", "Selling_type", "Transmission"]
X, y = df[num + cat], df["Selling_Price"]

# 3. SPLIT AND PREPROCESS
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
prep = ColumnTransformer([("num", StandardScaler(), num),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

# 4. COMPARE MODELS (cross-validation on training data only)
# Target = fraction of showroom price retained (Selling / Present).
# Predicting this handles depreciation of old, expensive cars better than predicting price directly.
models = {"Linear Regression": LinearRegression(), "Ridge": Ridge(),
          "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
          "Gradient Boosting": GradientBoostingRegressor(random_state=42)}

def fit_predict(m, X_tr, y_tr, X_new):
    pipe = Pipeline([("prep", prep), ("model", m)]).fit(X_tr, y_tr / X_tr.Present_Price)
    return pipe, pipe.predict(X_new) * X_new.Present_Price.values

cv = KFold(5, shuffle=True, random_state=42)
scores = {}
for name, m in models.items():
    s = [r2_score(y_train.iloc[v], fit_predict(m, X_train.iloc[t], y_train.iloc[t], X_train.iloc[v])[1])
         for t, v in cv.split(X_train)]
    scores[name] = np.mean(s); print(f"{name}: CV R2 = {np.mean(s):.3f} (+/- {np.std(s):.3f})")

# 5. TRAIN BEST MODEL AND EVALUATE
best = max(scores, key=scores.get)
model, pred = fit_predict(models[best], X_train, y_train, X_test)
print(f"\nBest: {best}\nTest R2  : {r2_score(y_test, pred):.3f}")
print(f"MAE      : {mean_absolute_error(y_test, pred):.2f} lakh")
print(f"RMSE     : {root_mean_squared_error(y_test, pred):.2f} lakh")

# 6. PLOTS
plt.figure(figsize=(7, 6)); plt.scatter(y_test, pred, alpha=.7)
top = max(y_test.max(), pred.max()); plt.plot([0, top], [0, top], "r--", label="Perfect prediction")
plt.xlabel("Actual price (lakh)"); plt.ylabel("Predicted price (lakh)"); plt.legend()
plt.title(f"Actual vs predicted - {best}"); plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=150); plt.close()

est = model.named_steps["model"]
names = model.named_steps["prep"].get_feature_names_out()
imp = pd.Series(getattr(est, "feature_importances_", getattr(est, "coef_", None)), index=names)
imp = imp.abs().sort_values().tail(8); imp.index = imp.index.str.split("__").str[1]
print("\nTop features:\n", imp[::-1].round(3))
imp.plot.barh(figsize=(8, 5)); plt.title("What affects the retained share of price most"); plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150); plt.close()

# 7. EXAMPLE PREDICTION
ex = pd.DataFrame([{"Present_Price": 8.0, "Driven_kms": 30000, "Age": 3, "Km_per_Year": 7500, "Owner": 0,
                    "Brand": "Maruti", "Vehicle_Type": "Car", "Fuel_Type": "Petrol",
                    "Selling_type": "Dealer", "Transmission": "Manual"}])
print(f"\nExample: predicted price = {model.predict(ex)[0] * ex.Present_Price[0]:.2f} lakh")
