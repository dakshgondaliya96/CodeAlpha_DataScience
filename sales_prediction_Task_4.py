# TASK 4: Sales Prediction using Python
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# 1. LOAD AND CLEAN
df = pd.read_csv("Advertising.csv", index_col=0)
print("Shape:", df.shape, "| Missing:", df.isna().sum().sum(), "| Duplicates:", df.duplicated().sum())
print(df.describe().round(1))
print("\nCorrelation with Sales:\n", df.corr()["Sales"].round(2))

# 2. TRANSFORMATION
df["TV_x_Radio"] = df.TV * df.Radio            # do TV and Radio work better together?
df["Sqrt_TV"] = np.sqrt(df.TV)                 # diminishing returns on TV

# 3. SPLIT, THEN SELECT FEATURES AND MODEL (training data only)
train, test = train_test_split(df, test_size=0.2, random_state=42)
cv = KFold(10, shuffle=True, random_state=42)
options = {
 "Linear: TV, Radio, Newspaper": (LinearRegression(), ["TV","Radio","Newspaper"]),
 "Linear: TV, Radio":            (LinearRegression(), ["TV","Radio"]),
 "Linear + interaction":         (LinearRegression(), ["TV","Radio","TV_x_Radio"]),
 "Linear + interaction + sqrt":  (LinearRegression(), ["TV","Sqrt_TV","Radio","TV_x_Radio"]),
 "Random Forest":                (RandomForestRegressor(n_estimators=300, random_state=42), ["TV","Radio","Newspaper"]),
 "Gradient Boosting":            (GradientBoostingRegressor(random_state=42), ["TV","Radio","Newspaper"])}
rmse = {}
for name, (m, f) in options.items():
    rmse[name] = -cross_val_score(m, train[f], train.Sales, cv=cv, scoring="neg_root_mean_squared_error").mean()
    print(f"{name:32s} CV RMSE = {rmse[name]:.3f}")

# 4. EVALUATE BEST ON UNSEEN DATA
best = min(rmse, key=rmse.get); model, feats = options[best]
model.fit(train[feats], train.Sales); pred = model.predict(test[feats])
print(f"\nBest: {best}\nTest R2 : {r2_score(test.Sales, pred):.3f}")
print(f"MAE     : {mean_absolute_error(test.Sales, pred):.2f}")
print(f"RMSE    : {root_mean_squared_error(test.Sales, pred):.2f}")

# 5. IMPACT OF ADVERTISING CHANGES (what-if)
def predict(tv, radio, news):
    x = pd.DataFrame({"TV":[tv], "Radio":[radio], "Newspaper":[news],
                      "TV_x_Radio":[tv*radio], "Sqrt_TV":[np.sqrt(tv)]})
    return model.predict(x[feats])[0]
avg = df[["TV","Radio","Newspaper"]].mean().values
base = predict(*avg)
print(f"\nAverage budget {avg.round(1)} -> predicted sales {base:.2f}")
for i, ch in enumerate(["TV","Radio","Newspaper"]):
    new = avg.copy(); new[i] += 10
    print(f"+10 on {ch:9s}: {predict(*new) - base:+.2f} sales")
total = avg[0] + avg[1]
shares = np.linspace(0, 1, 101)
allowed = [(s, predict(total*(1-s), total*s, avg[2])) for s in shares
           if total*s <= df.Radio.max() and total*(1-s) <= df.TV.max()]
s_best, y_best = max(allowed, key=lambda t: t[1])
print(f"Same TV+Radio budget ({total:.1f}): best Radio share {s_best:.0%} -> sales {y_best:.2f}")
print("Note: the search stops at the largest Radio spend seen in the data.")

# 6. PLOTS
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a, ch in zip(ax, ["TV","Radio","Newspaper"]):
    a.scatter(df[ch], df.Sales, alpha=.6); a.set_xlabel(f"{ch} spend")
ax[0].set_ylabel("Sales"); fig.suptitle("Sales vs advertising spend"); fig.tight_layout()
fig.savefig("1_spend_vs_sales.png", dpi=150)
plt.figure(figsize=(6, 6)); plt.scatter(test.Sales, pred)
lim = [0, df.Sales.max()+2]; plt.plot(lim, lim, "r--")
plt.xlabel("Actual sales"); plt.ylabel("Predicted sales"); plt.title("Test set: actual vs predicted")
plt.tight_layout(); plt.savefig("2_actual_vs_predicted.png", dpi=150)
plt.figure(figsize=(8, 5)); xs, ys = zip(*allowed)
plt.plot(np.array(xs)*100, ys); plt.axvline(s_best*100, color="r", ls="--")
plt.xlabel("Radio share of TV + Radio budget (%)"); plt.ylabel("Predicted sales")
plt.title("How the budget split changes sales"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("3_budget_split.png", dpi=150)
