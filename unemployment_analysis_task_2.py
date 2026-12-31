# TASK 2: Unemployment Analysis with Python
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 1. LOAD AND CLEAN
def load(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    df = df.dropna(how="all")                       # remove blank rows
    df = df.rename(columns={"Estimated Unemployment Rate (%)": "Rate",
                            "Estimated Employed": "Employed",
                            "Estimated Labour Participation Rate (%)": "LPR",
                            "Region.1": "Zone"})
    df["Date"] = pd.to_datetime(df["Date"].str.strip(), format="%d-%m-%Y")
    df["Date"] = df.Date.dt.to_period("M").dt.to_timestamp()   # month start, for clear axes
    # Estimated number of unemployed people, needed for a population-weighted rate
    df["Unemployed"] = df["Employed"] * df["Rate"] / (100 - df["Rate"])
    return df

a = load("Unemployment_in_India.csv")                # May 2019 - Jun 2020, rural/urban
b = load("Unemployment_Rate_upto_11_2020.csv")       # Jan 2020 - Oct 2020, zones

# 2. EXPLORE
for name, d in [("File 1", a), ("File 2", b)]:
    print(f"\n{name}: {d.shape[0]} rows, {d.Region.nunique()} regions, "
          f"{d.Date.min():%b %Y} to {d.Date.max():%b %Y}")
    print("Missing values:", int(d.isna().sum().sum()), "| Duplicates:", int(d.duplicated().sum()))
    print(d["Rate"].describe().round(2))
print("\nZero-rate rows in File 1 (check these):", int((a.Rate == 0).sum()))

def weighted(d, by):
    g = d.groupby(by)[["Unemployed", "Employed"]].sum()
    return 100 * g.Unemployed / (g.Unemployed + g.Employed)

def period(date):
    if date <= pd.Timestamp("2020-02-01"): return "1. Pre-Covid"
    if date == pd.Timestamp("2020-03-01"): return "2. March 2020"
    if date <= pd.Timestamp("2020-05-01"): return "3. Lockdown (Apr-May)"
    return "4. Recovery (Jun onwards)"
a["Period"] = a.Date.apply(period); b["Period"] = b.Date.apply(period)

def chart(name, title, ylabel="Unemployment rate (%)"):
    plt.title(title, weight="bold"); plt.ylabel(ylabel); plt.xlabel("")
    plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(name, dpi=150); plt.close()

# 3. NATIONAL TREND (File 1 up to Jun 2020, File 2 for 2020)
t1, t2 = weighted(a, "Date"), weighted(b, "Date")
print("\nNational rate, File 1:\n", t1.round(1)); print("\nNational rate, File 2:\n", t2.round(1))
plt.figure(figsize=(10, 5))
plt.plot(t1.index, t1, "o-", label="File 1")
plt.plot(t2.index, t2, "s--", label="File 2")
plt.axvline(pd.Timestamp("2020-03-25"), color="red", ls=":", label="Lockdown begins")
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b %y")); plt.legend()
chart("1_national_trend.png", "India: unemployment rate over time")

# 4. RURAL vs URBAN
ru = weighted(a, ["Date", "Area"]).unstack()
ru.plot(figsize=(10, 5), marker="o")
chart("2_rural_vs_urban.png", "Rural vs urban unemployment")
ru_p = weighted(a, ["Period", "Area"]).unstack()
print("\nRural vs urban:\n", ru_p.round(1))

# 5. COVID IMPACT BY STATE
s = weighted(a, ["Region", "Period"]).unstack()
s["Rise"] = s["3. Lockdown (Apr-May)"] - s["1. Pre-Covid"]
s = s.dropna(subset=["Rise"]).sort_values("Rise")
print("\nState impact:\n", s.round(1))
s["Rise"].plot.barh(figsize=(10, 9), color=["#2a9d8f" if v < 0 else "#e76f51" for v in s.Rise])
chart("3_covid_impact_by_state.png", "Change in rate: pre-Covid to lockdown (percentage points)", "")

# 6. ZONES (File 2)
z = weighted(b, ["Date", "Zone"]).unstack()
z.plot(figsize=(10, 5), marker="o")
chart("4_zones_2020.png", "Unemployment by zone, 2020")
print("\nZones by period:\n", weighted(b, ["Zone", "Period"]).unstack().round(1))

# 7. JOBS AND PARTICIPATION
m = a.groupby("Date").agg(Employed=("Employed", "sum"), LPR=("LPR", "mean"))
print("\nEmployed (millions) and labour participation:\n",
      m.assign(Employed=(m.Employed / 1e6).round(1), LPR=m.LPR.round(1)))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].plot(m.index, m.Employed / 1e6, "o-"); ax[0].set_title("People employed (millions)", weight="bold")
ax[1].plot(m.index, m.LPR, "o-", color="#e76f51"); ax[1].set_title("Average labour participation rate (%)", weight="bold")
plt.tight_layout(); plt.savefig("5_jobs_and_participation.png", dpi=150); plt.close()
