"""Build the model dataset (1951-2026) from the raw NOAA and IMD files in raw/.

Every value comes from a downloaded source file. Nothing is estimated, typed in by hand,
or calculated from rainfall. All inputs are ocean/atmosphere readings available by the
end of May, before the June-September monsoon rainfall is known.
"""
import os
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "raw")
LPA_MM = 868.6  # IMD long period average (1971-2020) for June-September, all-India
SIK_NORMAL_MM = 678.4  # IMD normal (1971-2020) for South Interior Karnataka, June-September
SIK_DEFICIT_LINE = 80.0  # IMD subdivision categories: 20% or more below normal = deficient

FEATURES = [
    "ONI_MAM", "Nino34_May", "Nino34_MAM_Mean", "Nino34_Feb_May_Tr",
    "DMI_May", "DMI_MAM_Mean", "DMI_Feb_May_Tr",
    "SOI_May", "SOI_MAM_Mean", "SOI_Feb_May_Tr",
]


def imd_category(pct):
    """IMD's five rainfall categories for the all-India June-September total."""
    if pct < 90:
        return "Deficient"
    if pct < 96:
        return "Below normal"
    if pct <= 104:
        return "Normal"
    if pct <= 110:
        return "Above normal"
    return "Excess"


def build():
    nino = pd.read_csv(f"{RAW}/nino34_psl_ersstv6.csv").add_prefix("Nino34_").rename(columns={"Nino34_Year": "Year"})
    dmi = pd.read_csv(f"{RAW}/dmi_psl_hadisst.csv").add_prefix("DMI_").rename(columns={"DMI_Year": "Year"})
    soi = pd.read_csv(f"{RAW}/soi_cpc.csv").add_prefix("SOI_").rename(columns={"SOI_Year": "Year"})
    oni = pd.read_csv(f"{RAW}/oni_cpc.csv").add_prefix("ONI_").rename(columns={"ONI_Year": "Year"})
    rain = pd.read_csv(f"{RAW}/imd_india_jjas_departure.csv")

    df = nino.merge(dmi, on="Year").merge(soi, on="Year").merge(oni, on="Year").merge(
        rain[["Year", "JJAS"]].rename(columns={"JJAS": "India_Dep_Pct"}), on="Year")

    # End-of-May predictors (latest ONI season available at end of May is MAM)
    for p in ("Nino34", "DMI", "SOI"):
        df[f"{p}_MAM_Mean"] = df[[f"{p}_Mar", f"{p}_Apr", f"{p}_May"]].mean(axis=1)
        df[f"{p}_Feb_May_Tr"] = df[f"{p}_May"] - df[f"{p}_Feb"]

    # Targets
    df["India_Rain_Pct"] = (100.0 + df["India_Dep_Pct"]).round(1)
    df["India_Rain_mm"] = (df["India_Rain_Pct"] / 100.0 * LPA_MM).round(1)
    df["India_Category"] = df["India_Rain_Pct"].apply(imd_category)
    df["India_Deficient"] = (df["India_Rain_Pct"] < 90).astype(int)

    # South Interior Karnataka June-September rainfall (IMD subdivision series)
    old_path, new_path = f"{RAW}/imd_sik_1951_2017.csv", f"{RAW}/imd_sik_recent.csv"
    if os.path.exists(old_path) and os.path.exists(new_path):
        # The two IMD sources use different station networks: the data.gov.in series averages ~726 mm in
        # 1971-2017, IMD's current normal is 678.4 mm. Each year is expressed as % of its OWN source's normal,
        # exactly like IMD's published departures, so the two parts are comparable.
        old = pd.read_csv(old_path)[["Year", "SIK_Rain_mm"]]
        old_normal = old.loc[old.Year.between(1971, 2017), "SIK_Rain_mm"].mean()
        old = old.assign(SIK_Source="data.gov.in (IMD, 1901-2017 file)", SIK_Normal_mm=round(old_normal, 1))
        new = pd.read_csv(new_path)[["Year", "SIK_Rain_mm"]].assign(SIK_Source="IMD season report", SIK_Normal_mm=SIK_NORMAL_MM)
        sik = pd.concat([old, new]).drop_duplicates("Year", keep="last")
        df = df.merge(sik, on="Year", how="left")
        df["SIK_Rain_Pct"] = (100 * df["SIK_Rain_mm"] / df["SIK_Normal_mm"]).round(1)
        df["SIK_Deficient"] = (df["SIK_Rain_Pct"] < SIK_DEFICIT_LINE).astype(int)

    # Labels for filtering and colouring only - never used as model inputs.
    # El Nino / La Nina during the monsoon itself uses July-September ONI, known only after the season.
    mon = pd.read_csv(f"{RAW}/oni_cpc_monsoon_season.csv")
    df = df.merge(mon[["Year", "JAS"]].rename(columns={"JAS": "ONI_JAS"}), on="Year")
    df["ENSO_During_Monsoon"] = pd.cut(df["ONI_JAS"], [-9, -0.5, 0.5, 9], labels=["La Niña", "Neutral", "El Niño"], right=False).astype(str)
    df["IOD_Phase_May"] = pd.cut(df["DMI_May"], [-9, -0.4, 0.4, 9], labels=["Negative", "Neutral", "Positive"], right=False).astype(str)
    return df


if __name__ == "__main__":
    d = build()
    os.makedirs("data", exist_ok=True)
    d.to_csv("data/monsoon_dataset_1951_2026.csv", index=False)
    print(d.shape)
    print(d[["Year"] + FEATURES[:5] + ["India_Rain_Pct", "India_Category"]].tail(6).to_string(index=False))
    print(d.India_Category.value_counts().to_dict(), "deficient:", d.India_Deficient.sum())
