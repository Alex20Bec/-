import pandas as pd

main_df = pd.read_csv("Final_main.csv")
imu_df  = pd.read_csv("Final_imu.csv")

print("Main rows:", len(main_df))
print("IMU rows :", len(imu_df))

print("Same length:", len(main_df) == len(imu_df))
df = pd.read_csv("Final_main.csv", low_memory=False)

# 1) Δες τι τιμές έχουν τα fields που μας νοιάζουν (για να καταλάβουμε ποιο είναι το "Question")
for col in ["CollectionPhase", "StimType", "SourceStimuliName"]:
    if col in df.columns:
        print(f"\n===== UNIQUE VALUES: {col} =====")
        print(df[col].dropna().astype(str).value_counts().head(30))

# 2) Δες αρχή/τέλος (time + phase + stimulus name)
cols_to_show = [c for c in ["time_sec", "TIME", "CollectionPhase", "StimType", "SourceStimuliName"] if c in df.columns]

print("\n===== START (first 25) =====")
print(df[cols_to_show].head(25))

print("\n===== END (last 25) =====")
print(df[cols_to_show].tail(25))

# 3) Bonus: πότε αλλάζει "φάση/ερώτηση" μέσα στον χρόνο (αν θες 100% confirmation)
key = "SourceStimuliName" if "SourceStimuliName" in df.columns else ("CollectionPhase" if "CollectionPhase" in df.columns else None)

if key and "time_sec" in df.columns:
    df2 = df.sort_values("time_sec").copy()
    change = df2[key].astype(str).ne(df2[key].astype(str).shift(1))
    changes = df2.loc[change, ["time_sec", key]].head(50)
    print(f"\n===== FIRST CHANGES of {key} (time_sec -> label) =====")
    print(changes)
    df = pd.read_csv("Final_main.csv", low_memory=False)

    q = (df[df["SourceStimuliName"].str.contains("ΕΡΩΤΗΣΗ", na=False)]
     .groupby("SourceStimuliName")["time_sec"]
     .agg(start="min", end="max", n="count"))
    q["duration_sec"] = q["end"] - q["start"]
    print(q.sort_values("start"))