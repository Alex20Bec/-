# build_two_merged_csvs.py
# Python 3.9+
import pandas as pd
from pathlib import Path

# =========================
# 1) ΑΛΛΑΖΕΙΣ ΜΟΝΟ ΑΥΤΑ
# =========================
IMOTIONS_FILE   = r"006_270226M01.csv"
SENNS_MAIN_FILE = r"PARTICIPANT 1.csv"
SENNS_IMU_FILE  = r"IMU_READY_DATA_SET.csv"

OUT_IMOTIONS_MAIN = r"Final_main.csv"
OUT_IMOTIONS_IMU  = r"Final_imu.csv"

IMOTIONS_TIME_COL   = "Timestamp"
SENNS_MAIN_TIME_COL = "TIME"
SENNS_IMU_TIME_COL  = "TIME"

# Είναι σε λεπτά; (βάλε False αν είναι ήδη seconds)
IMOTIONS_TIME_IS_MINUTES   = False
SENNS_MAIN_TIME_IS_MINUTES = True
SENNS_IMU_TIME_IS_MINUTES  = True

# iMotions Timestamp σε ms
IMOTIONS_TIME_IS_MILLISECONDS = True

# IMU fallback (αν το TIME δεν γίνεται numeric)
IMU_FALLBACK_USE_SAMPLE_IF_BAD = True
IMU_SAMPLE_COL = "Sample"
IMU_FS_HZ = 32.0   # Bitbrain IMU συνήθως 32Hz

# Tolerances (σε seconds)
TOL_IMOTIONS_MAIN_SEC = 0.020  # 20ms
TOL_IMOTIONS_IMU_SEC  = 0.050  # 50ms

# =========================
# 2) HELPERS (μην τα πειράξεις)
# =========================
def read_imotions(path: str) -> pd.DataFrame:
    p = Path(path)

    # auto sep + enc tries
    for enc in ["utf-8-sig", "utf-8", "utf-16"]:
        try:
            df = pd.read_csv(p, comment="#", sep=None, engine="python", encoding=enc, encoding_errors="replace")
            df.columns = [str(c).strip() for c in df.columns]
            if len(df.columns) > 1:
                return df
        except Exception:
            pass

    for enc in ["utf-8-sig", "utf-8", "utf-16"]:
        for sep in [";", ",", "\t"]:
            try:
                df = pd.read_csv(p, comment="#", sep=sep, engine="python", encoding=enc, encoding_errors="replace")
                df.columns = [str(c).strip() for c in df.columns]
                if len(df.columns) > 1:
                    return df
            except Exception:
                continue

    # last resort
    df = pd.read_csv(p, comment="#", sep=",", engine="python", encoding="utf-8-sig", encoding_errors="replace")
    df.columns = [str(c).strip() for c in df.columns]
    return df

def read_csv(path: str) -> pd.DataFrame:
    # Διάβασε ως strings για να μην “χαλάει” το parsing με locales
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df

def _parse_time_series(series: pd.Series) -> pd.Series:
    """
    Επιστρέφει float series (seconds/minutes/raw numeric) όπου μπορεί.
    Κάνει:
    - strip
    - decimal comma -> dot
    - timedelta parsing για 00:00:xx.xxx
    - numeric parsing
    """
    s = series.astype(str).str.strip()

    # 1) decimal comma -> dot
    s_num = s.str.replace(",", ".", regex=False)

    # 2) try numeric
    t_num = pd.to_numeric(s_num, errors="coerce")

    # 3) try timedelta if numeric fails a lot
    if t_num.notna().mean() < 0.80:
        td = pd.to_timedelta(s, errors="coerce")
        if td.notna().mean() >= 0.80:
            return td.dt.total_seconds().astype(float)

    return t_num.astype(float)

def ensure_time_sec(
    df: pd.DataFrame,
    time_col: str,
    is_minutes: bool,
    who: str,
    is_milliseconds: bool = False,
    allow_sample_fallback: bool = False,
    sample_col: str = "Sample",
    fs_hz: float = 32.0
) -> pd.DataFrame:

    if time_col not in df.columns:
        raise ValueError(f"[{who}] Δεν βρήκα time column '{time_col}'. Columns: {list(df.columns)}")

    t = _parse_time_series(df[time_col])

    # Αν ΔΕΝ γίνεται numeric, και είμαστε στο IMU, κάνε fallback από Sample
    if t.notna().mean() < 0.80 and allow_sample_fallback:
        if sample_col in df.columns:
            sample = pd.to_numeric(df[sample_col].astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
            if sample.notna().mean() >= 0.80 and fs_hz > 0:
                # Sample -> seconds
                t = (sample.astype(float) / float(fs_hz))
                # εδώ το is_minutes ΔΕΝ πρέπει να εφαρμοστεί
                is_minutes = False
                is_milliseconds = False
                print(f"[WARN] {who}: TIME δεν έγινε numeric. Έκανα fallback: time_sec = {sample_col}/{fs_hz}Hz")
            else:
                # diagnostic sample
                bad = df[time_col].astype(str).head(10).tolist()
                raise ValueError(f"[{who}] Η στήλη '{time_col}' δεν γίνεται σωστά numeric. Δείγμα: {bad}")
        else:
            bad = df[time_col].astype(str).head(10).tolist()
            raise ValueError(f"[{who}] Η στήλη '{time_col}' δεν γίνεται σωστά numeric και δεν υπάρχει '{sample_col}' για fallback. Δείγμα: {bad}")

    # Αν ακόμα χάλια, σκάσε με δείγμα
    if t.notna().mean() < 0.80:
        bad = df[time_col].astype(str).head(12).tolist()
        raise ValueError(f"[{who}] Η στήλη '{time_col}' δεν γίνεται σωστά numeric (πολλά NaN). Δείγμα: {bad}")

    # minutes -> sec
    if is_minutes:
        t = t * 60.0

    # ms -> sec
    if is_milliseconds:
        t = t / 1000.0

    out = df.copy()
    out["time_sec"] = t
    out = out.dropna(subset=["time_sec"]).sort_values("time_sec")
    return out

def merge_by_time(left: pd.DataFrame, right: pd.DataFrame, tolerance_sec: float, suffix: str) -> pd.DataFrame:
    left = left.sort_values("time_sec")
    right = right.sort_values("time_sec")
    merged = pd.merge_asof(
        left,
        right,
        on="time_sec",
        direction="nearest",
        tolerance=tolerance_sec,
        suffixes=("", suffix),
    )
    return merged

def merge_stats(merged: pd.DataFrame, right_original: pd.DataFrame, label: str):
    right_cols = [c for c in right_original.columns if c not in ("time_sec",)]
    anchor = None
    for c in right_cols:
        if c in merged.columns:
            anchor = c
            break
    if anchor is None:
        print(f"[WARN] {label}: Δεν βρήκα anchor column για match ratio.")
        return
    total = len(merged)
    matched = merged[anchor].notna().sum()
    ratio = (matched / total) if total else 0.0
    print(f"{label}: matched {matched}/{total} ({ratio*100:.2f}%)")

# =========================
# 3) MAIN
# =========================
def main():
    im_raw = read_imotions(IMOTIONS_FILE)
    main_raw = read_csv(SENNS_MAIN_FILE)
    imu_raw  = read_csv(SENNS_IMU_FILE)

    print("\n=== Columns ===")
    print("iMotions:", list(im_raw.columns))
    print("Senns main:", list(main_raw.columns))
    print("Senns IMU :", list(imu_raw.columns))

    im = ensure_time_sec(
        im_raw, IMOTIONS_TIME_COL, IMOTIONS_TIME_IS_MINUTES, "iMotions",
        is_milliseconds=IMOTIONS_TIME_IS_MILLISECONDS
    )
    se_main = ensure_time_sec(
        main_raw, SENNS_MAIN_TIME_COL, SENNS_MAIN_TIME_IS_MINUTES, "Senns main"
    )
    se_imu = ensure_time_sec(
        imu_raw, SENNS_IMU_TIME_COL, SENNS_IMU_TIME_IS_MINUTES, "Senns IMU",
        allow_sample_fallback=IMU_FALLBACK_USE_SAMPLE_IF_BAD,
        sample_col=IMU_SAMPLE_COL,
        fs_hz=IMU_FS_HZ
    )

    print("\n=== Time ranges (sec) ===")
    print("iMotions:", float(im["time_sec"].min()), "->", float(im["time_sec"].max()), "rows:", len(im))
    print("Main   :", float(se_main["time_sec"].min()), "->", float(se_main["time_sec"].max()), "rows:", len(se_main))
    print("IMU    :", float(se_imu["time_sec"].min()), "->", float(se_imu["time_sec"].max()), "rows:", len(se_imu))

    merged_im_main = merge_by_time(im, se_main, TOL_IMOTIONS_MAIN_SEC, suffix="_senns")
    merge_stats(merged_im_main, se_main, "iMotions+Main")
    merged_im_main.to_csv(OUT_IMOTIONS_MAIN, index=False)
    print("[OK] Wrote:", OUT_IMOTIONS_MAIN)

    merged_im_imu = merge_by_time(im, se_imu, TOL_IMOTIONS_IMU_SEC, suffix="_imu")
    merge_stats(merged_im_imu, se_imu, "iMotions+IMU")
    merged_im_imu.to_csv(OUT_IMOTIONS_IMU, index=False)
    print("[OK] Wrote:", OUT_IMOTIONS_IMU)

    print("\nDone")

if __name__ == "__main__":
    main()