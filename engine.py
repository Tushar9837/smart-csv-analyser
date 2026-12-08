"""Data loading, cleaning and machine learning. No website code here."""
import csv
import io
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_WORDS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}
MAX_ML_ROWS = 20000


def read_csv(raw: bytes) -> pd.DataFrame:
    """Read a CSV with unknown encoding and separator."""
    if not raw.strip():
        raise ValueError("The file is empty.")
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    # Read everything as text so that codes such as 00123 are not damaged.
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError("The file has column names but no data rows.")
    return df


def is_id_name(name: str) -> bool:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name)).lower()
    words = re.split(r"[^a-z0-9]+", spaced)
    return bool({"id", "uuid", "code", "phone", "mobile", "pin", "pincode", "zip", "zipcode", "email"} & set(words))


def _to_number(s: pd.Series) -> pd.Series:
    t = s.str.replace(r"(₹|\$|€|£|,|\s|%|^Rs\.?)", "", regex=True)
    return pd.to_numeric(t, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _to_date(s: pd.Series):
    present = s.dropna()
    if present.empty or not present.str.contains(r"\d{1,4}[-/. ][A-Za-z0-9]{1,9}[-/. ]\d{1,4}", regex=True).mean() >= 0.9:
        return None, ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if present.str.match(r"^\d{4}-\d{2}-\d{2}").mean() >= 0.9:
            out = pd.to_datetime(s, format="ISO8601", errors="coerce", utc=True)
            note = "year-month-day"
        else:
            day = pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce", utc=True)
            month = pd.to_datetime(s, format="mixed", dayfirst=False, errors="coerce", utc=True)
            out, note = (day, "day first") if day.notna().sum() >= month.notna().sum() else (month, "month first")
    if out.notna().sum() < 0.9 * len(present):
        return None, ""
    return out.dt.tz_localize(None), note


def clean(raw: pd.DataFrame, drop_duplicates: bool = True):
    """Return (cleaned data with gaps kept, list of actions taken)."""
    df, log = raw.copy(), []
    names, seen = [], set()
    for i, c in enumerate(df.columns):
        base = str(c).strip() or f"column_{i + 1}"
        name, n = base, 2
        while name in seen:
            name, n = f"{base}_{n}", n + 1
        seen.add(name)
        names.append(name)
    df.columns = names

    for c in df.columns:
        s = df[c].astype(str).str.strip()
        df[c] = s.mask(s.str.lower().isin(MISSING_WORDS))

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        log.append(f"Removed {len(empty_cols)} completely empty column(s): {', '.join(empty_cols)}")
    before = len(df)
    df = df.dropna(how="all")
    if before - len(df):
        log.append(f"Removed {before - len(df)} completely empty row(s)")
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        if before - len(df):
            log.append(f"Removed {before - len(df)} exact duplicate row(s)")
    df = df.reset_index(drop=True)
    if df.empty or not len(df.columns):
        raise ValueError("No usable data is left after removing empty rows and columns.")

    for c in df.columns:
        present = df[c].dropna()
        if is_id_name(c) or present.str.match(r"^0\d+$").any():
            continue
        dates, note = _to_date(df[c])
        if dates is not None:
            df[c] = dates
            log.append(f"'{c}': converted to date ({note})")
            continue
        nums = _to_number(df[c])
        if nums.notna().sum() >= 0.9 * len(present):
            bad = len(present) - int(nums.notna().sum())
            df[c] = nums
            log.append(f"'{c}': converted to number" + (f"; {bad} unreadable value(s) marked missing" if bad else ""))
    return df, log


def column_types(df: pd.DataFrame) -> dict:
    types = {"number": [], "category": [], "date": [], "id/text": []}
    for c in df.columns:
        s = df[c]
        unique = s.nunique(dropna=True)
        if pd.api.types.is_datetime64_any_dtype(s):
            types["date"].append(c)
        elif is_id_name(c):
            types["id/text"].append(c)
        elif pd.api.types.is_numeric_dtype(s):
            types["number"].append(c)
        elif unique <= 50 or unique <= 0.05 * len(s):
            types["category"].append(c)
        else:
            types["id/text"].append(c)
    return types


def fill_missing(df: pd.DataFrame):
    out, log = df.copy(), []
    for c in out.columns:
        n = int(out[c].isna().sum())
        if not n or pd.api.types.is_datetime64_any_dtype(out[c]) or is_id_name(c):
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            value = out[c].median()
            how = f"the middle value ({value:g})"
        else:
            value, how = "Unknown", "'Unknown'"
        out[c] = out[c].fillna(value)
        log.append(f"'{c}': filled {n} missing value(s) with {how}")
    return out, log


def outlier_counts(df, numbers):
    rows = []
    for c in numbers:
        q1, q3 = df[c].quantile([0.25, 0.75])
        gap = q3 - q1
        if gap > 0:
            n = int(((df[c] < q1 - 1.5 * gap) | (df[c] > q3 + 1.5 * gap)).sum())
            if n:
                rows.append({"column": c, "unusual values": n})
    return pd.DataFrame(rows)


def _preprocessor(X):
    numbers = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cats = [c for c in X.columns if c not in numbers]
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numbers),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("code", OneHotEncoder(handle_unknown="ignore", max_categories=30))]), cats),
    ])


def _features(df, cols):
    X = df[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def predict(df: pd.DataFrame, target: str, features: list):
    """Compare a simple guess with two models and report which one works."""
    data = df.dropna(subset=[target])
    if len(data) > MAX_ML_ROWS:
        data = data.sample(MAX_ML_ROWS, random_state=42)
    if len(data) < 30:
        raise ValueError("At least 30 rows with a value in this column are needed.")
    if not features:
        raise ValueError("Choose at least one input column.")
    y = data[target]
    if y.nunique() < 2:
        raise ValueError("This column has only one value, so there is nothing to predict.")
    numeric = pd.api.types.is_numeric_dtype(y) and y.nunique() > 10

    if numeric:
        cv = KFold(5, shuffle=True, random_state=42)
        scoring = "r2"
        models = {"Simple guess (average)": DummyRegressor(), "Linear model": Ridge(),
                  "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42)}
    else:
        y = y.astype(str)
        counts = y.value_counts()
        keep = y.isin(counts[counts >= 5].index)
        data, y = data[keep], y[keep]
        if y.nunique() < 2:
            raise ValueError("Each group needs at least 5 rows, and two such groups are needed.")
        if y.nunique() > 30:
            raise ValueError("This column has more than 30 different values. Choose another one.")
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        scoring = "balanced_accuracy"
        models = {"Simple guess (most common)": DummyClassifier(), "Linear model": LogisticRegression(max_iter=2000),
                  "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42)}

    X = _features(data, features)
    # Keep a test part aside; choose the model using the training part only.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42,
                                              stratify=None if numeric else y)
    pipes = {n: Pipeline([("prep", _preprocessor(X)), ("model", m)]) for n, m in models.items()}
    cv_scores = {n: float(np.mean(cross_val_score(p, X_tr, y_tr, cv=cv if numeric or y_tr.value_counts().min() >= 5 else 3,
                                                  scoring=scoring))) for n, p in pipes.items()}
    test_scores = {n: float(p.fit(X_tr, y_tr).score(X_te, y_te)) if numeric else
                   float(_balanced(y_te, p.fit(X_tr, y_tr).predict(X_te))) for n, p in pipes.items()}
    names = list(pipes)
    best = max(names[1:], key=cv_scores.get)
    useful = (cv_scores[best] - cv_scores[names[0]] > 0.05
              and test_scores[best] - test_scores[names[0]] > 0.02)

    importance = None
    if useful:
        r = permutation_importance(pipes[best], X_te, y_te, n_repeats=5, random_state=42, scoring=scoring)
        importance = pd.DataFrame({"column": features, "importance": r.importances_mean}).sort_values(
            "importance", ascending=False).head(10)
    table = pd.DataFrame({"model": names, "training check": [cv_scores[n] for n in names],
                          "test score": [test_scores[n] for n in names]})
    return {"numeric": numeric, "table": table, "best": best, "useful": useful,
            "score": test_scores[best], "importance": importance}


def _balanced(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.mean([np.mean(y_pred[y_true == k] == k) for k in np.unique(y_true)])


def cluster(df: pd.DataFrame, features: list):
    data = df[features].dropna(how="all")
    if len(data) > MAX_ML_ROWS:
        data = data.sample(MAX_ML_ROWS, random_state=42)
    if len(data) < 20 or len(features) < 2:
        raise ValueError("Grouping needs at least 20 rows and 2 number columns.")
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(data))
    distinct = len(np.unique(Z, axis=0))
    best = None
    for k in range(2, min(6, distinct - 1) + 1):
        labels = KMeans(k, n_init=10, random_state=42).fit_predict(Z)
        score = silhouette_score(Z, labels, sample_size=min(3000, len(Z)), random_state=42)
        if best is None or score > best[0]:
            best = (score, labels)
    if best is None:
        raise ValueError("The rows are too similar to form groups.")
    out = data.copy()
    out["group"] = [f"Group {i + 1}" for i in best[1]]
    return out, float(best[0])


def make_series(df, date_col, value_col, freq):
    """Total per day, week or month. Partial first and last periods are removed."""
    data = df.dropna(subset=[date_col])
    if data.empty:
        raise ValueError("This date column has no dates.")
    values = pd.Series(1.0, index=data.index) if value_col is None else data[value_col]
    s = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(data[date_col])).sort_index()
    first, last = s.index.min().normalize(), s.index.max().normalize()
    rule = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "MS"}[freq]
    out = s.resample(rule).sum()
    if freq == "Weekly":
        out = out[(out.index - pd.Timedelta(days=6) >= first) & (out.index <= last)]
    elif freq == "Monthly":
        out = out[(out.index >= first) & (out.index + pd.offsets.MonthEnd(0) <= last)]
    return out


def forecast(series: pd.Series, freq: str):
    """Test three methods on the latest periods, then forecast with the best one."""
    season, horizon, lags = {"Daily": (7, 30, 14), "Weekly": (4, 8, 8), "Monthly": (12, 3, 6)}[freq]
    y = series.to_numpy(dtype=float)
    test = min(horizon, len(y) // 4)
    if len(y) < max(24, lags + test + 10) or test < 2:
        raise ValueError(f"Not enough history for a {freq.lower()} forecast ({len(y)} full periods). "
                         "At least 24 are needed.")

    def row(hist):
        return [hist[-i] for i in range(1, lags + 1)] + [np.mean(hist[-season:]), len(hist) % season]

    def run(name, train, steps):
        if name == "Average of history":
            return np.repeat(train.mean(), steps)
        if name == "Repeat last season":
            return np.resize(train[-season:], steps)
        hist = list(train)
        X = [row(hist[:i]) for i in range(lags, len(hist))]
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42).fit(X, hist[lags:])
        for _ in range(steps):  # each prediction feeds the next one
            hist.append(float(model.predict([row(hist)])[0]))
        return np.array(hist[-steps:])

    names = ["Average of history", "Repeat last season", "Random Forest"]
    if len(y) - test < season:
        names.remove("Repeat last season")
    train, actual = y[:-test], y[-test:]
    rows = []
    for name in names:
        err = np.abs(actual - run(name, train, test))
        total = np.abs(actual).sum()
        rows.append({"method": name, "MAE": err.mean(), "RMSE": np.sqrt((err ** 2).mean()),
                     "WAPE %": 100 * err.sum() / total if total else np.nan})
    table = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = table.loc[0, "method"]
    step = {"Daily": pd.Timedelta(days=1), "Weekly": pd.Timedelta(weeks=1), "Monthly": pd.offsets.MonthBegin(1)}[freq]
    dates = pd.date_range(series.index[-1] + step, periods=horizon, freq=series.index.freq)
    future = pd.Series(run(best, y, horizon), index=dates)
    return table, best, future, test
