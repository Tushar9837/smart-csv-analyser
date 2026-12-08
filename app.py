"""Website: upload any CSV and get cleaning, charts and machine learning."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import engine

st.set_page_config(page_title="Smart CSV Analyser", page_icon="📊", layout="wide")
st.title("📊 Smart CSV Analyser")
st.write("Upload a CSV file. The website cleans it, draws charts and explains the results in simple words.")

file = st.file_uploader("Choose a CSV file", type=["csv", "tsv", "txt"])
if file is None:
    st.info("Waiting for a file. For example: customer, sales or order data.")
    st.stop()


@st.cache_data(show_spinner="Reading and cleaning your file...")
def load(raw, drop_dup):
    original = engine.read_csv(raw)
    cleaned, log = engine.clean(original, drop_dup)
    return original, cleaned, log


drop_dup = st.sidebar.checkbox("Remove duplicate rows", value=True,
                               help="Turn off if two identical rows can be two real orders.")
fill = st.sidebar.checkbox("Fill missing values", value=True)

try:
    original, base, log = load(file.getvalue(), drop_dup)
except Exception as e:
    st.error(f"This file could not be read: {e}")
    st.stop()

filled, fill_log = engine.fill_missing(base)
df = filled if fill else base  # shown and downloaded
types = engine.column_types(base)  # statistics and ML use values before filling
numbers, cats, dates = types["number"], types["category"], types["date"]

overview, cleaning, charts, predict_tab, group_tab, forecast_tab = st.tabs(
    ["Summary", "Cleaning", "Charts", "Prediction", "Groups", "Forecast"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(base):,}")
    b.metric("Columns", len(base.columns))
    c.metric("Missing cells before filling", f"{int(base.isna().sum().sum()):,}")
    d.metric("Rows removed", f"{len(original) - len(base):,}")
    st.subheader("In simple words")
    st.markdown(f"- Your file has **{len(base):,} rows** and **{len(base.columns)} columns**.")
    st.markdown(f"- Found {len(numbers)} number, {len(cats)} category and {len(dates)} date column(s).")
    for col in cats[:4]:
        counts = base[col].value_counts()
        if len(counts):
            st.text(f"• Most common {col}: {counts.index[0]} ({100 * counts.iloc[0] / counts.sum():.0f}% of filled rows)")
    for col in numbers[:4]:
        s = base[col].dropna()
        st.text(f"• {col}: typical value {s.median():,.2f}, lowest {s.min():,.2f}, highest {s.max():,.2f}")
    for col in dates[:2]:
        st.text(f"• {col}: from {base[col].min():%d %b %Y} to {base[col].max():%d %b %Y}")
    st.subheader("Column details")
    kind = {c: k for k, v in types.items() for c in v}
    st.dataframe({"column": list(base.columns), "type": [kind[c] for c in base.columns],
                  "missing": [int(base[c].isna().sum()) for c in base.columns],
                  "different values": [int(base[c].nunique()) for c in base.columns]}, hide_index=True)

with cleaning:
    st.subheader("What was cleaned")
    actions = log + (fill_log if fill else [])
    if actions:
        for line in actions:
            st.text("✔ " + line)
    else:
        st.success("No changes were needed.")
    unusual = engine.outlier_counts(base, numbers)
    if len(unusual):
        st.write("Unusually high or low values (kept, please check them):")
        st.dataframe(unusual, hide_index=True)
    st.subheader("Cleaned data (first 100 rows)")
    st.dataframe(df.head(100), hide_index=True)
    safe = df.copy()
    # Stop spreadsheet programs from running text as a formula.
    for col in safe.columns:
        if safe[col].dtype.kind not in "biufM":
            safe[col] = safe[col].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
    safe.columns = ["'" + c if c[:1] in "=+-@" else c for c in safe.columns]
    st.download_button("⬇ Download cleaned CSV", safe.to_csv(index=False).encode("utf-8-sig"),
                       "cleaned_data.csv", "text/csv")

with charts:
    if numbers:
        st.subheader("Compare categories")
        if cats:
            c1, c2, c3 = st.columns(3)
            group = c1.selectbox("Group by", cats)
            value = c2.selectbox("Number", numbers)
            how = c3.selectbox("Calculation", ["Total", "Average"])
            g = base.groupby(group)[value]
            result = (g.sum(min_count=1) if how == "Total" else g.mean()).dropna().sort_values(ascending=False).head(15)
            if len(result):
                st.plotly_chart(px.bar(x=result.index.astype(str), y=result.values,
                                       labels={"x": group, "y": f"{how} of {value}"}))
                st.text(f"Highest: {result.index[0]} ({result.iloc[0]:,.2f}). Showing up to 15 groups.")
        st.subheader("How values are spread")
        col = st.selectbox("Number column", numbers, key="hist")
        st.plotly_chart(px.histogram(base, x=col))
    if cats:
        st.subheader("Count of each category")
        col = st.selectbox("Category column", cats)
        counts = base[col].value_counts().head(15)
        st.plotly_chart(px.bar(x=counts.index.astype(str), y=counts.values, labels={"x": col, "y": "rows"}))
    if len(numbers) > 1:
        st.subheader("Which numbers move together")
        shown = numbers[:20]
        corr = base[shown].corr()
        st.plotly_chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", text_auto=".2f"))
        st.caption("Near 1: rise together. Near -1: one rises as the other falls. Near 0: no straight-line link. "
                   "This does not prove that one causes the other.")
    if not numbers and not cats:
        st.info("No number or category columns were found to chart.")

with predict_tab:
    st.write("Choose what you want to predict. Models are compared with a simple guess.")
    options = numbers + cats
    if len(options) < 1 or len(numbers + cats) < 2:
        st.info("Prediction needs at least two number or category columns.")
    else:
        target = st.selectbox("Column to predict", options)
        others = [c for c in numbers + cats if c != target]
        features = st.multiselect("Input columns", others, default=others[:20], key=f"feat_{target}")
        st.caption("Remove any column that already contains the answer (e.g. total = price × quantity).")
        if st.button("Run machine learning"):
            try:
                with st.spinner("Training models..."):
                    r = engine.predict(base, target, features)
                st.dataframe(r["table"].round(3), hide_index=True)
                measure = "R² (1 is perfect, 0 is no better than average)" if r["numeric"] else \
                    "balanced accuracy (average share correct in each group)"
                st.caption(f"Score: {measure}")
                if r["useful"]:
                    st.success(f"{r['best']} beats the simple guess. Test score: {r['score']:.2f}")
                    fig = px.bar(r["importance"], x="importance", y="column", orientation="h",
                                 title="Which columns the model relied on")
                    fig.update_yaxes(autorange="reversed")
                    st.plotly_chart(fig)
                    if r["score"] > 0.98:
                        st.warning("The score is almost perfect. Check that no input column contains the answer.")
                else:
                    st.warning("No reliable pattern found. The models are not clearly better than a simple guess, "
                               "so do not use them for decisions.")
            except Exception as e:
                st.error(str(e))

with group_tab:
    st.write("Puts similar rows (for example, similar customers) into groups using K-Means.")
    if len(numbers) < 2:
        st.info("Grouping needs at least two number columns.")
    else:
        chosen = st.multiselect("Number columns to use", numbers, default=numbers[:4])
        if st.button("Find groups"):
            try:
                with st.spinner("Grouping..."):
                    grouped, score = engine.cluster(base, chosen)
                st.plotly_chart(px.scatter(grouped, x=chosen[0], y=chosen[1], color="group"))
                st.write("Average of each group:")
                summary = grouped.groupby("group")[chosen].mean().round(2)
                summary.insert(0, "rows", grouped["group"].value_counts())
                st.dataframe(summary)
                strength = "clear" if score >= 0.5 else "moderate" if score >= 0.25 else "weak"
                st.info(f"Separation is {strength} (silhouette score {score:.2f}).")
            except Exception as e:
                st.error(str(e))

with forecast_tab:
    if not dates:
        st.info("Forecasting needs a date column. None was found in this file.")
    else:
        c1, c2, c3 = st.columns(3)
        date_col = c1.selectbox("Date column", dates)
        value = c2.selectbox("What to forecast (totals)", ["Number of rows"] + numbers)
        freq = c3.selectbox("Period", ["Daily", "Weekly", "Monthly"], index=1)
        st.caption("Periods with no rows count as zero. Choose only columns that make sense to add up.")
        if st.button("Make forecast"):
            try:
                with st.spinner("Testing methods..."):
                    series = engine.make_series(base, date_col, None if value == "Number of rows" else value, freq)
                    table, best, future, test = engine.forecast(series, freq)
                st.write(f"Each method predicted the latest {test} periods without seeing them. Lower error is better.")
                st.dataframe(table.round(2), hide_index=True)
                st.success(f"Best method in this test: {best}")
                fig = go.Figure([go.Scatter(x=series.index, y=series.values, name="Past"),
                                 go.Scatter(x=future.index, y=future.values, name="Forecast", line={"dash": "dash"})])
                st.plotly_chart(fig)
                st.caption("A forecast is an estimate, not a guarantee. Only one test period was used.")
            except Exception as e:
                st.error(str(e))
