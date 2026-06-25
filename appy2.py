import io
import re
import logging
import warnings
from datetime import datetime
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Scientific Signal Processing & Charting
import plotly.express as px
import plotly.graph_objects as go
from scipy.signal import savgol_filter

# Machine Learning & Analytics Frameworks
import dtale
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    IsolationForest,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    r2_score,
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    classification_report,
)

# Suppress runtime layout and parsing warnings
warnings.filterwarnings("ignore")

# Conditional Import Fallbacks
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

try:
    from sklearn.neighbors import LocalOutlierFactor
    LOF_AVAILABLE = True
except Exception:
    LOF_AVAILABLE = False

# Logger Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants Framework
MAX_FILES = 50
MAX_FILE_SIZE_MB = 100
SMOOTHING_POLYORDER = 3
CLUSTERING_RANDOM_STATE = 42
DEFAULT_WINDOW_LENGTH = 11
MIN_WINDOW_LENGTH = 5
MAX_WINDOW_LENGTH = 51

# ==========================================
# 1. Page Configuration & Custom CSS Styling
# ==========================================
st.set_page_config(
    page_title="Agensi Nuklear Malaysia Data Analytics Platform",
    page_icon="⚛️",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main-title { font-size: 38px; font-weight: bold; color: #1E3A8A; margin-bottom: 5px; }
    .sub-title { font-size: 15px; color: #4B5563; margin-bottom: 25px; }
    .help-text { font-size: 12px; color: #7B8BA8; margin-top: 10px; font-style: italic; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. Sidebar Layout UI Components
# ==========================================
def load_sidebar_images():
    images = [
        ("https://www.majalahsains.com/wp-content/uploads/2012/05/Logo-Agensi-Nuklear-Malaysia.png", "Agensi Nuklear Malaysia Logo")
    ]
    for url, alt_text in images:
        try:
            st.sidebar.image(url, use_container_width=True)
        except Exception as e:
            logger.warning(f"Could not load {alt_text}: {str(e)}")

load_sidebar_images()

st.sidebar.markdown("## Agensi Nuklear Malaysia Data Analytics Platform")
st.sidebar.markdown("---")
st.sidebar.markdown("## Eddy Current & NDT Laboratory")
st.sidebar.markdown("---")

# Consolidated Data Upload Component Panel
st.sidebar.header("📥 Upload Datasets")
uploaded_files = st.sidebar.file_uploader(
    "Upload CSV, Excel spreadsheets, or scientific TXT curves",
    type=["csv", "xlsx", "xls", "txt", "data", "dat", "tsv"],
    accept_multiple_files=True,
    help="Supported extensions: .csv, .xlsx, .txt, .dat, .data. Upload multiple curve text profiles sequentially for specialized Peak Value Cluster modeling."
)

sheet_name = None
sep_option = "Auto detect"

if uploaded_files and len(uploaded_files) == 1:
    file_lower = uploaded_files[0].name.lower()
    if file_lower.endswith((".xlsx", ".xls")):
        try:
            excel_file = pd.ExcelFile(uploaded_files[0])
            sheet_name = st.sidebar.selectbox("Select Excel sheet", excel_file.sheet_names)
            uploaded_files[0].seek(0)
        except Exception as e:
            st.sidebar.warning(f"Unable to read sheet list: {e}")
    if file_lower.endswith((".txt", ".data", ".dat", ".tsv")):
        sep_option = st.sidebar.selectbox(
            "Text/Data column delimiter",
            ["Auto detect", "Whitespace", "Comma", "Tab", "Semicolon", "Pipe"]
        )

# Global Modeling Tuning Knobs
st.sidebar.markdown("---")
st.sidebar.header("⚙️ Clustering Configuration")
cluster_features = st.sidebar.selectbox("Select Clustering Features", ["Peak Y-Value Only", "Both Peak X and Y-Values"])
n_clusters = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=5, value=2, step=1)

st.sidebar.markdown("---")
st.sidebar.header("🔧 Signal Pre-Processing Filters")
apply_smoothing = st.sidebar.checkbox("Apply Smoothing Filter (Savitzky-Golay)", value=False)
window_length = st.sidebar.slider("Smoothing Window Size", MIN_WINDOW_LENGTH, MAX_WINDOW_LENGTH, DEFAULT_WINDOW_LENGTH, step=2) if apply_smoothing else DEFAULT_WINDOW_LENGTH

# Developer Metadata Block
st.sidebar.markdown("---")
st.sidebar.markdown("### Platform Developers:")
st.sidebar.write("**Assoc. Prof. Dr. Ku Muhammad Naim Ku Khalif**")
st.sidebar.caption("Centre for Mathematical Sciences, UMPSA\nEmail: kunaim@umpsa.edu.my")
st.sidebar.write("**Asyraf Arif Bin Abu Bakar / Dr. Nurul A'in**")
st.sidebar.caption("Leading Edge NDT Group, Agensi Nuklear Malaysia")

# ==========================================
# 3. Robust Data Parsing Functions
# ==========================================
def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
    df.columns = [re.sub(r"^%\s*", "", c).strip() for c in df.columns]
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df

def try_convert_types(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_column_names(df)
    for col in df.columns:
        if df[col].dtype == "object":
            converted = pd.to_numeric(df[col].astype(str).str.strip(), errors="ignore")
            df[col] = converted
    for col in df.columns:
        if df[col].dtype == "object":
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.7:
                df[col] = parsed
    return df

def parse_text_like_file(uploaded_file, sep_opt: str) -> pd.DataFrame:
    text = uploaded_file.read().decode("utf-8", errors="ignore")
    uploaded_file.seek(0)
    clean_content = re.sub(r'\', '', text)
    
    if sep_opt == "Auto detect":
        for sep in [None, r"\s+"]:
            try:
                df = pd.read_csv(io.StringIO(clean_content), comment='%', sep=sep, engine="python", header=None)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                pass
        return pd.read_csv(io.StringIO(clean_content), comment='%', sep=",", header=None)
    
    sep_map = {"Whitespace": r"\s+", "Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|"}
    return pd.read_csv(io.StringIO(clean_content), comment='%', sep=sep_map.get(sep_opt, ","), engine="python", header=None)

def load_data_flexible(uploaded_file, sheet=None, sep_opt="Auto detect") -> pd.DataFrame:
    f_name = uploaded_file.name.lower()
    if f_name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif f_name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file, sheet_name=sheet)
    elif f_name.endswith((".txt", ".data", ".dat", ".tsv")):
        df = parse_text_like_file(uploaded_file, sep_opt)
    else:
        raise ValueError("Unsupported formatting matrix exception.")
    df = try_convert_types(df)
    return df

def apply_data_smoothing(df: pd.DataFrame, w_len: int, poly=SMOOTHING_POLYORDER) -> pd.DataFrame:
    if w_len % 2 == 0:
        w_len += 1
    if len(df) <= w_len:
        return df
    try:
        smoothed = df.copy()
        target_col = smoothed.columns[1]
        smoothed[target_col] = savgol_filter(pd.to_numeric(smoothed[target_col], errors='coerce'), w_len, poly)
        return smoothed
    except Exception:
        return df

def get_column_groups(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols + datetime_cols]
    return numeric_cols, datetime_cols, categorical_cols

def build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer(transformers=[("num", num_transformer, num_cols), ("cat", cat_transformer, cat_cols)])

def prepare_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    prepared = X.copy()
    for col in prepared.columns:
        if pd.api.types.is_datetime64_any_dtype(prepared[col]):
            prepared[col] = prepared[col].astype("int64") // 10**9
        elif pd.api.types.is_object_dtype(prepared[col]):
            prepared[col] = prepared[col].astype(str)
        else:
            prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
    constant_cols = [col for col in prepared.columns if prepared[col].nunique(dropna=True) <= 1]
    if constant_cols:
        prepared = prepared.drop(columns=constant_cols)
    return prepared

def build_model_pipeline(X_train: pd.DataFrame, task: str, model_choice: str):
    steps = [("preprocess", build_preprocessor(X_train))]
    if X_train.shape[1] > 2:
        k_features = min(8, max(2, X_train.shape[1]))
        steps.append(("feature_selection", SelectKBest(score_func=f_regression if task == "Regression" else f_classif, k=k_features)))
    if task == "Regression":
        estimator = GradientBoostingRegressor(random_state=42, n_estimators=200) if model_choice == "Gradient Boosting Regressor" else RandomForestRegressor(n_estimators=250, random_state=42)
    else:
        estimator = RandomForestClassifier(n_estimators=250, random_state=42) if model_choice == "Random Forest Classifier" else LogisticRegression(max_iter=2000)
    steps.append(("model", estimator))
    return Pipeline(steps=steps)

def make_supervised_timeseries(data: pd.Series, n_lags: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
    values = pd.Series(data).dropna().reset_index(drop=True)
    frame = pd.DataFrame({"y": values})
    for lag in range(1, n_lags + 1):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame = frame.dropna()
    return frame[[f"lag_{lag}" for lag in range(1, n_lags + 1)]], frame["y"]

def recursive_forecast(model, history, n_lags: int, horizon: int):
    history = list(pd.Series(history).dropna().values)
    preds = []
    for _ in range(horizon):
        row = np.array(history[-n_lags:][::-1]).reshape(1, -1)
        pred = float(model.predict(row)[0])
        preds.append(pred)
        history.append(pred)
    return preds

# ==========================================
# 4. Main Application Master Layout
# ==========================================
st.markdown('<div class="main-title">⚛️ Agensi Nuklear Malaysia Data Analytics Platform</div>', unsafe_allowed_html=True)
st.markdown('<div class="sub-title">Advanced analytical workspace featuring Multi-Curve Peak Analytics, Automated Machine Learning Pipelines, and Contextual Anomaly Filtering.</div>', unsafe_allowed_html=True)

if uploaded_files:
    if len(uploaded_files) > MAX_FILES:
        st.warning(f"⚠️ Restricting dashboard analysis to the first {MAX_FILES} uploaded profiles.")
        uploaded_files = uploaded_files[:MAX_FILES]

    all_data = {}
    peak_records = []
    total_data_points = 0
    
    for f in uploaded_files:
        try:
            df_parsed = load_data_flexible(f, sheet=sheet_name, sep_opt=sep_option)
            if df_parsed is not None and df_parsed.shape[1] >= 2:
                if isinstance(df_parsed.columns[0], int) or str(df_parsed.columns[0]).isdigit():
                    df_parsed.columns = ['x', 'y'] + list(df_parsed.columns[2:])
                
                if apply_smoothing:
                    df_parsed = apply_data_smoothing(df_parsed, window_length)
                
                all_data[f.name] = df_parsed
                total_data_points += len(df_parsed)
                
                # Global Maxima Feature Extraction logic path
                x_col, y_col = df_parsed.columns[0], df_parsed.columns[1]
                max_idx = pd.to_numeric(df_parsed[y_col], errors='coerce').idxmax()
                peak_records.append({
                    "Filename": f.name,
                    "Peak_X": float(df_parsed.loc[max_idx, x_col]),
                    "Peak_Y": float(df_parsed.loc[max_idx, y_col]),
                    "Total_Points": len(df_parsed)
                })
        except Exception as e:
            logger.error(f"Failed parsing array line elements: {f.name} -> {e}")

    # Set singular primary baseline dataset frame for secondary cross-tabular modeling tabs
    first_file_key = list(all_data.keys())[0] if all_data else None
    working_df = all_data[first_file_key] if first_file_key else pd.DataFrame()
    
    if working_df.empty:
        st.error("❌ Critical processing exception. Could not map valid coordinates from provided upload streams.")
        st.stop()

    # Visual Presentation Tabs
    tab_curves, tab_eda, tab_clean, tab_ml, tab_ts, tab_anomaly = st.tabs([
        "📈 Multi-Curve Peak Clustering",
        "📊 EDA Metrics Workspace",
        "🔧 Cleaning & Transforming Studio",
        "🤖 Supervised Predictive Models",
        "⏳ Advanced Time-Series Forecasting",
        "🚨 Anomaly Detection (Isolation Forest)"
    ])

    # ==========================================
    # TAB 1: SPATIAL PEAK CURVE CLUSTERING
    # ==========================================
    with tab_curves:
        st.subheader("Automated Peak Profile Clustering Evaluation")
        if peak_records:
            df_peaks = pd.DataFrame(peak_records)
            
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Analyzed Datasets Count", len(all_data))
            kpi2.metric("Aggregated Processed Rows", total_data_points)
            kpi3.metric("Minimum Observed Peak Amplitude", f"{df_peaks['Peak_Y'].min():.4f}")
            kpi4.metric("Maximum Observed Peak Amplitude", f"{df_peaks['Peak_Y'].max():.4f}")
            
            st.markdown("---")
            fig_curves = go.Figure()
            for name, df_curve in all_data.items():
                fig_curves.add_trace(go.Scatter(x=df_curve.iloc[:, 0], y=df_curve.iloc[:, 1], mode='lines', name=name))
            fig_curves.update_layout(xaxis_title="Independent Variable Axis", yaxis_title="Signal Intensity", template="plotly_white", hovermode='x unified')
            st.plotly_chart(fig_curves, use_container_width=True)
            
            st.markdown("---")
            if len(df_peaks) >= n_clusters:
                X_feat = df_peaks[['Peak_Y']].copy() if cluster_features == "Peak Y-Value Only" else df_peaks[['Peak_X', 'Peak_Y']].copy()
                X_scaled = StandardScaler().fit_transform(X_feat)
                
                kmeans = KMeans(n_clusters=n_clusters, random_state=CLUSTERING_RANDOM_STATE, n_init=10)
                df_peaks['Cluster_Label'] = kmeans.fit_predict(X_scaled)
                df_peaks['Cluster_Label'] = df_peaks['Cluster_Label'].apply(lambda x: f"Cluster Group {x}")
                
                x_scatter_target = "Filename" if cluster_features == "Peak Y-Value Only" else "Peak_X"
                fig_cluster = px.scatter(
                    df_peaks, x=x_scatter_target, y="Peak_Y", color="Cluster_Label",
                    hover_data=["Filename", "Peak_X", "Peak_Y"], title="K-Means Categorization Map of Detected Maxima"
                )
                fig_cluster.update_traces(marker=dict(size=14, line=dict(width=1, color='Black')))
                st.plotly_chart(fig_cluster, use_container_width=True)
                
                st.subheader("Clustered Dataset Allocation Summary")
                st.dataframe(df_peaks.sort_values(by="Cluster_Label"), use_container_width=True)
            else:
                st.info("💡 Upload more profile curve records to construct stable clustering classification splits.")
        else:
            st.info("Provide valid double-column tracking values inside text files to plot signals.")

    # ==========================================
    # TAB 2: EXPLORATORY DATA ANALYSIS (EDA)
    # ==========================================
    with tab_eda:
        st.subheader(f"Data Matrix Preview Log Sheet: {first_file_key}")
        st.dataframe(working_df.head(100), use_container_width=True)
        
        numeric_cols, datetime_cols, categorical_cols = get_column_groups(working_df)
        
        st.subheader("Dataset Info Structural Cards")
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Rows Count", working_df.shape[0])
        ec2.metric("Features Dimensionality", working_df.shape[1])
        ec3.metric("Missing Entry Cells", int(working_df.isnull().sum().sum()))
        ec4.metric("Duplicated Row Alignments", int(working_df.duplicated().sum()))
        
        st.subheader("Column Logical Schema Mapping Summary")
        summary_df = pd.DataFrame({
            "Column Identifier": working_df.columns,
            "Storage Schema Type": working_df.dtypes.astype(str),
            "Null Points Count": working_df.isnull().sum().values,
            "Unique Value Cardinality": working_df.nunique(dropna=True).values
        })
        st.dataframe(summary_df, use_container_width=True)
        
        if numeric_cols:
            st.subheader("Probability Density & Quantile Feature Distribution Maps")
            sel_eda_col = st.selectbox("Select numerical column to inspect", numeric_cols, key="sel_eda_col")
            st.plotly_chart(px.histogram(working_df, x=sel_eda_col, nbins=35, title=f"Distribution Profile Histogram: {sel_eda_col}"), use_container_width=True)
            st.plotly_chart(px.box(working_df, y=sel_eda_col, title=f"Boxplot Outlier Box Range Viewer: {sel_eda_col}"), use_container_width=True)
            
            if len(numeric_cols) >= 2:
                st.markdown("---")
                st.write("#### Cross-Feature Pearson Correlation Strengths Heatmap")
                st.plotly_chart(px.imshow(working_df[numeric_cols].corr(), text_auto=True, title="Pearson Covariance Correlation Matrix Matrix Strength Mapping"), use_container_width=True)

        st.subheader("Interactive D-Tale Analytical Pivot Workbench Workspace")
        try:
            d_session = dtale.show(working_df, subprocess=False, open_browser=False)
            st.markdown(f"🚀 [Launch Standalone Fullscreen D-Tale Dashboard Panel View]({d_session._main_url})")
            components.iframe(d_session._main_url, height=800, scrolling=True)
        except Exception:
            st.info("Live iframe sandbox browser container environment loading threshold limit hit.")

    # ==========================================
    # TAB 3: DATA TRANSFORMATION & CLEANING STUDIO
    # ==========================================
    with tab_clean:
        st.subheader("Tabular Processing Optimization Sandbox Terminal")
        cleaned_df = working_df.copy()
        
        cc1, cc2 = st.columns(2)
        with cc1:
            st.write("**Missing Cell Allocation Strategy Mapping Rules**")
            clean_rule = st.selectbox("Global Missing Values Rule Method", ["No Action", "Purge Rows Containing Null Records", "Impute Metric Median Value", "Apply Forward-Fill (ffill)", "Apply Backward-Fill (bfill)"])
            if clean_rule == "Purge Rows Containing Null Records":
                cleaned_df = cleaned_df.dropna()
            elif clean_rule == "Impute Metric Median Value":
                for col in cleaned_df.columns:
                    if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                        cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                    else:
                        cleaned_df[col] = cleaned_df[col].fillna("Missing_Token")
            elif clean_rule == "Apply Forward-Fill (ffill)":
                cleaned_df = cleaned_df.ffill()
            elif clean_rule == "Apply Backward-Fill (bfill)":
                cleaned_df = cleaned_df.bfill()
                
        with cc2:
            st.write("**Tabular Duplication Cleansing Framework**")
            if st.checkbox("Purge exact matching row configurations"):
                before_len = len(cleaned_df)
                cleaned_df = cleaned_df.drop_duplicates()
                st.success(f"Purged {before_len - len(cleaned_df)} redundant row patterns successfully.")
                
        st.markdown("---")
        st.subheader("Feature Engineering & Variable Scaling Adjustments")
        num_clean_cols, _, _ = get_column_groups(cleaned_df)
        
        tc1, tc2 = st.columns(2)
        with tc1:
            if st.checkbox("Apply linear standardization algorithms scaling adjustments") and num_clean_cols:
                norm_cols = st.multiselect("Isolate numeric column arrays to scale", num_clean_cols)
                norm_method = st.selectbox("Target Transformation Formula Metric Type", ["Min-Max Inter-Boundary Scaling (0-1 Range)", "Z-Score Standard Normalization Scaling"])
                for col in norm_cols:
                    if norm_method == "Min-Max Inter-Boundary Scaling (0-1 Range)":
                        denom = cleaned_df[col].max() - cleaned_df[col].min()
                        cleaned_df[f"{col}_minmax"] = 0 if denom == 0 else (cleaned_df[col] - cleaned_df[col].min()) / denom
                    else:
                        sd = cleaned_df[col].std()
                        cleaned_df[f"{col}_zscore"] = 0 if sd == 0 else (cleaned_df[col] - cleaned_df[col].mean()) / sd
                        
        with tc2:
            if st.checkbox("Construct cross-interaction compound mathematical vector product nodes") and len(num_clean_cols) >= 2:
                v1 = st.selectbox("Select left structural operator data column channel field", num_clean_cols, key="v1_clean")
                v2 = st.selectbox("Select right structural operator data column channel field", num_clean_cols, index=1, key="v2_clean")
                op_sign = st.selectbox("Mathematical equation arithmetic configuration type", ["Multiply", "Add", "Subtract", "Divide"])
                if op_sign == "Multiply":
                    cleaned_df[f"{v1}_x_{v2}"] = cleaned_df[v1] * cleaned_df[v2]
                elif op_sign == "Add":
                    cleaned_df[f"{v1}_add_{v2}"] = cleaned_df[v1] + cleaned_df[v2]
                elif op_sign == "Subtract":
                    cleaned_df[f"{v1}_sub_{v2}"] = cleaned_df[v1] - cleaned_df[v2]
                elif op_sign == "Divide":
                    cleaned_df[f"{v1}_div_{v2}"] = cleaned_df[v1] / cleaned_df[v2].replace(0, np.nan)
                    
        st.write("#### Output Transformation Frame Preview Log")
        st.dataframe(cleaned_df.head(100), use_container_width=True)
        st.download_button("📥 Export Cleaned Dataset and Transforms Sheet File as CSV", data=cleaned_df.to_csv(index=False), file_name="optimized_structural_transform_report.csv", mime="text/csv")

    # ==========================================
    # TAB 4: SUPERVISED PREDICTIVE MACHINE LEARNING
    # ==========================================
    with tab_ml:
        st.subheader("Supervised Regression & Predictive Model Pipelines")
        if working_df.shape[0] < 20 or working_df.shape[1] < 2:
            st.warning("⚠️ High analytical density warning: insufficient data arrays dimensions to evaluate estimators algorithms.")
        else:
            y_label = st.selectbox("Designate output verification variable label (Target Parameter Y)", working_df.columns, key="target_y_ml")
            x_label_vec = st.multiselect("Isolate predictive inputs system dimensions mapping (Features Map X)", [c for c in working_df.columns if c != y_label], default=[c for c in working_df.columns if c != y_label][:min(4, working_df.shape[1]-1)])
            problem_mode = st.selectbox("Pipeline Classification Task Mode Target Structure Type", ["Automated Detection Rule", "Continuous Value Estimation Regression", "Discrete Category Group Classification"])
            split_ratio = st.slider("Validation Holdout Partition Test Train Splitting Scale Size Range", 0.1, 0.5, 0.2, 0.05)
            
            if x_label_vec and st.button("🚀 Train Supervised Machine Learning Model Pipeline"):
                subset_ml_df = working_df[x_label_vec + [y_label]].dropna(subset=[y_label]).copy()
                X_mat = prepare_feature_frame(subset_ml_df[x_label_vec])
                Y_vec = subset_ml_df[y_label]
                
                if problem_mode == "Automated Detection Rule":
                    task_variant = "Regression" if pd.api.types.is_numeric_dtype(Y_vec) and Y_vec.nunique() > 10 else "Classification"
                else:
                    task_variant = "Regression" if "Regression" in problem_mode else "Classification"
                
                st.info(f"Target Execution Mode Evaluated: **{task_variant}**")
                
                if task_variant == "Classification":
                    if Y_vec.dtype == "object" or not pd.api.types.is_numeric_dtype(Y_vec):
                        lbl_encoder = LabelEncoder()
                        Y_transformed = lbl_encoder.fit_transform(Y_vec.astype(str))
                    else:
                        Y_transformed = Y_vec.astype(float)
                        
                    if pd.Series(Y_transformed).nunique() < 2:
                        st.error("Target distribution bounds mismatch: minimum 2 distinct label array groupings required.")
                        st.stop()
                        
                    strat = Y_transformed if pd.Series(Y_transformed).value_counts().min() >= 2 else None
                    xtr, xte, ytr, yte = train_test_split(X_mat, Y_transformed, test_size=split_ratio, random_state=42, stratify=strat)
                    
                    algo_select = st.selectbox("Classification Pipeline Solver Selection Method", ["Random Forest Classifier", "Logistic Regression Classifier"])
                    pipeline_model = build_model_pipeline(xtr, "Classification", algo_select)
                    pipeline_model.fit(xtr, ytr)
                    predictions_out = pipeline_model.predict(xte)
                    
                    st.success("🎉 Classification Model parameters optimization convergence matched fully.")
                    st.metric("Global Prediction Target Evaluation Accuracy Score", f"{accuracy_score(yte, predictions_out):.4f}")
                    st.code(classification_report(yte, predictions_out))
                    st.plotly_chart(px.imshow(confusion_matrix(yte, predictions_out), text_auto=True, title="Confusion Classification Validation Matrix Strength Grid"), use_container_width=True)
                else:
                    Y_numeric = pd.to_numeric(Y_vec, errors="coerce")
                    valid_rows_mask = Y_numeric.notna()
                    X_mat = X_mat[valid_rows_mask]
                    Y_numeric = Y_numeric[valid_rows_mask]
                    
                    xtr, xte, ytr, yte = train_test_split(X_mat, Y_numeric, test_size=split_ratio, random_state=42)
                    algo_select = st.selectbox("Regression Pipeline Estimator Selection Method", ["Random Forest Regressor", "Gradient Boosting Regressor"])
                    pipeline_model = build_model_pipeline(xtr, "Regression", algo_select)
                    pipeline_model.fit(xtr, ytr)
                    predictions_out = pipeline_model.predict(xte)
                    
                    coefficient_r2 = r2_score(yte, predictions_out)
                    st.success("🎉 Regression Predictor Equation weights structural convergence reached.")
                    
                    rc1, rc2, cc3 = st.columns(3)
                    rc1.metric("Predictive Power Score Variance (R² Score Value)", f"{coefficient_r2:.4f}")
                    rc2.metric("Mean Absolute Value Error Deviation (MAE Index)", f"{mean_absolute_error(yte, predictions_out):.4f}")
                    cc3.metric("Root Mean Square Error Variance Bound (RMSE Metric)", f"{np.sqrt(mean_squared_error(yte, predictions_out)):.4f}")
                    
                    scatter_parity_df = pd.DataFrame({"Actual Observed Target Values": yte.values, "Model Predicted Estimation Output": predictions_out})
                    st.plotly_chart(px.scatter(scatter_parity_df, x="Actual Observed Target Values", y="Model Predicted Estimation Output", trendline="ols", title="Parity Plot Analysis Grid Map: Actual Measurements vs Model Output Predictions"), use_container_width=True)

    # ==========================================
    # TAB 5: TIME-SERIES SEQUENTIAL FORECASTING
    # ==========================================
    with tab_ts:
        st.subheader("Sequential Timeline Trend Analysis and Horizon Forecasting")
        num_cols, dt_cols, _ = get_column_groups(working_df)
        
        if not num_cols:
            st.warning("TAB Processing Notice: numeric values required within fields to fit forecast sequence lines graphs.")
        else:
            ts_mode = st.radio("Temporal Sorting Reference Tracking Baseline Anchor Structure Rule", ["Implicit Increment Row Array Indexing Mapping", "Explicit Categorized Datetime String Column", "Continuous Independent X-Coordinate Spatial Metric Grid"], horizontal=True)
            
            time_target_col = None
            spatial_x_coord_col = None
            
            if ts_mode == "Explicit Categorized Datetime String Column":
                if dt_cols:
                    time_target_col = st.selectbox("Select timestamp log tracking index source", dt_cols)
                else:
                    st.warning("No datetime column formatted data parsed successfully inside active sub-frame.")
            elif ts_mode == "Continuous Independent X-Coordinate Spatial Metric Grid":
                spatial_x_coord_col = st.selectbox("Select numeric coordinates trajectory baseline source (X)", num_cols, key="ts_x_axis_spatial")
                
            prediction_target_y_col = st.selectbox("Select dependent tracking variable target value sequence grid (Y)", num_cols, key="ts_y_value_eval")
            forecast_horizon = st.slider("Lookahead Forecast Steps Projection Horizon Window Depth", 1, 100, 24)
            autoreg_lags = st.slider("Autoregressive Trend Shift Lag Features Memory Size Window", 2, 30, 5)
            engine_method = st.selectbox("Select time series forecasting method model", ["Lag Regression - Random Forest Estimation", "Lag Regression - Linear Trend Regression", "Holt-Winters Single Additive Exponential Smoothing Filter"])
            
            ts_slice_cols = [prediction_target_y_col] + ([time_target_col] if time_target_col else []) + ([spatial_x_coord_col] if spatial_x_coord_col else [])
            ts_eval_df = working_df[ts_slice_cols].dropna().copy()
            
            if time_target_col:
                ts_eval_df = ts_eval_df.sort_values(by=time_target_col)
                axis_render_x = time_target_col
            elif spatial_x_coord_col:
                ts_eval_df = ts_eval_df.sort_values(by=spatial_x_coord_col)
                axis_render_x = spatial_x_coord_col
            else:
                ts_eval_df["implicit_timeline_index"] = np.arange(len(ts_eval_df))
                axis_render_x = "implicit_timeline_index"
                
            st.plotly_chart(px.line(ts_eval_df, x=axis_render_x, y=prediction_target_y_col, title=f"Timeline Sequence Continuous Signals Trace Graph View: {prediction_target_y_col}"), use_container_width=True)
            
            if st.button("🔮 Run Sequential Forecasting Pipeline Process Simulation"):
                data_signal_vector = ts_eval_df[prediction_target_y_col].astype(float).dropna()
                if len(data_signal_vector) <= autoreg_lags + 10:
                    st.error("Sequence evaluation dimension error: observation size index length profile configuration values limit error.")
                else:
                    if engine_method == "Holt-Winters Single Additive Exponential Smoothing Filter":
                        if not STATSMODELS_AVAILABLE:
                            st.error("Framework initialization error: statsmodels compilation libraries dependencies array map missing.")
                        else:
                            fitted_es = ExponentialSmoothing(data_signal_vector, trend="add", seasonal=None).fit()
                            forecast_output_vector = fitted_es.forecast(forecast_horizon).tolist()
                    else:
                        X_ts, y_ts = make_supervised_timeseries(data_signal_vector, n_lags=autoreg_lags)
                        estimator_model = RandomForestRegressor(n_estimators=200, random_state=42) if "Random Forest" in engine_method else LinearRegression()
                        estimator_model.fit(X_ts, y_ts)
                        forecast_output_vector = recursive_forecast(estimator_model, data_signal_vector, autoreg_lags, forecast_horizon)
                        
                    future_time_stamps_steps = np.arange(len(ts_eval_df), len(ts_eval_df) + forecast_horizon)
                    forecast_table_df = pd.DataFrame({"Future_Steps_Horizon_Index": future_time_stamps_steps, "Model_Forecasted_Value": forecast_output_vector})
                    
                    fig_forecast_path = go.Figure()
                    fig_forecast_path.add_trace(go.Scatter(x=np.arange(len(data_signal_vector)), y=data_signal_vector, mode="lines", name="Historical Observation Input Signals"))
                    fig_forecast_path.add_trace(go.Scatter(x=future_time_stamps_steps, y=forecast_output_vector, mode="lines+markers", name="Model Future Forecast Horizon Path"))
                    fig_forecast_path.update_layout(title="Future Signal Horizon Forecasting Simulation Trend Projection Map", xaxis_title="Operational Base Time Sequence Steps Scale", yaxis_title="Signal Amplitude")
                    st.plotly_chart(fig_forecast_path, use_container_width=True)
                    
                    st.write("**Simulated Forecast Value Matrix Data Table Sheet**")
                    st.dataframe(forecast_table_df, use_container_width=True)

    # ==========================================
    # TAB 6: ANOMALY DETECTION (ISOLATION FOREST)
    # ==========================================
    with tab_anomaly:
        st.subheader("Multivariate Anomaly & Structural Deviation Filtering Space")
        num_cols, _, _ = get_column_groups(working_df)
        
        if not num_cols:
            st.warning("Anomaly module validation constraint failure notice: no active numeric channels detected to build profile model arrays.")
        else:
            anomaly_fields_channels = st.multiselect(
                "Isolate target metric continuous data channel fields variables to check for variations abnormalities anomalies",
                num_cols, default=num_cols[:min(3, len(num_cols))]
            )
            detection_framework_algorithm = st.selectbox(
                "Select core physics detector system analytics outlier sorting model rule classification type",
                ["Isolation Forest Unsupervised Partition Tree Model", "Local Outlier Factor Contextual Spatial Density Filter (LOF)", "Absolute Median Z-Score Standard Outlier Multi-channel Filter", "Interquartile Range Whisker Boundary Outlier Box Filter (IQR)"]
            )
            contamination_rate_ratio = st.slider("Expected Contamination Data Mass Proportion Weight Ratio Balance Threshold Limit (% Outliers Target Weight)", 0.01, 0.30, 0.05, 0.01)
            
            if anomaly_fields_channels and st.button("🚨 Process Automated Multivariate System Anomaly Scan Diagnostics"):
                output_inspected_df = working_df.copy()
                clean_scan_data_matrix_X = output_inspected_df[anomaly_fields_channels].replace([np.inf, -np.inf], np.nan)
                clean_scan_data_matrix_X = clean_scan_data_matrix_X.fillna(clean_scan_data_matrix_X.median(numeric_only=True))
                
                # Execution logic routing map path: Isolation Forest Tree Architecture
                if "Isolation Forest" in detection_framework_algorithm:
                    if_model = IsolationForest(contamination=contamination_rate_ratio, random_state=42)
                    binary_labels = if_model.fit_predict(clean_scan_data_matrix_X)
                    output_inspected_df["anomaly_flag_status_index"] = np.where(binary_labels == -1, 1, 0)
                    output_inspected_df["anomaly_structural_deviation_score"] = -if_model.decision_function(clean_scan_data_matrix_X)
                    
                # Execution logic routing map path: Local Outlier Factor Contextual Spatial Density Filter
                elif "Local Outlier Factor" in detection_framework_algorithm:
                    if not LOF_AVAILABLE:
                        st.error("Missing standard Scikit-Learn spatial neighbor density modules classes package components dependencies framework trackers labels initialization elements errors exceptions notices.")
                        st.stop()
                    lof_model = LocalOutlierFactor(n_neighbors=min(20, max(2, len(clean_scan_data_matrix_X)-1)), contamination=contamination_rate_ratio)
                    binary_labels = lof_model.fit_predict(clean_scan_data_matrix_X)
                    output_inspected_df["anomaly_flag_status_index"] = np.where(binary_labels == -1, 1, 0)
                    output_inspected_df["anomaly_structural_deviation_score"] = -lof_model.negative_outlier_factor_
                    
                # Execution logic routing map path: Absolute Z-Score Multi-channel Algorithm execution block
                elif "Z-Score" in detection_framework_algorithm:
                    z_scores_grid_map = np.abs((clean_scan_data_matrix_X - clean_scan_data_matrix_X.mean()) / clean_scan_data_matrix_X.std(ddof=0).replace(0, np.nan))
                    output_inspected_df["anomaly_structural_deviation_score"] = z_scores_grid_map.max(axis=1)
                    output_inspected_df["anomaly_flag_status_index"] = (output_inspected_df["anomaly_structural_deviation_score"] > 3.0).astype(int)
                    
                # Execution logic routing map path: IQR Box Whisker Interquartile Filter operational execution block
                else:
                    flags_accumulator_list = []
                    deviation_scores_accumulator_list = []
                    for single_attribute in anomaly_fields_channels:
                        q1_v = clean_scan_data_matrix_X[single_attribute].quantile(0.25)
                        q3_v = clean_scan_data_matrix_X[single_attribute].quantile(0.75)
                        iqr_val = q3_v - q1_v
                        low_bound = q1_v - 1.5 * iqr_val
                        high_bound = q3_v + 1.5 * iqr_val
                        
                        flag_out = ((clean_scan_data_matrix_X[single_attribute] < low_bound) | (clean_scan_data_matrix_X[single_attribute] > high_bound)).astype(int)
                        flags_accumulator_list.append(flag_out)
                        deviation_scores_accumulator_list.append(np.maximum(low_bound - clean_scan_data_matrix_X[single_attribute], clean_scan_data_matrix_X[single_attribute] - high_bound).clip(lower=0))
                    output_inspected_df["anomaly_flag_status_index"] = pd.concat(flags_accumulator_list, axis=1).max(axis=1)
                    output_inspected_df["anomaly_structural_deviation_score"] = pd.concat(deviation_scores_accumulator_list, axis=1).max(axis=1)

                total_anomalies_flagged = int(output_inspected_df["anomaly_flag_status_index"].sum())
                st.metric("Total Anomalous Signal Rows Detected Count", total_anomalies_flagged)
                
                st.write("#### Flagged Abnormal Signal Rows Entries Log Report Preview")
                st.dataframe(output_inspected_df[output_inspected_df["anomaly_flag_status_index"] == 1].head(150), use_container_width=True)
                
                # Dynamic Plot Rendering Configurations Setup
                if len(anomaly_fields_channels) >= 2:
                    fig_anom_view = px.scatter(
                        output_inspected_df, x=anomaly_fields_channels[0], y=anomaly_fields_channels[1],
                        color=output_inspected_df["anomaly_flag_status_index"].astype(str), title="Multivariate System Anomalies Scatter Inspection Plot Map Viewer",
                        labels={"anomaly_flag_status_index": "Is Anomaly (1=True)"}
                    )
                else:
                    output_inspected_df["row_sequence_index_tracker"] = np.arange(len(output_inspected_df))
                    fig_anom_view = px.scatter(
                        output_inspected_df, x="row_sequence_index_tracker", y=anomaly_fields_channels[0],
                        color=output_inspected_df["anomaly_flag_status_index"].astype(str), title="Univariate Sequence Timeline Anomalies Diagnostics Scatter Plot Viewer",
                        labels={"anomaly_flag_status_index": "Is Anomaly (1=True)"}
                    )
                st.plotly_chart(fig_anom_view, use_container_width=True)
                
                st.download_button(
                    "Download Outlier Filtering Analysis Document CSV",
                    data=output_inspected_df.to_csv(index=False),
                    file_name="multivariate_outliers_flag_report.csv",
                    mime="text/csv"
                )
else:
    st.info("💡 Welcome! Drop your curve logging strings data inside the side platform tray to initialize automated machine learning transforms dashboards pipelines models layout.")