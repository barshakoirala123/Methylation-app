import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ====================================================================
# 1. PAGE LAYOUT CONFIGURATION
# ====================================================================
st.set_page_config(
    page_title="DNA Methylation Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================================================================
# 2. OPTIMIZED DATA LOADING & PREPROCESSING
# ====================================================================
@st.cache_data
def load_genomic_data():
    # Make sure 'full_dataset.csv' from your Colab is in your VS Code project folder
    return pd.read_csv("full_dataset.csv")

try:
    meth_df = load_genomic_data()
except FileNotFoundError:
    st.error("⚠️ **Dataset File Missing:** Could not locate 'full_dataset.csv'. Please place the downloaded file inside your active VS Code folder.")
    st.stop()

# Isolate feature vectors and class tags
numeric_columns = ['cpg_density', 'genomic_location', 'regulatory_score', 'conservation_score']
X_raw = meth_df[numeric_columns]
y = meth_df['methylation_status']

# Initialize and fit the training features scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Replicate the exact 80/20 train/test stratified split from your Colab notebook
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ====================================================================
# 3. RESOURCE CACHED MODEL TRAINING
# ====================================================================
@st.cache_resource
def instantiate_and_train_models(_X_train, _y_train):
    # K-Nearest Neighbors Classifier
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(_X_train, _y_train)
    
    # Random Forest Classifier
    rf = RandomForestClassifier(random_state=42)
    rf.fit(_X_train, _y_train)
    
    # Support Vector Classifier
    svm = SVC(kernel='linear', random_state=42)
    svm.fit(_X_train, _y_train)
    
    return knn, rf, svm

knn_model, rf_model, svm_model = instantiate_and_train_models(X_train, y_train)

# ====================================================================
# 4. SIDEBAR NAVIGATION PANEL (TABLE OF CONTENTS)
# ====================================================================
st.sidebar.markdown("## 🧬 Navigation Panel")
st.sidebar.markdown("Use the navigation links below to alternate through dashboard operations:")

application_page = st.sidebar.radio(
    "Select Component Window:",
    [
        "📊 Data Explorations & Plots", 
        "🏆 Best Tool Identification", 
        "🔍 Single-Sample Diagnostic Workspace"
    ]
)

st.sidebar.info(
    "💡 **Quick Tip:** Ensure you run `streamlit run app.py` within your terminal to view updates locally."
)

# ====================================================================
# WINDOW 1: EXPLORATIVE VISUALIZATIONS
# ====================================================================
if application_page == "📊 Data Explorations & Plots":
    st.title("📊 Explorative Genomic Visualizations")
    st.write("Examine data distributions, profiles, and cross-feature linear interactions.")
    
    visualization_tabs = st.tabs(["📋 Data Matrix Preview", "📈 Attribute Distributions", "🌡️ Feature Correlation Matrix"])
    
    with visualization_tabs[0]:
        st.subheader("Raw Data Sample Head (First 10 Segments)")
        st.dataframe(meth_df.head(10), use_container_width=True)
        st.subheader("Statistical Profile Properties")
        st.dataframe(meth_df.describe(), use_container_width=True)
        
    with visualization_tabs[1]:
        st.subheader("Distribution Dispersions of Numeric & Class Features")
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(16, 9))
        axes = axes.flatten()
        
        for index, column_name in enumerate(meth_df.columns):
            sns.histplot(meth_df[column_name], kde=True, ax=axes[index], bins=30, color="#1f77b4")
            axes[index].set_title(f'Distribution of {column_name}')
            axes[index].set_xlabel(column_name)
            axes[index].set_ylabel('Frequency')
            
        # Eliminate empty layout space elements
        for remaining_index in range(index + 1, len(axes)):
            fig.delaxes(axes[remaining_index])
            
        plt.tight_layout()
        st.pyplot(fig)
        
    with visualization_tabs[2]:
        st.subheader("Feature Interaction Correlation Space Heatmap")
        fig, axis = plt.subplots(figsize=(8, 6))
        sns.heatmap(meth_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axis)
        plt.title('Correlation Matrix Profile')
        st.pyplot(fig)

# ====================================================================
# WINDOW 2: MODEL SELECTION & EVALUATIONS
# ====================================================================
elif application_page == "🏆 Best Tool Identification":
    st.title("🏆 Best Machine Learning Tool Identification")
    st.write("Comprehensive metrics outlining testing evaluations across the three selected pipelines.")
    
    # Calculate performance metrics
    trained_pipelines = {"K-Nearest Neighbors": knn_model, "Random Forest": rf_model, "Support Vector Machine": svm_model}
    evaluation_aggregates = []
    
    for label, target_pipeline in trained_pipelines.items():
        test_predictions = target_pipeline.predict(X_test)
        evaluation_aggregates.append({
            "Machine Learning Framework": label,
            "Accuracy": accuracy_score(y_test, test_predictions),
            "Precision": precision_score(y_test, test_predictions),
            "Recall": recall_score(y_test, test_predictions),
            "F1-Score": f1_score(y_test, test_predictions)
        })
        
    summary_dataframe = pd.DataFrame(evaluation_aggregates).set_index("Machine Learning Framework")
    
    st.subheader("Side-by-Side Validation Metrics Matrix")
    st.dataframe(
        summary_dataframe.style.format("{:.4f}").highlight_max(axis=0, color="#d4edda"), 
        use_container_width=True
    )
    
    st.success(
        "🏆 **Identified Optimization Best Choice:** **K-Nearest Neighbors (KNN)** is verified as your primary machine learning asset! "
        "It yields a superb overall **94.00% Accuracy Score** combined with a robust **99.10% Recall Score** for positive "
        "methylation flags, limiting false negatives on genomic regions."
    )

# ====================================================================
# WINDOW 3: LIVE SINGLE-SAMPLE INFERENCE DIAGNOSIS
# ====================================================================
elif application_page == "🔍 Single-Sample Diagnostic Workspace":
    st.title("🔍 Single-Sample Diagnostic Testing Workspace")
    st.write("Tune attribute sliders below to pass mock genomic intervals down the pipeline instantly.")
    
    layout_col1, layout_col2 = st.columns([4, 3])
    
    with layout_col1:
        st.subheader("Adjust Genomic Parameter Attributes")
        input_cpg = st.slider("CpG Density Matrix Ratio:", 0.0, 1.0, 0.85, step=0.01)
        input_loc = st.slider("Genomic Location Proximity Weight:", 0.0, 1.0, 0.70, step=0.01)
        input_reg = st.slider("Regulatory Feature Element Score:", 0.0, 1.0, 0.65, step=0.01)
        input_cons = st.slider("Sequence Conservation Metrics Score:", 0.0, 1.0, 0.80, step=0.01)
        
        # Parse configurations inside structured tracking DataFrame
        live_token_df = pd.DataFrame([{
            'cpg_density': input_cpg,
            'genomic_location': input_loc,
            'regulatory_score': input_reg,
            'conservation_score': input_cons
        }])
        
        # Process structural tokens through the identical StandardScaler parameters
        live_token_scaled = scaler.transform(live_token_df)
        
    with layout_col2:
        st.subheader("Live Classification Outputs Summary")
        
        # Execute predictions
        inference_knn = knn_model.predict(live_token_scaled)[0]
        inference_rf = rf_model.predict(live_token_scaled)[0]
        inference_svm = svm_model.predict(live_token_scaled)[0]
        
        # Simple evaluation structural translations map
        status_label_map = {0: "Unmethylated (0)", 1: "Methylated (1)"}
        
        # Format metrics tracking boxes
        st.metric(label="KNN Assessment Output (Best Model Choice)", value=status_label_map[inference_knn])
        st.metric(label="Random Forest Assessment Output", value=status_label_map[inference_rf])
        st.metric(label="Support Vector Machine Assessment Output", value=status_label_map[inference_svm])