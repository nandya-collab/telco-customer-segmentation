import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from kmodes.kprototypes import KPrototypes

st.set_page_config(
    page_title="Telco Customer Segmentation",
    page_icon="🌷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg,#fff7fb 0%,#fffafd 50%,#fdf5f9 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#fff0f7 0%,#fce7f3 100%); border-right:1px solid #f5c2d9; }
.hero { background:linear-gradient(135deg,#f9a8d4 0%,#fbcfe8 48%,#fce7f3 100%); border:1px solid #f3b6d1; border-radius:28px; padding:32px 38px; margin-bottom:24px; box-shadow:0 12px 35px rgba(190,70,120,.12); }
.hero h1 { font-family:'Playfair Display',serif; color:#831843; font-size:42px; margin:0 0 8px 0; }
.hero p { color:#6b2145; font-size:16px; margin:0; line-height:1.6; }
.section-title { font-family:'Playfair Display',serif; color:#831843; font-size:28px; margin:24px 0 10px; }
.section-subtitle { color:#8b5a72; margin-bottom:18px; }
.metric-card { background:rgba(255,255,255,.9); border:1px solid #f5c2d9; border-radius:20px; padding:18px 20px; box-shadow:0 7px 22px rgba(190,70,120,.08); }
.metric-label { color:#9d617e; font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:.7px; }
.metric-value { color:#831843; font-size:29px; font-weight:700; margin-top:4px; }
.insight { background:#fff; border-left:5px solid #ec4899; border-radius:15px; padding:15px 18px; margin:8px 0 18px; color:#5f2342; box-shadow:0 5px 18px rgba(190,70,120,.07); line-height:1.6; }
.cluster-card { background:linear-gradient(135deg,#fff 0%,#fff7fb 100%); border:1px solid #f3c1d8; border-radius:22px; padding:20px; margin-bottom:16px; box-shadow:0 7px 22px rgba(190,70,120,.08); }
.cluster-name { color:#9d174d; font-size:20px; font-weight:700; margin-bottom:4px; }
.small { color:#8b5a72; font-size:13px; }
.footer { text-align:center; color:#a66b87; font-size:12px; margin-top:35px; padding:20px; }
</style>
""", unsafe_allow_html=True)

NUMERIC_COLS = ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]
CATEGORICAL_COLS = [
    "gender","Partner","Dependents","PhoneService","MultipleLines",
    "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
    "TechSupport","StreamingTV","StreamingMovies","Contract",
    "PaperlessBilling","PaymentMethod"
]
REQUIRED_COLS = NUMERIC_COLS + CATEGORICAL_COLS + ["customerID","Churn"]

def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    for f in ["telco_churn.csv","WA_Fn-UseC_-Telco-Customer-Churn.csv","Telco-Customer-Churn.csv"]:
        try:
            return pd.read_csv(f)
        except FileNotFoundError:
            pass
    return None

def prepare_data(df):
    data = df.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges"]).copy()
    cluster_data = data.drop(columns=["customerID","Churn"]).copy()
    scaler = StandardScaler()
    cluster_scaled = cluster_data.copy()
    cluster_scaled[NUMERIC_COLS] = scaler.fit_transform(cluster_scaled[NUMERIC_COLS])
    cat_idx = [cluster_scaled.columns.get_loc(c) for c in CATEGORICAL_COLS]
    return data, cluster_scaled, cat_idx

def run_kproto(cluster_scaled, cat_idx, k):
    model = KPrototypes(n_clusters=k, init="Cao", n_init=10, max_iter=100, random_state=42)
    labels = model.fit_predict(cluster_scaled.to_numpy(), categorical=cat_idx)
    return model, labels

def profile_data(data):
    p = data.groupby("Cluster").agg(
        Customers=("customerID","count"),
        Avg_Tenure=("tenure","mean"),
        Avg_MonthlyCharges=("MonthlyCharges","mean"),
        Avg_TotalCharges=("TotalCharges","mean")
    ).round(2)
    p["Percentage"] = (p["Customers"]/len(data)*100).round(2)
    return p

def dist(data, col):
    return (pd.crosstab(data["Cluster"], data[col], normalize="index")*100).round(1)

def segment_name(data, c):
    d = data[data.Cluster == c]
    tenure, monthly = d.tenure.mean(), d.MonthlyCharges.mean()
    churn = d.Churn.eq("Yes").mean()*100
    contract = d.Contract.value_counts(normalize=True).idxmax()
    if tenure >= 50 and monthly >= 70:
        return "Pelanggan Loyal Bernilai Tinggi"
    if churn >= 35 and contract == "Month-to-month":
        return "Pelanggan Berisiko Churn"
    if tenure <= 25 and monthly < 70:
        return "Pelanggan Baru & Biaya Rendah"
    return "Pelanggan Menengah"

with st.sidebar:
    st.markdown("## 🌸 Telco Segmentation")
    st.caption("Customer segmentation dengan K-Prototypes")
    uploaded = st.file_uploader("Upload dataset Telco Customer Churn", type=["csv"])
    st.markdown("---")
    k = st.selectbox("Jumlah cluster (K)", [2,3,4,5,6], index=2)
    st.markdown("---")
    st.caption("Analisis Colab memilih K=4 berdasarkan Elbow Method.")

raw = load_data(uploaded)
if raw is None:
    st.markdown("""
    <div class="hero">
      <h1>🌷 Telco Customer Segmentation</h1>
      <p>Dashboard segmentasi pelanggan menggunakan <b>K-Prototypes</b>.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info("Dataset belum ditemukan. Upload CSV pada sidebar atau letakkan telco_churn.csv di repository.")
    st.stop()

missing = [c for c in REQUIRED_COLS if c not in raw.columns]
if missing:
    st.error("Kolom dataset belum sesuai: " + ", ".join(missing))
    st.stop()

with st.spinner("Membentuk segmentasi pelanggan..."):
    data, scaled, cat_idx = prepare_data(raw)
    _, labels = run_kproto(scaled, cat_idx, k)
    data = data.loc[scaled.index].copy()
    data["Cluster"] = labels
profile = profile_data(data)

st.markdown("""
<div class="hero">
  <h1>🌷 Telco Customer Segmentation</h1>
  <p>Mengenali karakteristik pelanggan berdasarkan layanan, kontrak, biaya, dan lama berlangganan menggunakan <b>K-Prototypes</b>.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">✨ Overview</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Ringkasan dataset dan hasil segmentasi.</div>', unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns(4)
for col,label,value in [
    (c1,"Total Customer",f"{len(data):,}"),
    (c2,"Jumlah Cluster",str(k)),
    (c3,"Avg Monthly Charges",f"${data.MonthlyCharges.mean():.2f}"),
    (c4,"Overall Churn Rate",f"{data.Churn.eq('Yes').mean()*100:.1f}%")
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="section-title">🎀 Cluster Distribution</div>', unsafe_allow_html=True)
a,b = st.columns([1.15,1])
with a:
    fig=px.bar(profile.reset_index(),x="Cluster",y="Customers",text="Customers",title="Jumlah Customer per Cluster",template="simple_white")
    fig.update_traces(marker_color="#ec4899",textposition="outside")
    fig.update_layout(title_font_color="#831843",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
with b:
    fig=px.pie(profile.reset_index(),names="Cluster",values="Customers",hole=.58,title="Proporsi Customer",template="simple_white")
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(title_font_color="#831843",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)

st.markdown('<div class="section-title">📋 Profil Setiap Cluster</div>', unsafe_allow_html=True)
show_profile=profile.rename(columns={
    "Customers":"Jumlah Customer","Percentage":"Persentase (%)",
    "Avg_Tenure":"Rata-rata Tenure","Avg_MonthlyCharges":"Rata-rata Monthly Charges",
    "Avg_TotalCharges":"Rata-rata Total Charges"})
st.dataframe(show_profile,use_container_width=True)

st.markdown('<div class="section-title">📊 Karakteristik Numerik</div>', unsafe_allow_html=True)
t1,t2,t3=st.tabs(["Tenure","Monthly Charges","Total Charges"])
for tab,y,title,desc in [
    (t1,"tenure","Distribusi Tenure per Cluster","Median tenure yang lebih tinggi menunjukkan pelanggan yang telah berlangganan lebih lama."),
    (t2,"MonthlyCharges","Distribusi Monthly Charges per Cluster","Perbedaan monthly charges menunjukkan adanya kelompok pelanggan dengan tingkat pengeluaran bulanan yang berbeda."),
    (t3,"TotalCharges","Distribusi Total Charges per Cluster","Total charges mencerminkan akumulasi biaya pelanggan selama masa berlangganan dan berkaitan dengan tenure serta biaya bulanan.")
]:
    with tab:
        fig=px.box(data,x="Cluster",y=y,points="outliers",title=title,template="simple_white")
        fig.update_traces(marker_color="#ec4899")
        fig.update_layout(title_font_color="#831843")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown(f'<div class="insight"><b>Interpretasi:</b> {desc}</div>',unsafe_allow_html=True)

st.markdown('<div class="section-title">💗 Karakteristik Layanan & Perilaku</div>', unsafe_allow_html=True)
tc,th=st.tabs(["Jenis Kontrak","Churn Rate"])
with tc:
    x=dist(data,"Contract").reset_index().melt(id_vars="Cluster",var_name="Contract",value_name="Percentage")
    fig=px.bar(x,x="Cluster",y="Percentage",color="Contract",text_auto=".1f",title="Jenis Kontrak pada Setiap Cluster",barmode="stack",template="simple_white")
    fig.update_layout(title_font_color="#831843",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="insight"><b>Interpretasi:</b> Dominasi month-to-month menunjukkan pelanggan lebih fleksibel berpindah layanan, sedangkan kontrak satu atau dua tahun menunjukkan komitmen yang lebih panjang.</div>',unsafe_allow_html=True)
with th:
    x=dist(data,"Churn").reset_index().melt(id_vars="Cluster",var_name="Churn",value_name="Percentage")
    fig=px.bar(x,x="Cluster",y="Percentage",color="Churn",text_auto=".1f",title="Churn Rate pada Setiap Cluster",barmode="stack",template="simple_white")
    fig.update_layout(title_font_color="#831843",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="insight"><b>Interpretasi:</b> Cluster dengan proporsi churn lebih tinggi perlu mendapat perhatian lebih besar dalam strategi retensi pelanggan.</div>',unsafe_allow_html=True)

st.markdown('<div class="section-title">🌸 Customer Segment Insights</div>',unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Interpretasi statistik diterjemahkan menjadi karakteristik pelanggan yang mudah dipahami.</div>',unsafe_allow_html=True)

for c in sorted(data.Cluster.unique()):
    d=data[data.Cluster==c]
    contract=d.Contract.value_counts(normalize=True).idxmax()
    contract_pct=d.Contract.value_counts(normalize=True).max()*100
    internet=d.InternetService.value_counts(normalize=True).idxmax()
    internet_pct=d.InternetService.value_counts(normalize=True).max()*100
    churn=d.Churn.eq("Yes").mean()*100
    st.markdown(f"""
    <div class="cluster-card">
      <div class="cluster-name">Cluster {c} — {segment_name(data,c)}</div>
      <div class="small">{len(d):,} customer • {len(d)/len(data)*100:.1f}% dari seluruh customer</div>
      <p style="color:#5f2342;line-height:1.7;">
      Rata-rata <b>tenure {d.tenure.mean():.1f} bulan</b>, monthly charges <b>${d.MonthlyCharges.mean():.2f}</b>,
      dan total charges <b>${d.TotalCharges.mean():.2f}</b>. Kontrak dominan adalah
      <b>{contract}</b> ({contract_pct:.1f}%), layanan internet dominan <b>{internet}</b>
      ({internet_pct:.1f}%), dengan churn sebesar <b>{churn:.1f}%</b>.
      </p>
    </div>
    """,unsafe_allow_html=True)

highest_churn=data.groupby("Cluster").Churn.apply(lambda x:(x=="Yes").mean()).idxmax()
highest_value=data.groupby("Cluster").TotalCharges.mean().idxmax()
st.markdown('<div class="section-title">💡 Kesimpulan Segmentasi</div>',unsafe_allow_html=True)
st.markdown(f"""
<div class="insight">
<b>Temuan utama:</b><br>
• Cluster dengan rata-rata <b>Total Charges</b> tertinggi adalah <b>Cluster {highest_value}</b> sehingga memiliki nilai transaksi kumulatif relatif tinggi.<br>
• Cluster dengan <b>churn rate</b> tertinggi adalah <b>Cluster {highest_churn}</b> sehingga dapat menjadi prioritas strategi retensi.<br>
• Perbedaan tenure, charges, kontrak, layanan internet, dan churn menunjukkan bahwa strategi pemasaran dan retensi dapat disesuaikan berdasarkan segmen.
</div>
""",unsafe_allow_html=True)

with st.expander("🔎 Lihat Metodologi"):
    st.markdown("""
    1. `customerID` tidak digunakan sebagai variabel clustering karena hanya identifier.
    2. `Churn` tidak digunakan untuk membentuk cluster, tetapi digunakan untuk profiling.
    3. `TotalCharges` dikonversi menjadi numerik dan nilai tidak valid dihapus.
    4. Variabel numerik distandardisasi menggunakan StandardScaler.
    5. Data numerik dan kategorik dikelompokkan menggunakan **K-Prototypes**.
    6. Analisis Colab menggunakan **Elbow Method** dan memilih K=4.
    7. Hasil cluster dianalisis berdasarkan ukuran cluster, tenure, charges, kontrak, layanan internet, dan churn.
    """)

st.markdown('<div class="footer">🌷 Telco Customer Segmentation Dashboard · K-Prototypes · Streamlit</div>',unsafe_allow_html=True)
