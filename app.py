import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from scipy.optimize import minimize

# Page configuration
st.set_page_config(
    page_title="1064nm 变焦倍率准直扩束系统设计器",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Theme selection at the top of the sidebar
st.sidebar.markdown("### 🎨 界面设计")
theme = st.sidebar.selectbox("切换色彩主题", ["暗黑科技 (Dark)", "明亮视界 (Light)"])

if theme == "暗黑科技 (Dark)":
    css_theme = """
    .stApp {
        background-color: #0d0f18;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #131622;
        border-right: 1px solid #1f293d;
    }
    .main-title {
        background: linear-gradient(135deg, #6366f1, #ec4899, #f43f5e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    .optics-card {
        background-color: #171b2c;
        border: 1px solid #272d47;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .optics-card h3 {
        margin-top: 0;
        color: #f1f5f9;
        font-size: 1.2rem;
        border-bottom: 1px solid #272d47;
        padding-bottom: 8px;
    }
    .status-ok {
        background-color: rgba(16, 185, 129, 0.1);
        border: 1px solid #10b981;
        color: #34d399;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    .status-warning {
        background-color: rgba(245, 158, 11, 0.1);
        border: 1px solid #f59e0b;
        color: #fbbf24;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    .status-error {
        background-color: rgba(239, 68, 68, 0.1);
        border: 1px solid #ef4444;
        color: #f87171;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #171b2c;
        border: 1px solid #272d47;
        border-radius: 10px;
        padding: 12px 15px;
        text-align: center;
    }
    div[data-testid="stMetricValue"] {
        color: #6366f1;
        font-weight: 700;
        font-size: 1.8rem !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
        font-size: 0.9rem !important;
    }
    """
    plotly_template = "plotly_dark"
    plotly_plot_bg = "#11131f"
    plotly_paper_bg = "#0d0f18"
    plotly_grid = "#1f2438"
    beam_color = "rgba(236, 72, 153, 0.8)"
    beam_fill = "rgba(236, 72, 153, 0.12)"
    annot_color_l1 = "#a5b4fc"
    annot_color_l2 = "#fca5a5"
    annot_color_l3 = "#6ee7b7"
else:
    css_theme = """
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #f1f5f9;
        border-right: 1px solid #e2e8f0;
    }
    .main-title {
        background: linear-gradient(135deg, #4f46e5, #d946ef, #f43f5e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .subtitle {
        color: #475569;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    .optics-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
    }
    .optics-card h3 {
        margin-top: 0;
        color: #0f172a;
        font-size: 1.2rem;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 8px;
    }
    .status-ok {
        background-color: rgba(16, 185, 129, 0.08);
        border: 1px solid #10b981;
        color: #059669;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    .status-warning {
        background-color: rgba(245, 158, 11, 0.08);
        border: 1px solid #f59e0b;
        color: #d97706;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    .status-error {
        background-color: rgba(239, 68, 68, 0.08);
        border: 1px solid #ef4444;
        color: #dc2626;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 15px;
        text-align: center;
    }
    div[data-testid="stMetricValue"] {
        color: #4f46e5;
        font-weight: 700;
        font-size: 1.8rem !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #475569;
        font-size: 0.9rem !important;
    }
    """
    plotly_template = "plotly"
    plotly_plot_bg = "#ffffff"
    plotly_paper_bg = "#f8fafc"
    plotly_grid = "#e2e8f0"
    beam_color = "rgba(79, 70, 229, 0.85)"
    beam_fill = "rgba(79, 70, 229, 0.15)"
    annot_color_l1 = "#4f46e5"
    annot_color_l2 = "#dc2626"
    annot_color_l3 = "#059669"

st.markdown(f"<style>{css_theme}</style>", unsafe_allow_html=True)

# Helper function: analytical geometric design formulas
def calc_geometric_distances(f1, f2, f3, M):
    """
    Calculate the L1-L2 and L2-L3 distances for a 3-lens afocal zoom system
    under thin-lens geometric optics.
    """
    d1 = f1 + f2 + M * (f1 * f2) / f3
    d2 = f2 + f3 + (1.0 / M) * (f2 * f3) / f1
    return d1, d2

# Helper function: physical optics optimizer using ABCD Gaussian beam propagation
def optimize_physical_distances(f1, f2, f3, w_in, w_target, wavelength, M2, d1_guess, d2_guess):
    """
    Optimize distances d1 and d2 to match target output beam waist size and flat wavefront.
    """
    lam_eff = M2 * wavelength
    z_R = np.pi * w_in**2 / lam_eff
    
    # Target inverse q parameter at L3 output: pure imaginary, matched to target waist size
    # 1/q_target = 0 - i * lam_eff / (pi * w_target^2)
    inv_q_target = -1j * lam_eff / (np.pi * w_target**2)
    
    def loss_func(x):
        d1, d2 = x
        q0 = 1j * z_R
        
        # ABCD propagation
        q1_after = 1.0 / (1.0 / q0 - 1.0 / f1)
        q2_before = q1_after + d1
        q2_after = 1.0 / (1.0 / q2_before - 1.0 / f2)
        q3_before = q2_after + d2
        q3_after = 1.0 / (1.0 / q3_before - 1.0 / f3)
        
        inv_q3 = 1.0 / q3_after
        # Loss is scaled to ensure Nelder-Mead can find the minimum effectively
        loss = (np.real(inv_q3))**2 + (np.imag(inv_q3) - np.imag(inv_q_target))**2
        return loss * 1e12
    
    # Use Nelder-Mead algorithm for robust local optimization
    res = minimize(loss_func, [d1_guess, d2_guess], method='Nelder-Mead', tol=1e-8)
    
    if res.success:
        return res.x[0], res.x[1], True
    else:
        return d1_guess, d2_guess, False

# Helper function: check for internal waists (focuses)
def check_internal_focus(f1, f2, d1, d2, w_in, wavelength, M2):
    """
    Find if the beam focuses to an internal waist in the L1-L2 or L2-L3 regions.
    Returns waist positions and a boolean warning flag.
    """
    lam_eff = M2 * wavelength
    z_R = np.pi * w_in**2 / lam_eff
    
    q0 = 1j * z_R
    q1_after = 1.0 / (1.0 / q0 - 1.0 / f1)
    
    # Waist in region 1 (between L1 and L2) is at -Re(q1_after) relative to L1
    z_w1 = -np.real(q1_after)
    focus_in_region1 = 0 < z_w1 < d1
    
    # Waist in region 2 (between L2 and L3) is at -Re(q2_after) relative to L2
    q2_before = q1_after + d1
    q2_after = 1.0 / (1.0 / q2_before - 1.0 / f2)
    z_w2 = -np.real(q2_after)
    focus_in_region2 = 0 < z_w2 < d2
    
    return focus_in_region1, focus_in_region2, z_w1, z_w2

# Helper function: calculate propagation profiles
def calculate_beam_profile(f1, f2, f3, d1, d2, w_in, wavelength, M2, z_after=300.0):
    lam_eff = M2 * wavelength
    z_R = np.pi * w_in**2 / lam_eff
    
    q0 = 1j * z_R
    q1_after = 1.0 / (1.0 / q0 - 1.0 / f1)
    
    # Region 1: L1 to L2
    z1 = np.linspace(0, d1, 300)
    q1_arr = q1_after + z1
    
    # Region 2: L2 to L3
    q2_before = q1_after + d1
    q2_after = 1.0 / (1.0 / q2_before - 1.0 / f2)
    z2 = np.linspace(0, d2, 300)
    q2_arr = q2_after + z2
    
    # Region 3: L3 onwards
    q3_before = q2_after + d2
    q3_after = 1.0 / (1.0 / q3_before - 1.0 / f3)
    z3 = np.linspace(0, z_after, 300)
    q3_arr = q3_after + z3
    
    # Combine coordinates (L1 is at z=0)
    z_coords = np.concatenate([z1, d1 + z2, d1 + d2 + z3])
    q_coords = np.concatenate([q1_arr, q2_arr, q3_arr])
    
    # Calculate radius w(z)
    w_coords = np.sqrt((lam_eff / np.pi) * (np.abs(q_coords)**2 / np.imag(q_coords)))
    
    # Region labels
    regions = (["L1-L2 区域"] * 300) + (["L2-L3 区域"] * 300) + (["自由传播区域"] * 300)
    
    return z_coords, w_coords, q3_after, regions

# --- Streamlit UI Layout ---

# Title header
st.markdown('<div class="main-title">1064nm 连续变焦准直扩束系统设计器</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">基于三透镜 PNP 伽利略构型的物理光学与几何光学混合设计系统</div>', unsafe_allow_html=True)

# Sidebar inputs
st.sidebar.markdown("### 📥 激光光源参数")
wavelength_nm = st.sidebar.number_input("波长 (nm)", min_value=200.0, max_value=2000.0, value=1064.0, step=1.0)
M2 = st.sidebar.number_input("光束质量因子 M²", min_value=1.0, max_value=10.0, value=2.0, step=0.1)
D_in = st.sidebar.number_input("输入光斑直径 (1/e² 直径, mm)", min_value=0.5, max_value=20.0, value=6.0, step=0.5)

wavelength_mm = wavelength_nm * 1e-6
w_in = D_in / 2.0

st.sidebar.markdown("### 🎯 目标输出参数")
D_out_target = st.sidebar.slider("目标输出光斑直径 (mm)", min_value=2.0, max_value=50.0, value=25.0, step=0.5)
M_target = D_out_target / D_in

st.sidebar.markdown("### 🔍 透镜组参数选择")
lens_preset = st.sidebar.selectbox(
    "透镜焦距配置预设",
    ["推荐配置 (f1=+150, f2=-25, f3=+300)", "大变焦比优化配置 (f1=+200, f2=-25, f3=+400)", "自定义焦距"]
)

if lens_preset == "推荐配置 (f1=+150, f2=-25, f3=+300)":
    f1, f2, f3 = 150.0, -25.0, 300.0
elif lens_preset == "大变焦比优化配置 (f1=+200, f2=-25, f3=+400)":
    f1, f2, f3 = 200.0, -25.0, 400.0
else:
    f1 = st.sidebar.number_input("透镜 L1 焦距 f1 (正透镜, mm)", value=150.0, step=10.0)
    f2 = st.sidebar.number_input("透镜 L2 焦距 f2 (负透镜, mm)", value=-25.0, step=5.0)
    f3 = st.sidebar.number_input("透镜 L3 焦距 f3 (正透镜, mm)", value=300.0, step=10.0)

st.sidebar.markdown("### ⚙️ 计算模式")
calc_mode = st.sidebar.radio(
    "距离计算与准直算法",
    ["物理光学 (Gaussian) 优化", "几何光学 (Thin-lens) 近似"]
)

st.sidebar.markdown("### 📊 绘图参数")
z_after = st.sidebar.slider("输出端传播绘图距离 (mm)", min_value=100, max_value=2000, value=500, step=50)

# Validate focal length signs for PNP
if f1 <= 0 or f2 >= 0 or f3 <= 0:
    st.error("❌ 输入焦距不符合 PNP (正-负-正) 结构！请确保 f1 > 0, f2 < 0, f3 > 0。")
    st.stop()

# --- Calculations ---
# 1. First calculate geometric guess
d1_geom, d2_geom = calc_geometric_distances(f1, f2, f3, M_target)

d1, d2 = d1_geom, d2_geom
opt_success = True

if calc_mode == "物理光学 (Gaussian) 优化":
    w_target = D_out_target / 2.0
    d1, d2, opt_success = optimize_physical_distances(f1, f2, f3, w_in, w_target, wavelength_mm, M2, d1_geom, d2_geom)

# Check physical layout feasibility
feasibility_error = False
if d1 <= 0:
    st.error(f"❌ 当前放大倍率 ({M_target:.2f}x) 下 d1 计算值为负 ({d1:.2f} mm)，L1 与 L2 发生机械相撞。请尝试减小目标直径或调整透镜焦距组！")
    feasibility_error = True
if d2 <= 0:
    st.error(f"❌ 当前放大倍率 ({M_target:.2f}x) 下 d2 计算值为负 ({d2:.2f} mm)，L2 与 L3 发生机械相撞。请尝试增大目标直径或调整透镜焦距组！")
    feasibility_error = True

if feasibility_error:
    st.stop()

# Calculate beam profile across the system
z_coords, w_coords, q_out, regions = calculate_beam_profile(f1, f2, f3, d1, d2, w_in, wavelength_mm, M2, z_after)
D_coords = 2.0 * w_coords  # Convert to diameter

# Get final output parameters from q_out
inv_q_out = 1.0 / q_out
R_out = 1.0 / np.real(inv_q_out) if np.real(inv_q_out) != 0 else np.inf
w_out_real = np.sqrt(-(M2 * wavelength_mm) / (np.pi * np.imag(inv_q_out)))
D_out_real = 2.0 * w_out_real

# Divergence angle half-width (mrad)
div_angle_half_mrad = (M2 * wavelength_mm / (np.pi * w_out_real)) * 1000.0

# 2. Check for internal waists
focus_r1, focus_r2, z_w1, z_w2 = check_internal_focus(f1, f2, d1, d2, w_in, wavelength_mm, M2)

# --- Display Top Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("透镜 L1 - L2 距离 (d1)", f"{d1:.3f} mm", help="几何光学初值: {:.3f} mm".format(d1_geom))
col2.metric("透镜 L2 - L3 距离 (d2)", f"{d2:.3f} mm", help="几何光学初值: {:.3f} mm".format(d2_geom))
col3.metric("透镜组总长度 (L1 至 L3)", f"{d1+d2:.3f} mm")
col4.metric("实际输出直径 (1/e²)", f"{D_out_real:.3f} mm", delta=f"{D_out_real - D_out_target:.3f} mm 偏差")

# --- Layout: Main Plot & Diagnostics ---
main_col, side_col = st.columns([8, 4])

with main_col:
    st.markdown("### 📈 光斑直径沿传播路径的变化曲线 (1/e²)")
    
    # Build Plotly Plot
    fig = go.Figure()
    
    # 1. Fill beam envelope area
    fig.add_trace(go.Scatter(
        x=z_coords,
        y=D_coords,
        mode='lines',
        line=dict(color=beam_color, width=2),
        name='上包络 (直径)',
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=z_coords,
        y=-D_coords,
        mode='lines',
        line=dict(color=beam_color, width=2),
        name='下包络 (直径)',
        fill='tonexty',
        fillcolor=beam_fill,  # Dynamic beam fill with transparency
        hoverinfo='skip'
    ))
    
    # Add an invisible line down the optical axis for hover tips
    fig.add_trace(go.Scatter(
        x=z_coords,
        y=np.zeros_like(z_coords),
        mode='markers',
        marker=dict(size=0, opacity=0),
        name='光束中心',
        text=[f"位置 z: {zc:.1f} mm<br>光斑直径: {dc:.3f} mm<br>区域: {reg}" for zc, dc, reg in zip(z_coords, D_coords, regions)],
        hoverinfo='text'
    ))
    
    # 2. Draw Lens indicators
    # L1 at z=0
    fig.add_shape(type="rect", x0=-2, y0=-D_in*1.5, x1=2, y1=D_in*1.5,
                  fillcolor="rgba(99, 102, 241, 0.4)", line=dict(color="#6366f1", width=1))
    fig.add_annotation(x=0, y=D_in*1.6, text="L1 (f=+150)", showarrow=False, font=dict(color=annot_color_l1, size=11))
    
    # L2 at z=d1
    fig.add_shape(type="rect", x0=d1-2, y0=-max(D_in, D_out_real)*0.8, x1=d1+2, y1=max(D_in, D_out_real)*0.8,
                  fillcolor="rgba(244, 63, 94, 0.4)", line=dict(color="#f43f5e", width=1))
    fig.add_annotation(x=d1, y=max(D_in, D_out_real)*0.9, text="L2 (f=-25)", showarrow=False, font=dict(color=annot_color_l2, size=11))
    
    # L3 at z=d1+d2
    fig.add_shape(type="rect", x0=d1+d2-3, y0=-D_out_real*1.2, x1=d1+d2+3, y1=D_out_real*1.2,
                  fillcolor="rgba(16, 185, 129, 0.4)", line=dict(color="#10b981", width=1))
    fig.add_annotation(x=d1+d2, y=D_out_real*1.3, text="L3 (f=+300)", showarrow=False, font=dict(color=annot_color_l3, size=11))
    
    # Layout configurations
    fig.update_layout(
        template=plotly_template,
        plot_bgcolor=plotly_plot_bg,
        paper_bgcolor=plotly_paper_bg,
        xaxis=dict(
            title="传播距离 z (mm)",
            gridcolor=plotly_grid,
            zerolinecolor=plotly_grid,
            showgrid=True
        ),
        yaxis=dict(
            title="光束垂直跨度 (mm)",
            gridcolor=plotly_grid,
            zerolinecolor=plotly_grid,
            showgrid=True
        ),
        showlegend=False,
        height=550,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    st.plotly_chart(fig, use_container_width=True)

with side_col:
    st.markdown("### 🔍 准直与系统安全诊断")
    
    # 1. Collimation state card
    st.markdown('<div class="optics-card">', unsafe_allow_html=True)
    st.markdown("<h3>🎯 输出光束物理参数</h3>", unsafe_allow_html=True)
    
    collimation_text = ""
    if np.abs(R_out) > 50000.0:  # Wavefront radius > 50m is considered highly collimated
        collimation_text = '<div class="status-ok">等效准直状态：近乎完美准直</div>'
    elif np.abs(R_out) > 10000.0:
        collimation_text = '<div class="status-ok">等效准直状态：准直良好</div>'
    else:
        collimation_text = '<div class="status-warning">等效准直状态：存在残余散焦</div>'
    
    st.markdown(collimation_text, unsafe_allow_html=True)
    st.markdown(f"""
    * **波前曲率半径 (R_out):** {R_out/1000.0:.2f} m {'(正，发散)' if R_out > 0 else '(负，收敛)' if R_out < np.inf else ''}
    * **输出半发散角 (θ_div):** {div_angle_half_mrad:.4f} mrad
    * **10米后理论光斑直径:** {2.0 * w_out_real * np.sqrt(1 + (10000.0 / (np.pi * w_out_real**2 / (M2 * wavelength_mm)))**2):.3f} mm
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # 2. Safety Card (Internal Focus Check)
    st.markdown('<div class="optics-card">', unsafe_allow_html=True)
    st.markdown("<h3>⚡ 高功率激光安全诊断</h3>", unsafe_allow_html=True)
    
    if focus_r1 or focus_r2:
        focus_locs = []
        if focus_r1:
            focus_locs.append(f"L1-L2 区域 (z = {z_w1:.1f} mm)")
        if focus_r2:
            focus_locs.append(f"L2-L3 区域 (z = {d1 + z_w2:.1f} mm)")
        
        st.markdown(f'<div class="status-error">⚠️ 警告：检测到内部焦点</div>', unsafe_allow_html=True)
        st.markdown(f"""
        **焦点位置:** {", ".join(focus_locs)}
        
        **高能击穿风险！** 1064nm 脉冲或高功率激光在此处会汇聚到极小体积，极易击穿空气或损坏玻璃膜层。**请谨慎使用，或增大透镜焦距！**
        """)
    else:
        st.markdown('<div class="status-ok">✅ 安全：未检测到内部物理焦点</div>', unsafe_allow_html=True)
        st.markdown("""
        光束在透镜组之间保持会聚但未汇聚至焦点的状态（或发散状态），符合**伽利略无焦点**防击穿设计安全规范。
        """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # 3. Aperture Check Card
    st.markdown('<div class="optics-card">', unsafe_allow_html=True)
    st.markdown("<h3>📏 机械孔径推荐</h3>", unsafe_allow_html=True)
    
    # Beam diameter at each lens
    beam_dia_l1 = D_in
    # Propagate to L2
    q0 = 1j * (np.pi * w_in**2 / (M2 * wavelength_mm))
    q1_after = 1.0 / (1.0 / q0 - 1.0 / f1)
    q2_before = q1_after + d1
    beam_dia_l2 = 2.0 * np.sqrt((M2 * wavelength_mm / np.pi) * (np.abs(q2_before)**2 / np.imag(q2_before)))
    beam_dia_l3 = D_out_real
    
    # Rule of thumb: lens clear aperture should be at least 1.5x to 2x the 1/e2 beam diameter to avoid diffraction rings (clipping)
    aperture_l1 = max(25.4, beam_dia_l1 * 1.5)
    aperture_l2 = max(25.4, beam_dia_l2 * 1.5)
    aperture_l3 = max(25.4, beam_dia_l3 * 1.5)
    
    st.markdown(f"""
    为避免产生边缘衍射环并保持高光束质量，推荐的透镜**通光孔径 (Clear Aperture)**：
    * **透镜 L1 (z=0):** 需 ≥ **{aperture_l1:.1f} mm** (标准 1英寸透镜即可)
    * **透镜 L2 (z={d1:.1f}):** 需 ≥ **{aperture_l2:.1f} mm** (标准 1英寸透镜即可)
    * **透镜 L3 (z={d1+d2:.1f}):** 需 ≥ **{aperture_l3:.1f} mm** (当前尺寸建议: **{aperture_l3/25.4:.1f} 英寸**透镜)
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# --- Tabs for lookup table, lab guide and presets explanation ---
tab_table, tab_guide, tab_theory = st.tabs(["📋 实验调节查找表", "🛠️ 实验对准与调试指南", "💡 物理变焦设计原理"])

with tab_table:
    st.markdown("### 🔍 连续变焦位置调节对照表 (L1 固定在 z = 0)")
    st.write("实验调试时，您可以直接参考以下表格来设定各透镜的相对距离。表格提供可供下载的 CSV 格式。")
    
    # Generate list of target sizes from 2mm to 50mm
    d_outs = np.linspace(2.0, 50.0, 25)
    table_data = []
    
    for D_out in d_outs:
        m = D_out / D_in
        # Geometric guess
        d1_g, d2_g = calc_geometric_distances(f1, f2, f3, m)
        
        # Optimize if selected
        if calc_mode == "物理光学 (Gaussian) 优化":
            d1_opt, d2_opt, success = optimize_physical_distances(f1, f2, f3, w_in, D_out/2.0, wavelength_mm, M2, d1_g, d2_g)
            if success and d1_opt > 0 and d2_opt > 0:
                d1_val, d2_val = d1_opt, d2_opt
            else:
                d1_val, d2_val = d1_g, d2_g
        else:
            d1_val, d2_val = d1_g, d2_g
            
        # Verify output state
        if d1_val > 0 and d2_val > 0:
            q0 = 1j * (np.pi * w_in**2 / (M2 * wavelength_mm))
            q1_after = 1.0 / (1.0 / q0 - 1.0 / f1)
            q2_before = q1_after + d1_val
            q2_after = 1.0 / (1.0 / q2_before - 1.0 / f2)
            q3_before = q2_after + d2_val
            q3_after = 1.0 / (1.0 / q3_before - 1.0 / f3)
            inv_q3 = 1.0 / q3_after
            r_val = 1.0 / np.real(inv_q3) if np.real(inv_q3) != 0 else np.inf
            w_val = np.sqrt(-(M2 * wavelength_mm) / (np.pi * np.imag(inv_q3)))
            
            table_data.append({
                "目标光斑直径 (mm)": round(D_out, 2),
                "变焦倍率 M": round(m, 2),
                "d1 (L1-L2 距离, mm)": round(d1_val, 3),
                "d2 (L2-L3 距离, mm)": round(d2_val, 3),
                "透镜组总长 L1-L3 (mm)": round(d1_val + d2_val, 3),
                "实际波前曲率半径 R (m)": round(r_val/1000.0, 2) if np.abs(r_val) < 1e9 else "∞"
            })
            
    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True)
    
    # Download link
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 下载 CSV 实验对照表",
        data=csv,
        file_name="beam_expander_lookup_table.csv",
        mime="text/csv"
    )

with tab_guide:
    st.markdown("""
    ### 🛠️ 变焦扩束透镜组实验调试与对准指南
    
    在实验室中搭建和调节 3 透镜变焦系统时，由于有 **两个自由度 (d1 和 d2)**，如果调节不当，容易造成输出光束虽然直径符合要求，但其实是处于**发散**或**会聚**状态，而非完美**准直**。以下是推荐的专业调试步骤：
    
    #### 1. 共轴对准 (Coaxial Alignment) - 最关键的第一步
    变焦扩束系统对透镜的偏心和倾斜极其敏感，必须优先保证共轴：
    - **双光阑法**：在导轨前后放置两个准直小孔光阑（Iris），调节激光源或导轨，使未放置透镜时的激光束能完美穿过两个小孔。
    - **中心反射法**：依次放入透镜 L1、L2、L3，调节透镜的俯仰和偏摆，使得透镜表面的反射回光正好返回到激光器出光口中心。
    
    #### 2. 定标导轨零点与位移安装
    - **L1 固定**：将透镜 L1 固定在导轨的始端（设 $z = 0$ 处）。
    - **L2 和 L3 移动平台**：L2 和 L3 应该分别安装在带精密刻度的线性位移台（如高精度滑块或千分尺千分滑台）上。
    - **初始位置标定**：使用游标卡尺精确测量 L1 镜片中心到 L2 镜片中心的距离，记为 $d_1$，以此作为移动台的零点基准。
    
    #### 3. 准直状态的实验检测方法
    为了确保在改变 $d_1$ 和 $d_2$ 变焦时输出仍是高度准直的，可以采用以下三种检测方法之一：
    
    * **方法 A：剪切干涉仪法 (Shear Plate Interferometer) - ⭐️ 推荐，最精准**
      - 将剪切干涉仪放置在 L3 的出射光路中。
      - 观察屏幕上的干涉条纹。如果条纹与参考线**平行**，代表波前是平面的，光束完美准直。
      - 如果条纹倾斜，说明光束存在发散或收敛。微调 $d_2$ 直至条纹完全平行。
      
    * **方法 B：双光斑测量法 (Two-Spot Method) - 简便易行**
      - 在 L3 出口外约 $0.5\\text{ m}$ 处和较远距离（如 $5\\text{ m} \\sim 10\\text{ m}$）处放置光斑分析仪（Beam Profiler）或使用感光纸测量光斑直径。
      - 计算两处的光斑尺寸偏差。若两处直径完全一致，则代表光束已完成准直。
      
    * **方法 C：长焦透镜聚焦法**
      - 在出射光路放置一块焦距较长（如 $f = 1000\\text{ mm}$）的消色差正透镜。
      - 用光斑分析仪寻找该透镜的物理焦点（光斑最小处）。
      - 测得焦点处的光斑尺寸 $w_f$。如果 $w_f$ 符合理论值 $w_f = \\frac{M^2 \\lambda f}{\\pi w_{out}}$，说明入射光斑是高度准直的。
    """)

with tab_theory:
    st.markdown(r"""
    ### 💡 3-透镜 Galilean 变焦系统物理设计原理
    
    #### 1. 变焦公式的数学推导
    在几何光学薄透镜近似下，一个 3-透镜系统要实现**阿焦（Afocal）准直状态**，其总的 ABCD 矩阵中的 $C$ 元素必须为 0：
    $$
    C_{tot} = 0
    $$
    并且其光斑尺寸放大倍率 $M$ 等于 ABCD 矩阵中的 $A$ 元素：
    $$
    A_{tot} = M
    $$
    通过对薄透镜矩阵和自由传播矩阵的级联相乘，我们可以得到关于两个透镜间隔 $d_1$ 和 $d_2$ 的解析联立方程。解此方程可得极其优雅的解析解：
    $$
    d_1 = f_1 + f_2 + M \frac{f_1 f_2}{f_3}
    $$
    $$
    d_2 = f_2 + f_3 + \frac{1}{M} \frac{f_2 f_3}{f_1}
    $$
    
    #### 2. PNP 构型的优越性
    在 1064nm 等高功率红外激光器中，若使用包含内部焦点的系统（如 Kepler 构型，使用两个正透镜），在焦点处由于极高的光强很容易击穿空气产生等离子体，或损伤镜片膜层。
    
    我们采用的 **PNP（正-负-正）构型** 属于广义的伽利略系统：
    - **L1** ($f_1 > 0$) 汇聚入射光。
    - **L2** ($f_2 < 0$) 在光束到达 L1 的焦点之前将其截断，并将光束强行发散出去。
    - **L3** ($f_3 > 0$) 将这一发散光束重新准直输出。
    
    由于 $d_1 < f_1$，光束在内部**从未真正到达过物理焦点**，保证了高能量的安全性。
    
    #### 3. 为什么需要“物理光学优化”？
    几何光学假设波长 $\lambda \to 0$，不考虑衍射。然而，当输出光斑调节到较小尺寸（如 2mm）时，光束自身的发散角较大（Rayleigh 距离较短，约 1.5 米）。在经过 L2 和 L3 之间的传播时，衍射效应对光束尺寸 and 波前的改变已经无法忽略。
    
    - **几何解析计算**：在输出光斑较小时，出射光束可能存在微弱的发散，且实际光斑尺寸偏离设定值。
    - **物理光学优化**：利用 **$M^2$ 修正的 ABCD 矩阵元定律**，利用复光束参数 $q$。我们通过数值方法对 $d_1, d_2$ 进行微调，补偿了因衍射产生的相位偏差，使得输出端的波前绝对平坦（$R \to \infty$），实现了真正的“衍射极限级准直”。
    """)
