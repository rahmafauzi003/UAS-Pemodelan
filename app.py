import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# =========================
# Config
# =========================
DATA_PATH = "Global temperature.csv"

st.set_page_config(page_title="ODE Suhu Global (RK4)", layout="centered")

# =========================
# ODE Model + RK4
# dT/dt = k(a + b t - T)
# =========================
def rhs_temp(t, T, a, b, k):
    return k * (a + b*t - T)

def rk4_step(f, t, y, h, a, b, k):
    k1 = f(t, y, a, b, k)
    k2 = f(t + h/2, y + h*k1/2, a, b, k)
    k3 = f(t + h/2, y + h*k2/2, a, b, k)
    k4 = f(t + h,   y + h*k3,   a, b, k)
    return y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)

def simulate_T(t_obs, T0, a, b, k, dt=0.02):
    """
    Simulasi ODE pada grid rapat lalu interpolasi ke t_obs.
    dt=0.02 tahun ~ 7.3 hari (cukup halus untuk data bulanan).
    """
    t_min, t_max = float(np.min(t_obs)), float(np.max(t_obs))
    t_grid = np.arange(t_min, t_max + dt, dt)

    T_grid = np.zeros_like(t_grid, dtype=float)
    T_grid[0] = T0

    for i in range(1, len(t_grid)):
        T_grid[i] = rk4_step(rhs_temp, t_grid[i-1], T_grid[i-1], dt, a, b, k)

    return np.interp(t_obs, t_grid, T_grid)

# =========================
# Data loading
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    # parsing numeric
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["land"] = pd.to_numeric(df["land"], errors="coerce")
    df["station"] = pd.to_numeric(df["station"], errors="coerce")
    df = df.dropna().sort_values("time").reset_index(drop=True)
    return df

# =========================
# Fitting
# =========================
@st.cache_data
def fit_params(t_rel, T, T0):
    """
    Fit parameter a, b, k pada data train (90% pertama).
    Return: (a_hat, b_hat, k_hat, rmse_test)
    """
    n = len(t_rel)
    n_test = max(1, int(0.10 * n))
    t_train, T_train = t_rel[:-n_test], T[:-n_test]
    t_test,  T_test  = t_rel[-n_test:], T[-n_test:]

    def loss(theta):
        a, b, k = theta
        if k <= 0:
            return 1e30
        if abs(a) > 5:
            return 1e30
        if abs(b) > 0.2:
            return 1e30

        pred = simulate_T(t_train, T0, a, b, k, dt=0.02)
        return np.mean((pred - T_train) ** 2)

    # initial guess
    a0 = float(T_train[0])
    b0 = 0.002
    k0 = 0.5

    bounds = [
        (-2.0, 2.0),        # a
        (-0.02, 0.02),      # b (trend per year)
        (1e-4, 5.0)         # k
    ]

    res = minimize(loss, x0=np.array([a0, b0, k0]), bounds=bounds)
    a_hat, b_hat, k_hat = [float(x) for x in res.x]

    # test RMSE
    T_fit_test = simulate_T(t_test, T0, a_hat, b_hat, k_hat, dt=0.02)
    rmse_test = float(np.sqrt(np.mean((T_fit_test - T_test) ** 2)))

    return a_hat, b_hat, k_hat, rmse_test, bool(res.success)

# =========================
# UI
# =========================
st.title("Perubahan Iklim — Simulasi Anomali Suhu (ODE + RK4)")
st.write("Model: dT/dt = k(a + b·t - T). Data: time, land, station.")

df = load_data()

series = st.selectbox("Pilih time series", ["land", "station"], index=0)
t = df["time"].values.astype(float)
T = df[series].values.astype(float)

# waktu relatif
t0 = float(t.min())
t_rel = t - t0
T0 = float(T[0])

a_hat, b_hat, k_hat, rmse_fit, ok = fit_params(t_rel, T, T0)

st.caption(
    f"Default (hasil fitting): a={a_hat:.4f}, b={b_hat:.6f} per tahun, k={k_hat:.4f} | RMSE test={rmse_fit:.4f} | success={ok}"
)

st.subheader("What-if (ubah parameter)")

a = st.slider("a (baseline equilibrium)", min_value=-2.0, max_value=2.0, value=float(a_hat), step=0.0005)
b = st.slider("b (trend equilibrium per year)", min_value=-0.02, max_value=0.02, value=float(b_hat), step=0.00001)
k = st.slider("k (response rate per year)", min_value=0.0001, max_value=5.0, value=float(k_hat), step=0.0001)

T_sim = simulate_T(t_rel, T0, a, b, k, dt=0.02)
rmse_all = float(np.sqrt(np.mean((T_sim - T) ** 2)))

st.write(f"RMSE terhadap seluruh data (current sliders): **{rmse_all:.4f}**")

# Plot
fig = plt.figure()
plt.plot(t, T, label="Data", linewidth=1)
plt.plot(t, T_sim, label="Simulasi (RK4)", linewidth=2)
plt.title(f"Data vs Simulasi — {series}")
plt.xlabel("Year (decimal)")
plt.ylabel("Temperature Anomaly")
plt.legend()
st.pyplot(fig)

# Residual
show_res = st.checkbox("Tampilkan residual (Data - Simulasi)", value=False)
if show_res:
    residual = T - T_sim
    fig2 = plt.figure()
    plt.plot(t, residual, linewidth=1)
    plt.axhline(0, linewidth=1)
    plt.title("Residual (Data - Simulasi)")
    plt.xlabel("Year (decimal)")
    plt.ylabel("Residual")
    st.pyplot(fig2)


