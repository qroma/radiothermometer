import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==========================================
# 1. Швидкий алгоритм ADEV O(N) з кумулятивними сумами
# ==========================================
def overlapping_allan_deviation_fast(y, m_values):
    N = len(y)
    adev = []
    C = np.concatenate(([0.0], np.cumsum(y)))

    for m in m_values:
        if 2 * m > N:
            break
        y_bar = (C[m:] - C[:-m]) / m
        diff = y_bar[m:] - y_bar[:-m]
        avar = np.sum(diff**2) / (2 * len(diff))
        adev.append(np.sqrt(avar))

    return np.array(adev)

# ==========================================
# 2. Параметри системи (узгоджено з розд. 2.3.3 та 3.1)
# ==========================================
fs = 200                # Частота комутації схеми Дікке (200 Гц)
tau_0 = 1 / fs          # Базовий період (5 мс)
N = 120 * fs            # Вибірка за 120 секунд (24 000 відліків)
S = 0.05                # Крутизна перетворення (В/К)
dT_dop = 0.2            # Допустима похибка (0.2 °C)

# Фізичний рівень білого шуму приймача за формулою (2.27):
# sigma_T0 = 2 * T_sys / sqrt(B * tau_0)
T_sys = 430.0           # Шумова температура системи (T_ant=310 К + T_rec=120 К)
B = 300e6               # Смуга пропускання (300 МГц)
sigma_T0 = 2 * T_sys / np.sqrt(B * tau_0)   # ≈ 0.702 °C за 5 мс
sigma_V0 = sigma_T0 * S                     # ≈ 0.0351 В

# Октавний набір m (1, 2, 4, ... до 2048 -> tau до 10.24 с)
m_max = N // 10
m_values = np.array([2**i for i in range(int(np.log2(m_max)) + 1)])
tau_values = m_values * tau_0

# ==========================================
# 3. Генерація сигналів (Білий тепловий шум + тепловий дрейф)
# ==========================================
np.random.seed(42)
white_noise = np.random.normal(0, sigma_V0, N)

# 3.1 Без компенсації (сильний дрейф / нестаціонарний тепловий режим)
drift_uncomp = np.cumsum(np.random.normal(0, 0.075 * S, N))
sig_uncomp = white_noise + drift_uncomp

# 3.2 З базовою компенсацією асиметрії (залишковий помірний дрейф)
drift_comp = np.cumsum(np.random.normal(0, 0.012 * S, N))
sig_comp = white_noise + drift_comp

# 3.3 З лінійною інтерполяцією (2.3.4) (малий залишковий дрейф)
drift_interp = np.cumsum(np.random.normal(0, 0.0025 * S, N))
sig_interp = white_noise + drift_interp

# ==========================================
# 4. Обчислення ADEV та перехід до °C
# ==========================================
sigT_uncomp = overlapping_allan_deviation_fast(sig_uncomp, m_values) / S
sigT_comp = overlapping_allan_deviation_fast(sig_comp, m_values) / S
sigT_interp = overlapping_allan_deviation_fast(sig_interp, m_values) / S

# Теоретична асимптота білого шуму: 2*T_sys / sqrt(B * tau)
white_asymptote = 2 * T_sys / np.sqrt(B * tau_values)

# ==========================================
# 5. Пошук tau_opt та перевірка критерію готовності
# ==========================================
def analyze_stability(sigT, name):
    idx_min = np.argmin(sigT)
    tau_opt = tau_values[idx_min]
    min_val = sigT[idx_min]
    is_ready = min_val <= dT_dop
    # Значення похибки при фіксованому tau ≈ 5 с (m = 1024 -> 5.12 с)
    idx_5s = np.argmin(np.abs(tau_values - 5.0))
    val_5s = sigT[idx_5s]
    print(f"[{name}] tau_opt = {tau_opt:.2f} с | min sigma_T = {min_val:.3f} °C | "
          f"при tau={tau_values[idx_5s]:.2f} с: {val_5s:.3f} °C | "
          f"Готовність: {'ТАК' if is_ready else 'НІ (заблоковано)'}")
    return tau_opt, min_val, is_ready

print("=== РЕЗУЛЬТАТИ АНАЛІЗУ СТАБІЛЬНОСТІ ===")
opt_u_t, opt_u_v, _ = analyze_stability(sigT_uncomp, "Без компенсації")
opt_c_t, opt_c_v, _ = analyze_stability(sigT_comp, "З компенсацією")
opt_i_t, opt_i_v, _ = analyze_stability(sigT_interp, "З інтерполяцією")

# ==========================================
# 6. Побудова графіка
# ==========================================
plt.figure(figsize=(10, 6))

plt.loglog(tau_values, white_asymptote, '--', color='gray', linewidth=1.2,
           label=r'Білий шум: $2T_{sys}/\sqrt{B\tau}$ (теорія)')
plt.loglog(tau_values, sigT_uncomp, 'r.-', label='Без компенсації асиметрії')
plt.loglog(tau_values, sigT_comp, 'b.-', label='З компенсацією асиметрії')
plt.loglog(tau_values, sigT_interp, 'g.-', label='З лінійною інтерполяцією (2.3.4)')

plt.axhline(y=dT_dop, color='k', linestyle='--', linewidth=1.5,
            label=rf'Допустима похибка ($\Delta T_{{доп}}$ = {dT_dop} °C)')

plt.plot(opt_u_t, opt_u_v, 'ro', markersize=8)
plt.plot(opt_c_t, opt_c_v, 'bo', markersize=8)
plt.plot(opt_i_t, opt_i_v, 'go', markersize=8)

ax = plt.gca()
formatter = ticker.FuncFormatter(lambda x, pos: f"{x:g}")
ax.xaxis.set_major_formatter(formatter)
ax.yaxis.set_major_formatter(formatter)
ax.set_xticks([0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10])
ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])

plt.title('Адаптивний вибір часу інтегрування на основі девіації Аллана', fontsize=14)
plt.xlabel(r'Час інтегрування $\tau$, с', fontsize=12)
plt.ylabel(r'Флуктуаційна чутливість $\sigma_T(\tau)$, °C', fontsize=12)
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.show()