from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==========================================
# 1. Швидкий алгоритм ADEV O(N) з кумулятивними сумами
#
# ==========================================
def overlapping_allan_deviation_fast(y, m_values):
    N = len(y)
    adev = []

    # Масив кумулятивних сум: C[j] = sum(y[0...j-1])
    C = np.concatenate(([0], np.cumsum(y)))

    for m in m_values:
        if 2 * m > N:
            break

        # Обчислення ковзного середнього за одну операцію: (C[i+m] - C[i]) / m
        y_bar = (C[m:] - C[:-m]) / m

        # Різниця між суміжними інтервалами усереднення
        diff = y_bar[m:] - y_bar[:-m]

        # Варіація Аллана
        avar = np.sum(diff**2) / (2 * len(diff))
        adev.append(np.sqrt(avar))

    return np.array(adev)

# ==========================================
# 2. Параметри системи (як у реальному радіотермометрі)
# ==========================================
fs = 1000               # Базова частота відліків різницевого сигналу (1 кГц)
tau_0 = 1 / fs          # Базовий період (1 мс)
N = 60 * fs             # Вибірка за 60 секунд (60 000 відліків)
S = 0.05                # Крутизна перетворення (В/К)
dT_dop = 0.2            # Допустима похибка (0.2 °C)

# Генерація октавного набору m (1, 2, 4, 8 ... m_max)
m_max = N // 10         # Мінімум 10 незалежних інтервалів
m_values = np.array([2**i for i in range(int(np.log2(m_max)) + 1)])
tau_values = m_values * tau_0

# ==========================================
# 3. Генерація синтетичних сигналів (Білий шум + Дрейф 1/f)
# ==========================================
np.random.seed(42)
white_noise = np.random.normal(0, 0.015, N) # Тепловий шум

# 3.1 Без компенсації (Сильний дрейф нуля)
drift_uncomp = np.cumsum(np.random.normal(0, 0.0002, N))
sig_uncomp = white_noise + drift_uncomp

# 3.2 З простою компенсацією асиметрії (Дрейф зменшено)
drift_comp = np.cumsum(np.random.normal(0, 0.00005, N))
sig_comp = white_noise + drift_comp

# 3.3 З інтерполяцією коефіцієнта (Ідеальна стабільність)
drift_interp = np.cumsum(np.random.normal(0, 0.00001, N))
sig_interp = white_noise + drift_interp

# ==========================================
# 4. Обчислення ADEV та перехід до °C
# ==========================================
adev_uncomp = overlapping_allan_deviation_fast(sig_uncomp, m_values)
adev_comp = overlapping_allan_deviation_fast(sig_comp, m_values)
adev_interp = overlapping_allan_deviation_fast(sig_interp, m_values)

# Перехід від Вольт до градусів Цельсія (σ_T = σ_A / S)
sigT_uncomp = adev_uncomp / S
sigT_comp = adev_comp / S
sigT_interp = adev_interp / S

# ==========================================
# 5. Логіка пошуку tau_opt та перевірки готовності (Крок 3 та 5)
# ==========================================
def analyze_stability(sigT, name):
    idx_min = np.argmin(sigT)
    tau_opt = tau_values[idx_min]
    min_val = sigT[idx_min]
    is_ready = min_val <= dT_dop
    print(f"[{name}] Оптимальний час tau_opt = {tau_opt:.2f} с")
    print(f"[{name}] Досягнута точність = {min_val:.3f} °C")
    print(f"[{name}] Готовність до вимірювання: {'ТАК' if is_ready else 'НІ (заблоковано)'}\n")
    return tau_opt, min_val, is_ready

print("=== РЕЗУЛЬТАТИ АНАЛІЗУ СТАБІЛЬНОСТІ ===")
opt_u_t, opt_u_v, _ = analyze_stability(sigT_uncomp, "Без компенсації")
opt_c_t, opt_c_v, _ = analyze_stability(sigT_comp, "З компенсацією")
opt_i_t, opt_i_v, _ = analyze_stability(sigT_interp, "З інтерполяцією")


# ==========================================
# 6. Побудова графіка
# ==========================================
plt.figure(figsize=(10, 6))

plt.loglog(tau_values, sigT_uncomp, 'r.-', label='Без компенсації асиметрії')
plt.loglog(tau_values, sigT_comp, 'b.-', label='З компенсацією асиметрії')
plt.loglog(tau_values, sigT_interp, 'g.-', label='З лінійною інтерполяцією (2.3.4)')

# Лінія допустимої похибки (dT_dop = 0.2 °C)
plt.axhline(y=dT_dop, color='k', linestyle='--', linewidth=1.5, label=f'Допустима похибка ($\Delta T_{{доп}}$ = {dT_dop} °C)')

# Відмітки мінімумів (tau_opt)
plt.plot(opt_u_t, opt_u_v, 'ro', markersize=8)
plt.plot(opt_c_t, opt_c_v, 'bo', markersize=8)
plt.plot(opt_i_t, opt_i_v, 'go', markersize=8)

ax = plt.gca()

formatter = ticker.FuncFormatter(lambda x, pos: f"{x:g}")
ax.xaxis.set_major_formatter(formatter)
ax.yaxis.set_major_formatter(formatter)

ax.set_xticks([0.01, 0.1, 1, 2, 4, 10])
ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1])
# -----------------------------------------------------------

plt.title('Адаптивний вибір часу інтегрування на основі девіації Аллана', fontsize=14)
plt.xlabel('Час інтегрування $\\tau$, с', fontsize=12)
plt.ylabel('Флуктуаційна чутливість $\\sigma_T(\\tau)$, °C', fontsize=12)
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()

plt.show()