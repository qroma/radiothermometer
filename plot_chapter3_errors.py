"""Generate updated Figures 3.5 and 3.6 for Section 3.5 with JCGM 101:2008 Monte Carlo check."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
N_MC = 200_000
SEED = 42


def simulate_mode(
    rng: np.random.Generator,
    u_track: float,
    u_quant: float,
    u_gamma: float,
    u_cal: float,
    u_rj: float = 0.0,
) -> dict[str, float]:
    """Compare analytical RSS (GUM) with Monte Carlo propagation (JCGM 101:2008)."""
    # Analytical RSS
    u_rss = float(np.sqrt(u_track**2 + u_quant**2 + u_gamma**2 + u_cal**2 + u_rj**2))

    # Monte Carlo: normal for noise/drift, uniform [-a, +a] (a = u * sqrt(3)) for bounded terms
    e_track = rng.normal(0.0, u_track, N_MC)
    e_quant = rng.uniform(-u_quant * np.sqrt(3.0), u_quant * np.sqrt(3.0), N_MC)
    e_gamma = rng.uniform(-u_gamma * np.sqrt(3.0), u_gamma * np.sqrt(3.0), N_MC)
    e_cal = rng.uniform(-u_cal * np.sqrt(3.0), u_cal * np.sqrt(3.0), N_MC)
    e_rj = (
        rng.uniform(-u_rj * np.sqrt(3.0), u_rj * np.sqrt(3.0), N_MC)
        if u_rj > 0.0
        else 0.0
    )

    total = e_track + e_quant + e_gamma + e_cal + e_rj
    u_mc = float(np.std(total, ddof=1))
    q_low, q_high = np.percentile(total, [2.5, 97.5])
    u95_quantile = float((q_high - q_low) / 2.0)

    return {
        "u_rss": u_rss,
        "U95_rss_k2": 2.0 * u_rss,
        "u_mc": u_mc,
        "U95_mc_k2": 2.0 * u_mc,
        "U95_mc_q95": u95_quantile,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)

    modes = {
        "Базова схема Дікке\n(без компенсації,\n12-біт АЦП)": simulate_mode(
            rng, u_track=0.21, u_quant=0.44, u_gamma=0.346, u_cal=0.150, u_rj=0.018
        ),
        "Розроблений комплекс\n(режим фіксації κ)": simulate_mode(
            rng, u_track=0.13, u_quant=0.005, u_gamma=0.046, u_cal=0.035, u_rj=0.0005
        ),
        "Розроблений комплекс\n(лінійна інтерполяція κ(t))": simulate_mode(
            rng, u_track=0.07, u_quant=0.005, u_gamma=0.046, u_cal=0.035, u_rj=0.0005
        ),
    }

    print(f"=== Звірка бюджету невизначеності: GUM (RSS) vs Monte Carlo (N={N_MC:,}) ===")
    for name, res in modes.items():
        short_name = name.replace("\n", " ")
        print(
            f"{short_name}:\n"
            f"  u_c:   RSS = {res['u_rss']:.4f} °C | MC = {res['u_mc']:.4f} °C\n"
            f"  U_0.95 (k=2): RSS = ±{res['U95_rss_k2']:.3f} °C | MC = ±{res['U95_mc_k2']:.3f} °C "
            f"| 95% квантиль (JCGM 101) = ±{res['U95_mc_q95']:.3f} °C"
        )

    # --- Figure 3.5: Expanded uncertainty U_0.95 (k=2) comparison ---
    labels_35 = list(modes.keys())
    u95_vals = [res["U95_mc_k2"] for res in modes.values()]
    colors_35 = ["#c0392b", "#2980b9", "#27ae60"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    bars = ax.bar(
        labels_35,
        u95_vals,
        width=0.52,
        color=colors_35,
        edgecolor="#1a1a1a",
        linewidth=0.9,
    )
    ax.set_yscale("log")
    ax.set_ylim(0.08, 2.2)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax.set_yticklabels(["0,1", "0,2", "0,5", "1,0", "2,0"])
    ax.axhline(
        0.20,
        color="#111111",
        linestyle="--",
        linewidth=1.4,
        label="Клінічний поріг (±0,20 °C)",
    )
    ax.set_ylabel("Розширена невизначеність $U_{0,95}$ ($k=2$), °C", fontsize=10.5)
    ax.set_title(
        "Порівняння розрахункової розширеної похибки вимірювання\n"
        f"(Монте-Карло, N = {N_MC:,})".replace(",", " "),
        fontsize=11.2,
    )
    ax.grid(True, which="both", axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, u95_vals):
        txt = f"±{val:.1f} °C" if val >= 1.0 else f"±{val:.2f} °C"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.09,
            txt.replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_3_5_updated.png")
    plt.close(fig)

    # --- Figure 3.6: Residual variance budget (interpolated mode) ---
    components = [
        "Шум і дрейф тракту (σ_T)",
        "Відбиття |Γ|²",
        "Еталон T_et та k_cal",
        "Квантування АЦП",
        "Наближення Релея–Джинса",
    ]
    u_vals = np.array([0.07, 0.046, 0.035, 0.005, 0.0005])
    shares = (u_vals**2 / np.sum(u_vals**2)) * 100.0

    print("\n=== Частки залишкової дисперсії (режим інтерполяції) ===")
    for comp, pct in zip(components, shares):
        print(f"  {comp}: {pct:.2f} %")

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    y_pos = np.arange(len(components))
    ax.barh(y_pos, shares, height=0.58, color="#34495e", edgecolor="#1a1a1a", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(components, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 72)
    ax.set_xlabel("Частка у сумарній залишковій дисперсії, %", fontsize=10.5)
    ax.set_title(
        "Структура залишкової похибки розробленої системи\n"
        "(лінійна інтерполяція κ_interp(t))",
        fontsize=11.5,
    )
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    for idx, pct in enumerate(shares):
        lbl = "< 0,1 %" if pct < 0.1 else f"{pct:.1f} %".replace(".", ",")
        ax.text(pct + 1.2, idx, lbl, va="center", ha="left", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "fig_3_6_updated.png")
    plt.close(fig)
    print("\nSaved fig_3_5_updated.png and fig_3_6_updated.png")


if __name__ == "__main__":
    main()