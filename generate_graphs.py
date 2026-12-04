import matplotlib.pyplot as plt
import numpy as np

# Note: Fig. 1 values are transcribed from the locked tables.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300
})

fig = plt.figure(figsize=(11.69, 8.27), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

c_b1 = "#4c72b0"
c_b2 = "#dd8452"
c_b3 = "#55a868"

# Panel (a)
ax1 = fig.add_subplot(gs[0, 0])
systems = ["B1", "B2", "B3"]
run1_f1 = [38.8, 63.4, 55.4]
run2_f1 = [38.2, 61.8, 55.1]
x = np.arange(len(systems))
width = 0.35
ax1.bar(x - width/2, run1_f1, width, label="Run 1", color=c_b1, edgecolor="black", linewidth=0.6)
ax1.bar(x + width/2, run2_f1, width, label="Run 2", color=c_b2, edgecolor="black", linewidth=0.6)
ax1.set_ylabel("Token F1 (%)")
ax1.set_title("(a) Token F1 Comparison")
ax1.set_xticks(x)
ax1.set_xticklabels(systems)
ax1.set_ylim(0, 80)
ax1.legend(loc="upper right", frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.5)

# Panel (b)
ax2 = fig.add_subplot(gs[0, 1])
r1_errs_lower = [38.8 - 20.8, 63.4 - 46.8, 55.4 - 45.3]
r1_errs_upper = [56.8 - 38.8, 80.5 - 63.4, 70.7 - 55.4]
ax2.errorbar(x - 0.08, [38.8, 63.4, 55.4], yerr=[r1_errs_lower, r1_errs_upper], fmt="o", color=c_b1, capsize=4, elinewidth=1.2, label="Run 1 CI")
r2_errs_lower = [38.2 - 17.6, 61.8 - 46.6, 55.1 - 44.7]
r2_errs_upper = [61.0 - 38.2, 77.1 - 61.8, 70.7 - 55.1]
ax2.errorbar(x + 0.08, [38.2, 61.8, 55.1], yerr=[r2_errs_lower, r2_errs_upper], fmt="s", color=c_b2, capsize=4, elinewidth=1.2, label="Run 2 CI")
ax2.set_ylabel("Token F1 (%)")
ax2.set_title("(b) 95% Bootstrap CIs")
ax2.set_xticks(x)
ax2.set_xticklabels(systems)
ax2.set_ylim(0, 90)
ax2.legend(loc="upper right", frameon=True)
ax2.grid(axis="y", linestyle="--", alpha=0.5)

# Panel (c)
ax3 = fig.add_subplot(gs[0, 2])
metrics = ["Stale Flags", "Fresh Lookups", "Unnecessary"]
b1_diag = [3, 0, 0]
b2_diag = [0, 7, 4]
b3_diag = [0, 3, 0]
x_diag = np.arange(len(metrics))
width_diag = 0.25
ax3.bar(x_diag - width_diag, b1_diag, width_diag, label="B1", color=c_b1, edgecolor="black", linewidth=0.6)
ax3.bar(x_diag, b2_diag, width_diag, label="B2", color=c_b2, edgecolor="black", linewidth=0.6)
ax3.bar(x_diag + width_diag, b3_diag, width_diag, label="B3", color=c_b3, edgecolor="black", linewidth=0.6)
ax3.set_ylabel("Query Count (out of 12)")
ax3.set_title("(c) Routing Diagnostics")
ax3.set_xticks(x_diag)
ax3.set_xticklabels(metrics, fontsize=7.5)
ax3.set_ylim(0, 8)
ax3.legend(loc="upper right", frameon=True)
ax3.grid(axis="y", linestyle="--", alpha=0.5)

# Panel (d) - Integer y-ticks [0, 1, 2, 3, 4]
ax4 = fig.add_subplot(gs[1, 0])
tau_labels = [r"$\tau = 0.0$", r"$0.1333 < \tau \leq 1.0$", r"$\tau = \infty$"]
fresh_counts = [3, 2, 0]
stale_counts = [0, 1, 3]
x_tau = np.arange(len(tau_labels))
ax4.bar(x_tau - width/2, fresh_counts, width, label="Fresh Lookups", color="#3498db", edgecolor="black", linewidth=0.6)
ax4.bar(x_tau + width/2, stale_counts, width, label="Stale Flags", color="#e74c3c", edgecolor="black", linewidth=0.6)
ax4.set_ylabel("Count (out of 12 test queries)")
ax4.set_title("(d) Test Threshold Sensitivity (Analytical)")
ax4.set_xticks(x_tau)
ax4.set_xticklabels(tau_labels, fontsize=8)
ax4.set_yticks([0, 1, 2, 3, 4])
ax4.set_ylim(0, 4)
ax4.legend(loc="upper right", frameon=True)
ax4.grid(axis="y", linestyle="--", alpha=0.5)

# Panel (e)
ax5 = fig.add_subplot(gs[1, 1:3])
r1_lat = [4741, 6153, 4906]
r2_lat = [5279, 5346, 5331]
ax5.bar(x - width/2, r1_lat, width, label="Run 1 Latency", color=c_b1, edgecolor="black", linewidth=0.6)
ax5.bar(x + width/2, r2_lat, width, label="Run 2 Latency", color=c_b2, edgecolor="black", linewidth=0.6)
ax5.set_ylabel("P95 Latency (ms)")
ax5.set_title("(e) P95 Response Latency (Descriptive Only)")
ax5.set_xticks(x)
ax5.set_xticklabels(systems)
ax5.set_ylim(0, 7500)
ax5.legend(loc="upper right", frameon=True)
ax5.grid(axis="y", linestyle="--", alpha=0.5)

fig.savefig("fig1_all_metrics.pdf", dpi=300, bbox_inches="tight")
fig.savefig("fig1_all_metrics.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved final figures in release folder!")

