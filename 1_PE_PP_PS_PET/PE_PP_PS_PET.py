import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
import os

# =============================================================================
# 1. DATA
# =============================================================================

pe_raw = [
    (4000, 98.5), (3500, 98.0), (3400, 96.0), (2920, 98.5), (2850, 99.0),
    (1710, 97.0), (1630, 96.0), (1600, 95.5), (1450, 98.0), (1380, 98.0),
    (1250, 68.0), (1100, 68.0), (1050, 68.0), (1000, 68.0), (800, 89.0),
    (720, 99.0), (470, 91.0)
]

pp_raw = [
    (4000, 98.5), (3500, 98.0), (3400, 96.0), (2950, 98.5), (2920, 98.5),
    (2870, 99.0), (1710, 97.0), (1630, 95.0), (1455, 98.0), (1376, 98.0),
    (1250, 67.0), (1100, 67.0), (1050, 67.0), (1000, 67.0), (800, 89.5),
    (720, 99.0), (470, 91.0)
]

ps_raw = [
    (4000, 98.0), (3500, 97.5), (3400, 95.5), (3080, 98.0), (3060, 98.5),
    (2920, 98.5), (1710, 97.0), (1600, 94.0), (1500, 97.0), (1450, 98.0),
    (1250, 66.0), (1100, 66.0), (1050, 66.0), (1000, 66.0), (800, 88.0),
    (750, 99.0), (700, 99.0), (470, 91.0)
]

pet_raw = [
    (4000, 98.0), (3500, 97.0), (3400, 94.0), (3070, 96.5), (2915, 95.5),
    (1715, 90.0), (1615, 97.0), (1505, 97.5), (1240, 93.0), (1250, 65.0),
    (1100, 65.0), (1050, 65.0), (1000, 65.0), (800, 87.0), (726, 98.0),
    (470, 90.0)
]

datasets = [
    ("PE-06", pe_raw, 850, 0.35, "FTIR_PE-06.png"), 
    ("PP-06", pp_raw, 1000, 0.2, "FTIR_PP-06.png"),
    ("PS-06", ps_raw, 900, 0.7, "FTIR_PS-06.png"),
    ("PET-06", pet_raw, 700, 0.5, "FTIR_PET-06.png")
]

# datasets = [
#     ("PE-06", pe_raw, 700, 0.5, "FTIR_PE-06.png"),
#     ("PP-06", pp_raw, 700, 0.5, "FTIR_PP-06.png"), # 1000, 0.2
#     ("PS-06", ps_raw, 700, 0.5, "FTIR_PS-06.png"), # 900, 0.7
#     ("PET-06", pet_raw, 700, 0.5, "FTIR_PET-06.png") # 850, 0.35
# ]

line_width = 0.7 # 1.0 # 0.7
directory_name = "Plots_14_Line0.7_850&0.35_1000&0.2_900&0.7_700&0.5"

ymin = 45
ymax = 105

# =============================================================================
# 2. BEZIER SMOOTHING & NOISE GENERATOR
# =============================================================================

def bezier_smooth(x, y, x_new, tension=0.5):
    y_new = np.zeros_like(x_new)
    for i in range(len(x) - 1):
        mask = (x_new >= x[i]) & (x_new <= x[i+1])
        if not np.any(mask): continue
        if i == 0: cp1_y = y[i] + (y[i+1] - y[i]) * tension
        else: cp1_y = y[i] + (y[i+1] - y[i-1]) * tension * 0.25
        if i == len(x) - 2: cp2_y = y[i+1] - (y[i+1] - y[i]) * tension
        else: cp2_y = y[i+1] - (y[i+2] - y[i]) * tension * 0.25
        t = (x_new[mask] - x[i]) / (x[i+1] - x[i])
        y_new[mask] = (1-t)**3 * y[i] + 3*(1-t)**2*t * cp1_y + 3*(1-t)*t**2 * cp2_y + t**3 * y[i+1]
    return y_new

def generate_jagged_spectrum(raw_data, noise_level=0.35, num_points=3500):
    data_sorted = sorted(raw_data, key=lambda x: x[0])
    x_raw = np.array([d[0] for d in data_sorted])
    y_raw = np.array([d[1] for d in data_sorted])
    
    x_dense = np.linspace(x_raw.min(), x_raw.max(), num_points)
    y_base = bezier_smooth(x_raw, y_raw, x_dense, tension=0.3)
    
    num_segments = 60 # 20 # 10 # 5
    
    # generating random noise multipliers for each segment (from 10% to 200% of the base noise)
    # this guarantees every plot has a completely unique noise fingerprint
    multipliers = np.random.uniform(0.1, 2.0, num_segments)
    
    noise = np.zeros(num_points)
    x_min = x_raw.min()
    span = x_raw.max() - x_min
    
    for i in range(num_points):
        segment_idx = int(((x_dense[i] - x_min) / span) * num_segments)
        
        if segment_idx >= num_segments:
            segment_idx = num_segments - 1 
            
        current_mult = multipliers[segment_idx]
        noise[i] = np.random.normal(0, noise_level * current_mult)
    
    y_noisy = y_base + noise
    
    combined_x = np.concatenate((x_dense, x_raw))
    combined_y = np.concatenate((y_noisy, y_raw))
    
    sort_idx = np.argsort(combined_x)
    return combined_x[sort_idx], combined_y[sort_idx]


# =============================================================================
# 3. GLOBAL PLOT SETTINGS
# =============================================================================

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.linewidth"] = 1.2

wavenumber_lim = (4000, 470)

os.makedirs(directory_name, exist_ok=True)

# =============================================================================
# 4. LOOP AND PLOT GENERATION
# =============================================================================

for label, raw_data, distance, variance, output_filename in datasets:

    x_val, y_val = generate_jagged_spectrum(raw_data, noise_level=variance, num_points=distance)
    
    all_points = sorted(raw_data, key=lambda x: x[0], reverse=True)
    
    fig, ax = plt.subplots(figsize=(8, 4.5))
    
    ax.plot(x_val, y_val, color="black", linewidth=line_width) 
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(wavenumber_lim)
    
    ax.set_ylabel("Transmittance (%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=12, fontweight="bold", labelpad=10)
    ax.legend([label], loc='lower left', frameon=True, edgecolor="black") 

    index = 0
    tilt_w_right = 0
    longer_t = 0
    
    for w, t in all_points:
        if index % 3 == 0:
            longer_t = 0
        elif index % 3 == 1:
            longer_t = -6
        else:
            longer_t = -12
            
        xytext = (w + tilt_w_right, t - 10.0 + longer_t) 
        va = "top"
        
        # specialized fanning logic for the tight cluster around 1000-1250 cm-1
        if 1000 <= w <= 1250 and t < 75:  
            if w >= 1240:
                xytext = (w + 60, t - 6.0)
            elif w == 1100:
                xytext = (w + 100, t - 12.0) 
            elif w == 1050:
                xytext = (w - 15, t - 15.0) 
            elif w <= 1000:
                xytext = (w - 60, t - 6.0)
                
        ax.annotate(
            f"{int(w)}", xy=(w, t), xytext=xytext,
            ha="center", va=va, fontsize=9,
            arrowprops=dict(arrowstyle="->", color="black", lw=0.4)
        )

        index += 1
    
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_minor_locator(MultipleLocator(2))

    ax.tick_params(
        axis="both", which="major", direction="in",
        top=True, right=True, bottom=True, left=True,
        length=6, width=1.2
    )
    ax.tick_params(
        axis="both", which="minor", direction="in",
        top=True, right=True, bottom=True, left=True,
        length=3, width=0.8
    )

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight("bold")
        
    output_path = os.path.join(directory_name, output_filename)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    print(f"Saved: {output_path}")
    
    plt.close(fig)