import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import io
import os

# ==========================================
# EXCEL DATA EMBEDDING
# ==========================================
excel_data = """Peak,RT,Height,Width,Tailing
1,3.82,8,0.09,0.03
2,4.31,10,0.09,0.03
3,4.95,12,0.1,0.03
4,5.58,14,0.1,0.03
5,6.12,16,0.1,0.04
6,6.79,18,0.11,0.04
7,7.38,21,0.11,0.04
8,7.94,25,0.11,0.04
9,8.52,30,0.12,0.04
10,9.07,35,0.12,0.05
11,9.66,40,0.12,0.05
12,10.28,46,0.13,0.05
13,10.87,52,0.13,0.05
14,11.46,58,0.13,0.05
15,12.04,64,0.14,0.06
16,12.63,70,0.14,0.06
17,13.18,76,0.14,0.06
18,13.82,82,0.15,0.06
19,14.41,88,0.15,0.06
20,15.02,94,0.15,0.07
21,15.61,98,0.16,0.07
22,16.17,100,0.16,0.07
23,16.74,98,0.16,0.07
24,17.32,96,0.17,0.07
25,17.89,100,0.17,0.08
26,18.37,105,0.17,0.08
27,18.94,102,0.18,0.08
28,19.48,98,0.18,0.08
29,20.05,95,0.18,0.08
30,20.63,92,0.19,0.09
31,21.22,88,0.19,0.09
32,21.87,84,0.19,0.09
33,22.48,80,0.2,0.09
34,23.11,76,0.2,0.09
35,23.82,72,0.2,0.1
36,24.51,67,0.21,0.1
37,25.27,62,0.21,0.1
38,26.02,57,0.22,0.1
39,26.84,52,0.22,0.11
40,27.73,48,0.23,0.11
41,28.61,44,0.23,0.11
42,29.56,40,0.24,0.11
43,30.57,36,0.24,0.12
44,31.64,32,0.25,0.12
45,32.78,28,0.25,0.12
46,33.97,24,0.26,0.12
47,35.21,21,0.27,0.13
48,36.52,18,0.27,0.13
49,37.88,16,0.28,0.13
50,39.29,14,0.29,0.14
51,40.76,12,0.3,0.14
52,42.28,10,0.31,0.14
53,43.84,9,0.32,0.15
54,45.44,8,0.33,0.15
55,46.98,7,0.34,0.15
56,48.31,6,0.35,0.16
57,49.12,5,0.36,0.16
58,49.86,4,0.37,0.16
59,50.44,3,0.38,0.17
60,50.98,2,0.39,0.17"""

# ==========================================
# SIGNAL GENERATION (80-SEGMENT ENGINE)
# ==========================================
def generate_chromatogram():
    df_main = pd.read_csv(io.StringIO(excel_data))
    np.random.seed(2026) 
    
    t_max = 65.0
    
    peaks_data = []  
    for _, row in df_main.iterrows():
        rt = row['RT']
        h = row['Height']
        
        # main Peak
        peaks_data.append((rt, h))
        
        # left-Side Neighbors
        num_left = np.random.randint(1, 3)
        left_offsets = sorted([np.random.uniform(0.03, 0.06) for _ in range(num_left)])
        current_h_left = h
        for offset in left_offsets:
            current_h_left *= np.random.uniform(0.35, 0.65)
            peaks_data.append((rt - offset, current_h_left))
            
        # right-Side Neighbors
        num_right = np.random.randint(1, 3)
        right_offsets = sorted([np.random.uniform(0.03, 0.06) for _ in range(num_right)])
        current_h_right = h
        for offset in right_offsets:
            current_h_right *= np.random.uniform(0.35, 0.65)
            peaks_data.append((rt + offset, current_h_right))
            
    critical_rts = [p[0] for p in peaks_data]

    num_segments = 80
    t_edges = np.linspace(0, t_max, num_segments + 1)
    
    time_list = []
    noise_list = []
    
    for i in range(num_segments):
        t_start = t_edges[i]
        t_end = t_edges[i+1]
        
        # randomizing density (distance between points) per segment
        dt_seg = np.random.uniform(0.015, 0.075) 
        
        t_seg = np.arange(t_start, t_end, dt_seg)
        if len(t_seg) == 0:
            t_seg = np.array([t_start])
            
        # randomizing variance per segment
        var_seg = np.random.uniform(0.05, 0.23) 
        noise_seg = np.random.normal(0, var_seg, len(t_seg))
        
        time_list.append(t_seg)
        noise_list.append(noise_seg)
        
    time_base = np.concatenate(time_list)
    noise_base = np.concatenate(noise_list)

    time_full = np.concatenate([time_base, critical_rts])
    time_full = np.unique(time_full)  
    time_full.sort()
    time = time_full
    
    noise = np.interp(time, time_base, noise_base)

    def add_sharp_stick(t_array, center, height, sigma=0.012):
        return height * np.exp(-((t_array - center) / sigma)**2)

    peak_signal = np.zeros_like(time)
    for center, height in peaks_data:
        peak_signal += add_sharp_stick(time, center, height, sigma=0.012)

    max_peak = np.max(peak_signal)
    if max_peak > 0:
        peak_signal = (peak_signal / max_peak) * 100.0

    baseline_trend = 0.4 + 1.8 * (time / t_max)
    baseline_hump = 1.0 * np.exp(-((time - 16.2) / 4.5)**2)
    combined_baseline = baseline_trend + baseline_hump
    
    final_signal = peak_signal + combined_baseline + noise
    final_signal = np.clip(final_signal, 0, None)
    
    return time, final_signal, df_main

# ==========================================
# PLOTTING & STYLING
# ==========================================
def plot_chromatogram():
    output_dir = "Plots_14"
    os.makedirs(output_dir, exist_ok=True)
    out_png = "GCMS_All_Labeled_Chromatogram.png"
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['font.size'] = 10

    time, final_signal, df_main = generate_chromatogram()

    fig, ax = plt.subplots(figsize=(12, 9), dpi=300) # Slightly widened canvas for all text
    
    ax.plot(time, final_signal, color="#1A1A1A", linewidth=0.7, zorder=3)

    # ==========================================
    # ALL-PEAKS LABELING MECHANISM
    # ==========================================
    # ----- FOR CUSTOMIZING INDIVIDUAL LABEL POSITIONS -----
    # Format -> Peak_Number: (x_offset, y_offset)
    # If a peak's text overlaps with its neighbor, we can add its number here to shift it!
    custom_offsets = {
        1: (0.0, 0.0), # (-1.5, 0.0), # (0.0, 0.0),
        # 2: (-0.4, 3.0),
        # 25: (-1.6, 4.0),  
        # 26: (0.3, 1.0),   
    }
    
    for _, row in df_main.iterrows():
        peak_id = int(row['Peak'])
        rt_exact = row['RT']
        
        idx = np.argmin(np.abs(time - rt_exact))
        search_window = 12
        local_max_idx = idx
        for j in range(max(0, idx - search_window), min(len(final_signal), idx + search_window)):
            if final_signal[j] > final_signal[local_max_idx]:
                local_max_idx = j
                
        true_rt = time[local_max_idx]
        true_h = final_signal[local_max_idx]
        
        simulated_aa = int((true_h / 100.0)**1.2 * 5000000000)
        
        if peak_id in custom_offsets:
            dx, dy = custom_offsets[peak_id]
        else:
            dx, dy = 0.0, 0.0
        
        ax.text(true_rt + dx, true_h + dy, 
                f"RT: {true_rt:.2f}\nAA: {simulated_aa}",
                ha='left', va='bottom', fontsize=4.5, color='black',
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.6, zorder=4))

    ax.set_xlabel('Time (min)', fontsize=11, labelpad=8)
    ax.set_ylabel('Relative Abundance (%)', fontsize=11, labelpad=8)
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 105) #(0, 110)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('black')

    ax.tick_params(direction='in', which='major', length=5, width=1.0, top=True, right=True)
    ax.tick_params(direction='in', which='minor', length=3, width=0.8, top=True, right=True)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

    ax.text(0.01, 0.99, f"RT: 0.00 - {time.max():.2f}", transform=ax.transAxes, 
            fontsize=10, va='top', ha='left')

    plt.tight_layout()
    combined_path = os.path.join(output_dir, out_png)
    plt.savefig(combined_path, dpi=300)
    print(f"Success! All 60 peaks labeled and saved to: {combined_path}")

if __name__ == "__main__":
    plot_chromatogram()

