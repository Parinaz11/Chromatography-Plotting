
# PS Data - GC TIC Chromatogram
# file PET-06_Final (PET + Ni, 47.2% yield)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
import io
import os

# Data
csv_data = """Peak	Compound	RT_min	Height_CPS	Width	Tailing	Baseline_Noise	Area_Approx	Area_Percent	Category	Note
1	Air/N2 impurity	0.552	2800	0.018	1.01	54	50	0	Impurity	Carrier gas artifact
2	Solvent Front	1.05	4800	0.082	1	64	394	0.01	Solvent	Injection artifact
3	Hydrogen	0.817	158000	0.023	1.02	56	3634	0.11	Gas	
4	Carbon monoxide	1.208	2520000	0.03	1.03	55	75600	2.35	Gas	
5	Carbon dioxide	1.815	6120000	0.034	1.04	70	208080	6.46	Gas	Primary deoxygenation product
6	Methane	2.478	525000	0.042	1.01	65	22050	0.69	Gas	
7	Acetaldehyde	2.923	255000	0.038	1.22	76	9690	0.3	Oxygenate	Typical PET fragment
8	Ethane	3.198	375000	0.043	1.03	81	16125	0.5	Light HC	
9	Ethylene	3.788	698000	0.052	1.04	87	36296	1.13	Light HC	
10	Propane	4.508	292000	0.053	1.05	79	15476	0.48	Light HC	
11	Propylene	5.188	505000	0.06	1.05	96	30300	0.94	Light HC	
12	n-Butane	6.018	242000	0.065	1.07	104	15730	0.49	Light HC	
13	i-Butane	6.708	215000	0.071	1.06	97	15265	0.47	Light HC	
14	1,3-Butadiene	7.468	232000	0.074	1.08	114	17168	0.53	Light HC	
15	n-Pentane	8.258	152000	0.081	1.09	111	12312	0.38	Aliphatic	
16	i-Pentane	9.038	135000	0.084	1.08	119	11340	0.35	Aliphatic	
17	n-Hexane	9.823	302000	0.091	1.1	132	27482	0.85	Aliphatic	
18	Benzene	10.513	4650000	0.095	1.16	143	441750	13.72	Aromatic	
19	Cyclohexane (Impurity)	10.848	39500	0.088	1.11	138	3476	0.11	Impurity	
20	n-Heptane	11.318	472000	0.102	1.1	149	48144	1.5	Aliphatic	
21	Toluene	12.028	3980000	0.105	1.15	156	417900	12.98	Aromatic	
22	n-Octane	12.848	412000	0.112	1.12	171	46144	1.43	Aliphatic	
23	Ethylbenzene	13.478	2020000	0.117	1.16	177	236340	7.34	Aromatic	
24	Styrene	14.198	5850000	0.122	1.23	194	713700	22.18	Aromatic	Dominant monomer from PET depolymerization
25	n-Nonane	15.018	165000	0.126	1.13	199	20790	0.65	Aliphatic	
26	n-Decane	15.798	95000	0.133	1.15	216	12635	0.39	Aliphatic	
27	n-Undecane	16.533	75000	0.14	1.16	224	10500	0.33	Aliphatic	
28	n-Dodecane	17.313	46500	0.146	1.18	237	6789	0.21	Aliphatic	
29	n-Tridecane	18.063	27500	0.152	1.19	246	4180	0.13	Aliphatic	
30	Benzoic acid / derivative	19.453	142000	0.15	1.31	251	21300	0.66	Oxygenate	Trace from incomplete cracking"""

# ==========================================
# 2. SIGNAL GENERATION ENGINE
# ==========================================
def generate_chromatogram():
    # Read tab-separated data
    df_main = pd.read_csv(io.StringIO(csv_data), sep='\t')
    np.random.seed(2026) 
    
    t_max = 22.0
    time = np.linspace(0, t_max, 50000)
    
    all_main_peaks = list(zip(df_main['RT_min'], df_main['Height_CPS']))
    peaks_data = []
    
    for rt, h in all_main_peaks:
        sigma = 0.007 
        peaks_data.append((rt, h, sigma))
        
        num_left, num_right = 4, 4
        for i in range(1, num_left+1): peaks_data.append((rt - i*0.03, h*(0.5**i), sigma))
        for i in range(1, num_right+1): peaks_data.append((rt + i*0.03, h*(0.7**i), sigma))

    peak_signal = np.zeros_like(time)
    for c, h, s in peaks_data:
        peak_signal = np.maximum(peak_signal, h * np.exp(-((time - c) / s)**2))

    # SEGMENTED GRASS GENERATION
    num_segments = 20
    grass_signal = np.zeros_like(time)
    segment_edges = np.linspace(0, t_max, num_segments + 1)
    
    for i in range(num_segments):
        mask = (time >= segment_edges[i]) & (time < segment_edges[i+1])
        segment_noise_scale = np.random.uniform(5000, 15000)
        num_grass_in_seg = np.random.randint(50, 250)
        
        for _ in range(num_grass_in_seg):
            grt = np.random.uniform(segment_edges[i], segment_edges[i+1])
            gh = np.random.exponential(scale=segment_noise_scale)
            grass_signal += gh * np.exp(-((time - grt) / 0.012)**2)

    baseline_drift = 2000 + 100 * time
    final_signal = peak_signal + grass_signal + baseline_drift
    
    return time, (final_signal / np.max(final_signal)) * 100.0


# ==========================================
# 3. PLOTTING & STYLING
# ==========================================
def plot_chromatogram():
    output_dir = "Plots_18" 
    os.makedirs(output_dir, exist_ok=True)
    out_png = "GC_TIC_Chromatogram_PET06.png"
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

    time, final_signal = generate_chromatogram()

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300) 
    
    ax.plot(time, final_signal, color="black", linewidth=0.6, zorder=3)

    ax.set_xlabel('Retention Time (min)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Relative Abundance (%)', fontsize=12, fontweight='bold', labelpad=10)
    
    ax.set_xlim(0, 22)
    ax.set_ylim(-1, 105)

    ax.set_title('GC Chromatogram | PET-06', fontsize=14, fontweight='bold', pad=15)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')

    ax.tick_params(direction='in', which='major', length=6, width=1.2, top=True, right=True, labelsize=10)
    ax.tick_params(direction='in', which='minor', length=3, width=0.8, top=True, right=True)
    
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))

    plt.tight_layout()
    combined_path = os.path.join(output_dir, out_png)
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Success! Final chromatogram saved to: {combined_path}")

if __name__ == "__main__":
    plot_chromatogram()
