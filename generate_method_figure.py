import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_box(ax, x, y, width, height, text, color='lightblue'):
    rect = patches.Rectangle((x, y), width, height, linewidth=1.5, edgecolor='black', facecolor=color)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=10, fontweight='bold')

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.5))

def main():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Nodes
    # 1. Input
    draw_box(ax, 0.5, 4.5, 2.5, 1.0, "Structural\nConnectivity (SC)\n(DTI/DWI)", color='#e1f5fe')
    
    # 2. Model
    draw_box(ax, 4.0, 4.5, 2.5, 1.0, "Kuramoto Model\n(Coupled Oscillators)\n$d\\theta/dt = \\omega + k \\sum ...$", color='#fff9c4')
    
    # 3. BOLD
    draw_box(ax, 4.0, 2.5, 2.5, 1.0, "Hemodynamic Model\n(Balloon-Windkessel)\nNeural -> BOLD", color='#ffe0b2')
    
    # 4. Output
    draw_box(ax, 4.0, 0.5, 2.5, 1.0, "Simulated FC\n(Pearson Correlation)", color='#c8e6c9')
    
    # 5. Empirical
    draw_box(ax, 7.5, 0.5, 2.0, 1.0, "Empirical FC\n(fMRI)", color='#f0f4c3')

    # Arrows
    # SC -> Kuramoto
    draw_arrow(ax, 3.0, 5.0, 4.0, 5.0)
    
    # Kuramoto -> BOLD
    draw_arrow(ax, 5.25, 4.5, 5.25, 3.5)
    
    # BOLD -> Sim FC
    draw_arrow(ax, 5.25, 2.5, 5.25, 1.5)
    
    # Sim FC <-> Emp FC (Comparison)
    ax.annotate("", xy=(6.5, 1.0), xytext=(7.5, 1.0),
                arrowprops=dict(arrowstyle="<->", lw=1.5, linestyle="--"))
    ax.text(7.0, 1.2, "Compare", ha='center', fontsize=9)

    # Title
    ax.text(5.0, 5.8, "Whole-Brain Simulation Pipeline", ha='center', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('Fig_Method_Flowchart.png', dpi=300, bbox_inches='tight')
    print("Figure generated: Fig_Method_Flowchart.png")

if __name__ == "__main__":
    main()
