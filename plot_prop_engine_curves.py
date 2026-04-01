"""
Propeller-Engine Matching Curves
================================
Generates plots showing power curve matching for top direct drive
and top geared configurations with hover and max thrust points marked.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from Prop_eng import (
    PROPELLERS, ENGINES, VEHICLE_WEIGHT_LB, N_ROTORS, GEARBOX_EFFICIENCY,
    calc_thrust_N, calc_power_hp, calc_power_W, get_engine_power_interp,
    find_direct_drive_operating_point, find_geared_operating_point,
    optimize_gear_ratio, find_hover_rpm, analyze_all, get_top_configurations,
    analyze_hover_optimized, get_top_hover_configurations
)


def plot_engine_propeller_matching(prop, engine_key, gear_ratio=1.0, ax=None, title_suffix=""):
    """
    Plot engine and propeller power curves showing the matching point.

    Parameters
    ----------
    prop : dict
        Propeller data dictionary
    engine_key : str
        Engine identifier key
    gear_ratio : float
        Gear ratio (1.0 for direct drive)
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. Creates new figure if None.
    title_suffix : str
        Additional text for title

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object (None if ax was provided)
    """
    eng = ENGINES[engine_key]
    power_interp = get_engine_power_interp(engine_key)

    # Calculate hover thrust requirement
    hover_thrust_per_rotor_N = (VEHICLE_WEIGHT_LB / N_ROTORS) / 0.2248

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))
    else:
        fig = None

    if gear_ratio == 1.0:
        # Direct drive - same RPM for prop and engine
        rpm_min = max(1000, int(eng['RPM'][0]))
        rpm_max = min(prop['RPM_limit'], int(eng['RPM'][-1]))
        prop_rpm = np.linspace(rpm_min, rpm_max, 200)
        engine_rpm = prop_rpm
        efficiency = 1.0
        config_type = "Direct Drive (1:1)"

        # Find operating point
        op = find_direct_drive_operating_point(prop, engine_key)

    else:
        # Geared - engine RPM = prop RPM * gear_ratio
        engine_rpm_max = eng['RPM'][-1]
        engine_rpm_min = eng['RPM'][0]

        prop_rpm_min = max(1000, engine_rpm_min / gear_ratio)
        prop_rpm_max = min(prop['RPM_limit'], engine_rpm_max / gear_ratio)

        prop_rpm = np.linspace(prop_rpm_min, prop_rpm_max, 200)
        engine_rpm = prop_rpm * gear_ratio
        efficiency = GEARBOX_EFFICIENCY
        config_type = f"Geared ({gear_ratio:.2f}:1, {GEARBOX_EFFICIENCY*100:.0f}% eff)"

        # Find operating point
        op = find_geared_operating_point(prop, engine_key, gear_ratio)

    # Calculate curves
    prop_power_hp = np.array([max(0, calc_power_hp(prop, rpm)) for rpm in prop_rpm])
    engine_power_hp = power_interp(engine_rpm) * efficiency

    # Plot power curves
    ax.plot(prop_rpm, engine_power_hp, 'b-', linewidth=2.5,
            label=f'{eng["name"]} Power Available' + (f' (×{efficiency})' if efficiency < 1 else ''))
    ax.plot(prop_rpm, prop_power_hp, 'r-', linewidth=2.5,
            label=f'{prop["name"]} Power Required')

    # Mark propeller RPM limit
    ax.axvline(x=prop['RPM_limit'], color='gray', linestyle='--', linewidth=1.5,
               label=f'Prop RPM Limit ({prop["RPM_limit"]})')

    if op:
        # Max thrust operating point (equilibrium)
        max_thrust_rpm = op['prop_rpm']
        max_thrust_power = op['power_hp']
        max_thrust_N = op['thrust_N']
        max_thrust_lb = op['thrust_lb']

        ax.plot(max_thrust_rpm, max_thrust_power, 'go', markersize=15,
                markeredgecolor='black', markeredgewidth=2, zorder=10,
                label=f'Max Thrust: {max_thrust_lb:.2f} lb @ {max_thrust_rpm:.0f} RPM')

        # Add annotation for max thrust
        ax.annotate(f'MAX THRUST\n{max_thrust_lb:.2f} lb\n{max_thrust_rpm:.0f} RPM',
                    xy=(max_thrust_rpm, max_thrust_power),
                    xytext=(max_thrust_rpm + 200, max_thrust_power + 0.8),
                    fontsize=10, fontweight='bold', color='green',
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                    ha='left')

        # Find hover point
        hover_rpm = find_hover_rpm(prop, hover_thrust_per_rotor_N)

        if hover_rpm and hover_rpm <= max_thrust_rpm:
            hover_power = calc_power_hp(prop, hover_rpm)
            hover_thrust_lb = hover_thrust_per_rotor_N * 0.2248

            # Check if engine can provide this power at hover RPM
            if gear_ratio == 1.0:
                engine_power_at_hover = power_interp(hover_rpm)
            else:
                engine_rpm_at_hover = hover_rpm * gear_ratio
                engine_power_at_hover = power_interp(engine_rpm_at_hover) * efficiency

            if engine_power_at_hover >= hover_power:
                ax.plot(hover_rpm, hover_power, 's', color='orange', markersize=12,
                        markeredgecolor='black', markeredgewidth=2, zorder=10,
                        label=f'Hover: {hover_thrust_lb:.2f} lb @ {hover_rpm:.0f} RPM')

                # Add annotation for hover
                ax.annotate(f'HOVER\n{hover_thrust_lb:.2f} lb\n{hover_rpm:.0f} RPM',
                            xy=(hover_rpm, hover_power),
                            xytext=(hover_rpm - 400, hover_power + 1.0),
                            fontsize=10, fontweight='bold', color='darkorange',
                            arrowprops=dict(arrowstyle='->', color='darkorange', lw=1.5),
                            ha='right')

                # Draw operating envelope region
                ax.fill_between(prop_rpm, 0, np.minimum(engine_power_hp, prop_power_hp),
                               where=(prop_rpm >= hover_rpm) & (prop_rpm <= max_thrust_rpm),
                               alpha=0.15, color='green', label='Operating Envelope')

    # Calculate T/W ratio
    if op:
        total_thrust = op['thrust_lb'] * N_ROTORS
        tw_ratio = total_thrust / VEHICLE_WEIGHT_LB

        # Add text box with key metrics
        textstr = f'T/W Ratio: {tw_ratio:.2f}\nTotal Thrust: {total_thrust:.1f} lb\nVehicle: {VEHICLE_WEIGHT_LB} lb ({N_ROTORS} rotors)'
        props_box = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', horizontalalignment='right', bbox=props_box)

    ax.set_xlabel('Propeller RPM', fontsize=12)
    ax.set_ylabel('Power (hp)', fontsize=12)
    ax.set_title(f'{prop["name"]} + {eng["name"]}\n{config_type}{title_suffix}',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(prop_rpm[0] - 100, prop_rpm[-1] + 100)
    ax.set_ylim(0, max(np.max(engine_power_hp), np.max(prop_power_hp)) * 1.15)

    return fig


def plot_thrust_curve(prop, engine_key, gear_ratio=1.0, ax=None):
    """
    Plot thrust vs RPM with hover and max thrust points marked.
    """
    eng = ENGINES[engine_key]
    power_interp = get_engine_power_interp(engine_key)

    # Calculate hover thrust requirement
    hover_thrust_per_rotor_N = (VEHICLE_WEIGHT_LB / N_ROTORS) / 0.2248
    hover_thrust_per_rotor_lb = VEHICLE_WEIGHT_LB / N_ROTORS

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))
    else:
        fig = None

    if gear_ratio == 1.0:
        rpm_min = max(1000, int(eng['RPM'][0]))
        rpm_max = min(prop['RPM_limit'], int(eng['RPM'][-1]))
        prop_rpm = np.linspace(rpm_min, rpm_max, 200)
        engine_rpm = prop_rpm
        efficiency = 1.0
        op = find_direct_drive_operating_point(prop, engine_key)
    else:
        engine_rpm_max = eng['RPM'][-1]
        engine_rpm_min = eng['RPM'][0]
        prop_rpm_min = max(1000, engine_rpm_min / gear_ratio)
        prop_rpm_max = min(prop['RPM_limit'], engine_rpm_max / gear_ratio)
        prop_rpm = np.linspace(prop_rpm_min, prop_rpm_max, 200)
        engine_rpm = prop_rpm * gear_ratio
        efficiency = GEARBOX_EFFICIENCY
        op = find_geared_operating_point(prop, engine_key, gear_ratio)

    # Calculate thrust curve
    thrust_lb = np.array([calc_thrust_N(prop, rpm) * 0.2248 for rpm in prop_rpm])

    # Find valid operating range (where engine power >= prop power required)
    prop_power = np.array([max(0, calc_power_hp(prop, rpm)) for rpm in prop_rpm])
    engine_power = power_interp(engine_rpm) * efficiency
    valid_mask = engine_power >= prop_power

    # Plot thrust curve
    ax.plot(prop_rpm, thrust_lb, 'b-', linewidth=2.5, label=f'{prop["name"]} Thrust')

    # Shade achievable region
    ax.fill_between(prop_rpm, 0, thrust_lb, where=valid_mask,
                    alpha=0.2, color='blue', label='Achievable Thrust Region')

    # Hover thrust line
    ax.axhline(y=hover_thrust_per_rotor_lb, color='orange', linestyle='--', linewidth=2,
               label=f'Hover Thrust Req. ({hover_thrust_per_rotor_lb:.2f} lb/rotor)')

    # Prop RPM limit
    ax.axvline(x=prop['RPM_limit'], color='gray', linestyle='--', linewidth=1.5,
               label=f'Prop RPM Limit')

    if op:
        # Max thrust point
        max_thrust_rpm = op['prop_rpm']
        max_thrust_lb = op['thrust_lb']

        ax.plot(max_thrust_rpm, max_thrust_lb, 'go', markersize=15,
                markeredgecolor='black', markeredgewidth=2, zorder=10,
                label=f'Max Thrust: {max_thrust_lb:.2f} lb')

        ax.annotate(f'MAX THRUST\n{max_thrust_lb:.2f} lb\n{max_thrust_rpm:.0f} RPM',
                    xy=(max_thrust_rpm, max_thrust_lb),
                    xytext=(max_thrust_rpm + 200, max_thrust_lb - 1.5),
                    fontsize=10, fontweight='bold', color='green',
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                    ha='left')

        # Hover point
        hover_rpm = find_hover_rpm(prop, hover_thrust_per_rotor_N)

        if hover_rpm and hover_rpm <= max_thrust_rpm:
            ax.plot(hover_rpm, hover_thrust_per_rotor_lb, 's', color='orange', markersize=12,
                    markeredgecolor='black', markeredgewidth=2, zorder=10,
                    label=f'Hover Point @ {hover_rpm:.0f} RPM')

            ax.annotate(f'HOVER\n{hover_thrust_per_rotor_lb:.2f} lb\n{hover_rpm:.0f} RPM',
                        xy=(hover_rpm, hover_thrust_per_rotor_lb),
                        xytext=(hover_rpm - 300, hover_thrust_per_rotor_lb + 1.5),
                        fontsize=10, fontweight='bold', color='darkorange',
                        arrowprops=dict(arrowstyle='->', color='darkorange', lw=1.5),
                        ha='right')

    ax.set_xlabel('Propeller RPM', fontsize=12)
    ax.set_ylabel('Thrust (lb)', fontsize=12)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(prop_rpm[0] - 100, prop_rpm[-1] + 100)
    ax.set_ylim(0, max(thrust_lb) * 1.15)

    return fig


def main():
    """Generate plots for top direct drive and geared configurations."""

    print("Running propeller-engine analysis...")
    results = analyze_all(verbose=False)
    top_configs = get_top_configurations(results, top_n=5)

    # Get the top configurations
    top_direct = top_configs['direct'][0]
    top_geared = top_configs['geared'][0]

    print("\n" + "="*70)
    print("TOP DIRECT DRIVE CONFIGURATION")
    print("="*70)
    print(f"  Propeller: {top_direct['prop']}")
    print(f"  Engine: {top_direct['engine']}")
    print(f"  Thrust per rotor: {top_direct['thrust_lb']:.2f} lb")
    print(f"  Total thrust: {top_direct['total_thrust_lb']:.2f} lb")
    print(f"  T/W Ratio: {top_direct['tw_ratio']:.2f}")
    print(f"  Operating RPM: {top_direct['prop_rpm']:.0f}")

    print("\n" + "="*70)
    print("TOP GEARED CONFIGURATION")
    print("="*70)
    print(f"  Propeller: {top_geared['prop']}")
    print(f"  Engine: {top_geared['engine']}")
    print(f"  Gear Ratio: {top_geared['gear_ratio']:.2f}:1")
    print(f"  Thrust per rotor: {top_geared['thrust_lb']:.2f} lb")
    print(f"  Total thrust: {top_geared['total_thrust_lb']:.2f} lb")
    print(f"  T/W Ratio: {top_geared['tw_ratio']:.2f}")
    print(f"  Prop RPM: {top_geared['prop_rpm']:.0f}")
    print(f"  Engine RPM: {top_geared['engine_rpm']:.0f}")

    # Find the propeller data
    top_direct_prop = next(p for p in PROPELLERS if p['name'] == top_direct['prop'])
    top_geared_prop = next(p for p in PROPELLERS if p['name'] == top_geared['prop'])

    # Create figure with 4 subplots (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Top row: Direct Drive
    print("\nGenerating Direct Drive plots...")
    plot_engine_propeller_matching(top_direct_prop, top_direct['engine_key'],
                                   gear_ratio=1.0, ax=axes[0, 0])
    axes[0, 0].set_title(f'Direct Drive Power Matching\n{top_direct_prop["name"]} + {top_direct["engine"]}',
                         fontsize=12, fontweight='bold')

    plot_thrust_curve(top_direct_prop, top_direct['engine_key'],
                      gear_ratio=1.0, ax=axes[0, 1])
    axes[0, 1].set_title(f'Direct Drive Thrust Curve\n{top_direct_prop["name"]} + {top_direct["engine"]}',
                         fontsize=12, fontweight='bold')

    # Bottom row: Geared
    print("Generating Geared plots...")
    plot_engine_propeller_matching(top_geared_prop, top_geared['engine_key'],
                                   gear_ratio=top_geared['gear_ratio'], ax=axes[1, 0])
    axes[1, 0].set_title(f'Geared Power Matching ({top_geared["gear_ratio"]:.2f}:1)\n{top_geared_prop["name"]} + {top_geared["engine"]}',
                         fontsize=12, fontweight='bold')

    plot_thrust_curve(top_geared_prop, top_geared['engine_key'],
                      gear_ratio=top_geared['gear_ratio'], ax=axes[1, 1])
    axes[1, 1].set_title(f'Geared Thrust Curve ({top_geared["gear_ratio"]:.2f}:1)\n{top_geared_prop["name"]} + {top_geared["engine"]}',
                         fontsize=12, fontweight='bold')

    plt.suptitle('Propeller-Engine Matching: Top Direct Drive vs Top Geared Configuration\n'
                 f'Vehicle: {VEHICLE_WEIGHT_LB} lb | {N_ROTORS} rotors | Gearbox Efficiency: {GEARBOX_EFFICIENCY*100:.0f}%',
                 fontsize=14, fontweight='bold', y=0.99)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save the figure
    output_path = os.path.join(SCRIPT_DIR, 'prop_engine_matching_curves.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved figure to: {output_path}")

    # Also create individual high-resolution figures
    print("\nGenerating individual configuration plots...")

    # Direct Drive individual plot
    fig_dd, ax_dd = plt.subplots(figsize=(12, 9))
    plot_engine_propeller_matching(top_direct_prop, top_direct['engine_key'],
                                   gear_ratio=1.0, ax=ax_dd,
                                   title_suffix=f'\nT/W = {top_direct["tw_ratio"]:.2f}')
    plt.tight_layout()
    fig_dd.savefig(os.path.join(SCRIPT_DIR, 'direct_drive_matching.png'), dpi=150, bbox_inches='tight')
    print("Saved: direct_drive_matching.png")

    # Geared individual plot
    fig_geared, ax_geared = plt.subplots(figsize=(12, 9))
    plot_engine_propeller_matching(top_geared_prop, top_geared['engine_key'],
                                   gear_ratio=top_geared['gear_ratio'], ax=ax_geared,
                                   title_suffix=f'\nT/W = {top_geared["tw_ratio"]:.2f}')
    plt.tight_layout()
    fig_geared.savefig(os.path.join(SCRIPT_DIR, 'geared_matching.png'), dpi=150, bbox_inches='tight')
    print("Saved: geared_matching.png")

    print("\nDone! Generated thrust-optimized plots:")
    print("  - prop_engine_matching_curves.png (combined 2x2)")
    print("  - direct_drive_matching.png")
    print("  - geared_matching.png")

    # =========================================================================
    # HOVER-OPTIMIZED CONFIGURATIONS
    # =========================================================================
    print("\n" + "="*70)
    print("GENERATING HOVER-OPTIMIZED CONFIGURATION PLOTS")
    print("="*70)

    print("\nRunning hover-optimized analysis (T/W >= 1.25)...")
    hover_results = analyze_hover_optimized(min_tw_ratio=1.25, verbose=False)
    hover_top = get_top_hover_configurations(hover_results, top_n=5)

    # Get top hover-optimized configurations
    if hover_top['direct']:
        hover_direct = hover_top['direct'][0]
        print("\n" + "="*70)
        print("TOP HOVER-OPTIMIZED DIRECT DRIVE CONFIGURATION")
        print("="*70)
        print(f"  Propeller: {hover_direct['prop']}")
        print(f"  Engine: {hover_direct['engine']}")
        print(f"  Thrust per rotor: {hover_direct['thrust_lb']:.2f} lb")
        print(f"  T/W Ratio: {hover_direct['tw_ratio']:.2f}")
        print(f"  Hover FoM: {hover_direct['hover_fom']:.3f}")
        print(f"  Hover RPM: {hover_direct['hover_rpm_prop']:.0f}")
        print(f"  Max Thrust RPM: {hover_direct['max_thrust_rpm']:.0f}")
    else:
        hover_direct = None
        print("\nNo valid hover-optimized direct drive configuration found.")

    if hover_top['geared']:
        hover_geared = hover_top['geared'][0]
        print("\n" + "="*70)
        print("TOP HOVER-OPTIMIZED GEARED CONFIGURATION")
        print("="*70)
        print(f"  Propeller: {hover_geared['prop']}")
        print(f"  Engine: {hover_geared['engine']}")
        print(f"  Gear Ratio: {hover_geared['gear_ratio']:.2f}:1")
        print(f"  Thrust per rotor: {hover_geared['thrust_lb']:.2f} lb")
        print(f"  T/W Ratio: {hover_geared['tw_ratio']:.2f}")
        print(f"  Hover FoM: {hover_geared['hover_fom']:.3f}")
        print(f"  Hover Prop RPM: {hover_geared['hover_rpm_prop']:.0f}")
        print(f"  Hover Engine RPM: {hover_geared['hover_rpm_engine']:.0f}")
        print(f"  Max Thrust Prop RPM: {hover_geared['max_thrust_rpm']:.0f}")
    else:
        hover_geared = None
        print("\nNo valid hover-optimized geared configuration found.")

    # Create hover-optimized 2x2 figure
    if hover_direct and hover_geared:
        hover_direct_prop = next(p for p in PROPELLERS if p['name'] == hover_direct['prop'])
        hover_geared_prop = next(p for p in PROPELLERS if p['name'] == hover_geared['prop'])

        fig_hover, axes_hover = plt.subplots(2, 2, figsize=(16, 14))

        # Top row: Hover-Optimized Direct Drive
        print("\nGenerating Hover-Optimized Direct Drive plots...")
        plot_engine_propeller_matching(hover_direct_prop, hover_direct['engine_key'],
                                       gear_ratio=1.0, ax=axes_hover[0, 0])
        axes_hover[0, 0].set_title(f'Hover-Optimized Direct Drive Power Matching\n{hover_direct_prop["name"]} + {hover_direct["engine"]}\nFoM={hover_direct["hover_fom"]:.3f}',
                             fontsize=12, fontweight='bold')

        plot_thrust_curve(hover_direct_prop, hover_direct['engine_key'],
                          gear_ratio=1.0, ax=axes_hover[0, 1])
        axes_hover[0, 1].set_title(f'Hover-Optimized Direct Drive Thrust Curve\n{hover_direct_prop["name"]} + {hover_direct["engine"]}',
                             fontsize=12, fontweight='bold')

        # Bottom row: Hover-Optimized Geared
        print("Generating Hover-Optimized Geared plots...")
        plot_engine_propeller_matching(hover_geared_prop, hover_geared['engine_key'],
                                       gear_ratio=hover_geared['gear_ratio'], ax=axes_hover[1, 0])
        axes_hover[1, 0].set_title(f'Hover-Optimized Geared Power Matching ({hover_geared["gear_ratio"]:.2f}:1)\n{hover_geared_prop["name"]} + {hover_geared["engine"]}\nFoM={hover_geared["hover_fom"]:.3f}',
                             fontsize=12, fontweight='bold')

        plot_thrust_curve(hover_geared_prop, hover_geared['engine_key'],
                          gear_ratio=hover_geared['gear_ratio'], ax=axes_hover[1, 1])
        axes_hover[1, 1].set_title(f'Hover-Optimized Geared Thrust Curve ({hover_geared["gear_ratio"]:.2f}:1)\n{hover_geared_prop["name"]} + {hover_geared["engine"]}',
                             fontsize=12, fontweight='bold')

        plt.suptitle('Hover-Optimized Propeller-Engine Matching (T/W >= 1.25)\n'
                     f'Vehicle: {VEHICLE_WEIGHT_LB} lb | {N_ROTORS} rotors | Gearbox Efficiency: {GEARBOX_EFFICIENCY*100:.0f}%',
                     fontsize=14, fontweight='bold', y=0.99)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # Save the hover-optimized combined figure
        hover_output_path = os.path.join(SCRIPT_DIR, 'hover_optimized_matching_curves.png')
        plt.savefig(hover_output_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved figure to: {hover_output_path}")

        # Individual hover-optimized plots
        print("\nGenerating individual hover-optimized configuration plots...")

        # Hover-Optimized Direct Drive individual plot
        fig_hover_dd, ax_hover_dd = plt.subplots(figsize=(12, 9))
        plot_engine_propeller_matching(hover_direct_prop, hover_direct['engine_key'],
                                       gear_ratio=1.0, ax=ax_hover_dd,
                                       title_suffix=f'\nT/W = {hover_direct["tw_ratio"]:.2f} | FoM = {hover_direct["hover_fom"]:.3f}')
        plt.tight_layout()
        fig_hover_dd.savefig(os.path.join(SCRIPT_DIR, 'hover_optimized_direct_drive.png'), dpi=150, bbox_inches='tight')
        print("Saved: hover_optimized_direct_drive.png")

        # Hover-Optimized Geared individual plot
        fig_hover_geared, ax_hover_geared = plt.subplots(figsize=(12, 9))
        plot_engine_propeller_matching(hover_geared_prop, hover_geared['engine_key'],
                                       gear_ratio=hover_geared['gear_ratio'], ax=ax_hover_geared,
                                       title_suffix=f'\nT/W = {hover_geared["tw_ratio"]:.2f} | FoM = {hover_geared["hover_fom"]:.3f}')
        plt.tight_layout()
        fig_hover_geared.savefig(os.path.join(SCRIPT_DIR, 'hover_optimized_geared.png'), dpi=150, bbox_inches='tight')
        print("Saved: hover_optimized_geared.png")

        print("\nDone! Generated hover-optimized plots:")
        print("  - hover_optimized_matching_curves.png (combined 2x2)")
        print("  - hover_optimized_direct_drive.png")
        print("  - hover_optimized_geared.png")

    plt.show()


if __name__ == "__main__":
    main()
