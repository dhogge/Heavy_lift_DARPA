"""
Propeller Selection Results Formatter
======================================
Creates presentation-ready output for propeller selection results.

Provides clean, formatted output suitable for:
- Technical presentations
- Reports and documentation
- Quick decision-making summaries
- Markdown export for documentation

Author: Generated for VT Aerospace Capstone
Date: January 2026
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import textwrap

from propeller_selector import (
    SelectionResult, PropellerScore, OperatingPoint, MissionProfile, PropellerSelector
)
from mejzlik_propeller_database import Propeller, get_propeller_database
from desert_aircraft_engine import DesertAircraftEngine, get_engine_database


# =============================================================================
# FORMATTING CONSTANTS
# =============================================================================
BOX_WIDTH = 70
DOUBLE_LINE = "=" * BOX_WIDTH
SINGLE_LINE = "-" * BOX_WIDTH
THIN_LINE = "·" * BOX_WIDTH


def _center(text: str, width: int = BOX_WIDTH) -> str:
    """Center text within a given width."""
    return text.center(width)


def _box_line(text: str, width: int = BOX_WIDTH, align: str = "left") -> str:
    """Create a line for a text box."""
    if align == "center":
        content = text.center(width - 4)
    elif align == "right":
        content = text.rjust(width - 4)
    else:
        content = text.ljust(width - 4)
    return f"│ {content} │"


# =============================================================================
# SUMMARY CARD FORMATTER
# =============================================================================
def format_winner_card(result: SelectionResult) -> str:
    """
    Format the winning propeller as a presentation-ready summary card.

    Parameters
    ----------
    result : SelectionResult
        Complete selection results from PropellerSelector

    Returns
    -------
    str
        Formatted text card for the winning propeller
    """
    prop = result.recommended_propeller
    score = result.all_scores[result.recommended_index]
    op = result.operating_points[result.recommended_index]

    lines = []

    # Header
    lines.append("╔" + "═" * (BOX_WIDTH - 2) + "╗")
    lines.append(_box_line("🏆 RECOMMENDED PROPELLER", align="center"))
    lines.append("╠" + "═" * (BOX_WIDTH - 2) + "╣")

    # Propeller name
    lines.append(_box_line(prop.name, align="center"))
    lines.append(_box_line("", align="center"))

    # Specifications
    lines.append(_box_line("SPECIFICATIONS", align="center"))
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")
    lines.append(_box_line(f"Diameter:     {prop.diameter_in}\""))
    lines.append(_box_line(f"Pitch:        {prop.pitch_in}\""))
    lines.append(_box_line(f"Blades:       {prop.blades}"))
    lines.append(_box_line(f"Weight:       {prop.weight_g} g"))
    lines.append(_box_line(f"Type:         {prop.prop_type}"))
    lines.append(_box_line(f"RPM Limit:    {prop.RPM_limit}"))

    # Operating Point
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")
    lines.append(_box_line("OPERATING POINT", align="center"))
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")

    if score.is_geared:
        lines.append(_box_line(f"Gear Ratio:   {score.gear_ratio:.2f}:1"))
        lines.append(_box_line(f"Engine RPM:   {op.engine_RPM:.0f}"))
        lines.append(_box_line(f"Prop RPM:     {op.RPM:.0f}"))
    else:
        lines.append(_box_line(f"RPM:          {op.RPM:.0f}"))

    lines.append(_box_line(f"Thrust:       {op.thrust_lb:.2f} lb/rotor"))
    lines.append(_box_line(f"Power:        {op.power_hp:.2f} hp/rotor"))
    lines.append(_box_line(f"Tip Mach:     {op.tip_mach:.3f}"))

    # Performance Summary
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")
    lines.append(_box_line("PERFORMANCE", align="center"))
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")
    lines.append(_box_line(f"System T/W:   {score.thrust_to_weight:.2f}"))
    lines.append(_box_line(f"Figure of Merit: {op.figure_of_merit:.3f}"))
    mo_status = "✓ CAPABLE" if score.motor_out_capable else "✗ NOT CAPABLE"
    lines.append(_box_line(f"Motor-Out:    {mo_status}"))

    if score.is_geared and score.thrust_improvement_percent != 0:
        lines.append(_box_line(f"vs Direct:    {score.thrust_improvement_percent:+.1f}% thrust"))

    # Score
    lines.append("├" + "─" * (BOX_WIDTH - 2) + "┤")
    lines.append(_box_line(f"TOTAL SCORE:  {score.total_score:.3f}", align="center"))

    # Footer
    lines.append("╚" + "═" * (BOX_WIDTH - 2) + "╝")

    return "\n".join(lines)


# =============================================================================
# RANKED TABLE FORMATTER
# =============================================================================
def format_rankings_table(result: SelectionResult, top_n: int = 10) -> str:
    """
    Format a clean ranked comparison table.

    Parameters
    ----------
    result : SelectionResult
        Complete selection results
    top_n : int
        Number of top propellers to show (default: 10, 0 = all)

    Returns
    -------
    str
        Formatted ranking table
    """
    # Sort by rank
    props = []
    for i, score in enumerate(result.all_scores):
        op = result.operating_points[i]
        props.append((score, op))
    props.sort(key=lambda x: x[0].rank)

    if top_n > 0:
        props = props[:top_n]

    lines = []

    # Title
    title = f"PROPELLER RANKINGS - {result.mission_profile.value.upper()} MISSION"
    if result.use_gear_optimization:
        title += " (GEAR OPTIMIZED)"

    lines.append("")
    lines.append(DOUBLE_LINE)
    lines.append(_center(title))
    lines.append(DOUBLE_LINE)
    lines.append("")

    # Table header
    if result.use_gear_optimization:
        header = (
            f"{'#':<3} │ {'Propeller':<26} │ {'Ratio':>5} │ "
            f"{'Thrust':>7} │ {'T/W':>5} │ {'FoM':>5} │ {'M-O':>3} │ {'Score':>6}"
        )
        sep = "───┼" + "─" * 28 + "┼" + "─" * 7 + "┼" + "─" * 9 + "┼" + "─" * 7 + "┼" + "─" * 7 + "┼" + "─" * 5 + "┼" + "─" * 8
    else:
        header = (
            f"{'#':<3} │ {'Propeller':<28} │ {'RPM':>5} │ "
            f"{'Thrust':>7} │ {'T/W':>5} │ {'FoM':>5} │ {'M-O':>3} │ {'Score':>6}"
        )
        sep = "───┼" + "─" * 30 + "┼" + "─" * 7 + "┼" + "─" * 9 + "┼" + "─" * 7 + "┼" + "─" * 7 + "┼" + "─" * 5 + "┼" + "─" * 8

    lines.append(header)
    lines.append(sep)

    # Table rows
    for score, op in props:
        mo = "✓" if score.motor_out_capable else "✗"
        rank_str = f"#{score.rank}"

        if result.use_gear_optimization:
            ratio_str = f"{score.gear_ratio:.2f}" if score.is_geared else "1:1"
            row = (
                f"{rank_str:<3} │ {score.propeller_name:<26} │ {ratio_str:>5} │ "
                f"{op.thrust_lb:>6.2f}lb │ {score.thrust_to_weight:>5.2f} │ "
                f"{op.figure_of_merit:>5.3f} │ {mo:^3} │ {score.total_score:>6.3f}"
            )
        else:
            row = (
                f"{rank_str:<3} │ {score.propeller_name:<28} │ {op.RPM:>5.0f} │ "
                f"{op.thrust_lb:>6.2f}lb │ {score.thrust_to_weight:>5.2f} │ "
                f"{op.figure_of_merit:>5.3f} │ {mo:^3} │ {score.total_score:>6.3f}"
            )
        lines.append(row)

    lines.append(sep)
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# KEY METRICS SUMMARY
# =============================================================================
def format_key_metrics(result: SelectionResult, vehicle_weight_lb: float, n_rotors: int) -> str:
    """
    Format key metrics for quick reference.

    Parameters
    ----------
    result : SelectionResult
        Complete selection results
    vehicle_weight_lb : float
        Vehicle weight in pounds
    n_rotors : int
        Number of rotors

    Returns
    -------
    str
        Formatted key metrics summary
    """
    prop = result.recommended_propeller
    score = result.all_scores[result.recommended_index]
    op = result.operating_points[result.recommended_index]

    total_thrust = op.thrust_lb * n_rotors
    total_power = op.power_hp * n_rotors
    max_payload = total_thrust - vehicle_weight_lb if total_thrust > vehicle_weight_lb else 0

    lines = []
    lines.append("")
    lines.append(DOUBLE_LINE)
    lines.append(_center("KEY PERFORMANCE METRICS"))
    lines.append(DOUBLE_LINE)
    lines.append("")

    # System Overview
    lines.append("  SYSTEM OVERVIEW")
    lines.append(THIN_LINE)
    lines.append(f"  Vehicle Weight:        {vehicle_weight_lb:.1f} lb")
    lines.append(f"  Rotor Count:           {n_rotors}")
    lines.append(f"  Propeller:             {prop.name}")
    if score.is_geared:
        lines.append(f"  Gear Ratio:            {score.gear_ratio:.2f}:1")
    lines.append("")

    # Thrust Performance
    lines.append("  THRUST PERFORMANCE")
    lines.append(THIN_LINE)
    lines.append(f"  Per Rotor:             {op.thrust_lb:.2f} lb")
    lines.append(f"  Total System:          {total_thrust:.1f} lb")
    lines.append(f"  Thrust-to-Weight:      {score.thrust_to_weight:.2f}")
    lines.append(f"  Thrust Margin:         {(score.thrust_to_weight - 1) * 100:.1f}%")
    lines.append(f"  Additional Payload:    {max_payload:.1f} lb (at hover)")
    lines.append("")

    # Power Requirements
    lines.append("  POWER REQUIREMENTS")
    lines.append(THIN_LINE)
    lines.append(f"  Per Rotor:             {op.power_hp:.2f} hp")
    lines.append(f"  Total System:          {total_power:.1f} hp")
    lines.append(f"  Disc Loading:          {vehicle_weight_lb / (n_rotors * prop.disk_area_m2 * 10.764):.2f} lb/ft²")
    lines.append("")

    # Efficiency Metrics
    lines.append("  EFFICIENCY METRICS")
    lines.append(THIN_LINE)
    lines.append(f"  Figure of Merit:       {op.figure_of_merit:.3f} ({_fom_rating(op.figure_of_merit)})")
    lines.append(f"  Tip Mach:              {op.tip_mach:.3f} ({_mach_rating(op.tip_mach)})")
    lines.append(f"  Thrust/Power:          {op.thrust_lb / op.power_hp:.2f} lb/hp")
    lines.append("")

    # Safety Status
    lines.append("  SAFETY STATUS")
    lines.append(THIN_LINE)
    mo_str = "✓ CAPABLE" if score.motor_out_capable else "✗ NOT CAPABLE"
    lines.append(f"  Motor-Out Hover:       {mo_str}")
    lines.append(f"  RPM Margin:            {score.rpm_margin:.0f} RPM")
    rpm_status = "✓ ADEQUATE" if score.rpm_margin >= 200 else "⚠ LIMITED"
    lines.append(f"  RPM Headroom:          {rpm_status}")
    lines.append("")

    lines.append(DOUBLE_LINE)
    lines.append("")

    return "\n".join(lines)


def _fom_rating(fom: float) -> str:
    """Convert Figure of Merit to rating string."""
    if fom >= 0.75:
        return "Excellent"
    elif fom >= 0.65:
        return "Good"
    elif fom >= 0.55:
        return "Fair"
    else:
        return "Poor"


def _mach_rating(mach: float) -> str:
    """Convert Tip Mach to rating string."""
    if mach <= 0.50:
        return "Excellent - Low noise"
    elif mach <= 0.60:
        return "Good"
    elif mach <= 0.70:
        return "Acceptable"
    else:
        return "HIGH - Noise/efficiency concerns"


# =============================================================================
# MARKDOWN EXPORT
# =============================================================================
def export_to_markdown(
    result: SelectionResult,
    vehicle_weight_lb: float,
    n_rotors: int,
    engine_name: str = "Unknown"
) -> str:
    """
    Export results to Markdown format for documentation.

    Parameters
    ----------
    result : SelectionResult
        Complete selection results
    vehicle_weight_lb : float
        Vehicle weight in pounds
    n_rotors : int
        Number of rotors
    engine_name : str
        Name of the engine used

    Returns
    -------
    str
        Markdown-formatted results
    """
    prop = result.recommended_propeller
    score = result.all_scores[result.recommended_index]
    op = result.operating_points[result.recommended_index]

    total_thrust = op.thrust_lb * n_rotors

    md = []

    # Title
    md.append("# Propeller Selection Results\n")
    md.append(f"**Mission Profile:** {result.mission_profile.value.title()}\n")
    if result.use_gear_optimization:
        md.append("**Gear Ratio Optimization:** Enabled\n")
    md.append("")

    # Configuration
    md.append("## Configuration\n")
    md.append("| Parameter | Value |")
    md.append("|-----------|-------|")
    md.append(f"| Vehicle Weight | {vehicle_weight_lb} lb |")
    md.append(f"| Rotor Count | {n_rotors} |")
    md.append(f"| Engine | {engine_name} |")
    if result.use_gear_optimization:
        md.append(f"| Gearbox Efficiency | {result.gearbox_efficiency * 100:.1f}% |")
    md.append("")

    # Recommended Propeller
    md.append("## Recommended Propeller\n")
    md.append(f"### {prop.name}\n")
    md.append("| Specification | Value |")
    md.append("|---------------|-------|")
    md.append(f"| Diameter | {prop.diameter_in}\" |")
    md.append(f"| Pitch | {prop.pitch_in}\" |")
    md.append(f"| Blades | {prop.blades} |")
    md.append(f"| Weight | {prop.weight_g} g |")
    md.append(f"| Type | {prop.prop_type} |")
    md.append(f"| RPM Limit | {prop.RPM_limit} |")
    md.append("")

    # Operating Point
    md.append("## Operating Point\n")
    md.append("| Parameter | Value |")
    md.append("|-----------|-------|")
    if score.is_geared:
        md.append(f"| Gear Ratio | {score.gear_ratio:.2f}:1 |")
        md.append(f"| Engine RPM | {op.engine_RPM:.0f} |")
        md.append(f"| Propeller RPM | {op.RPM:.0f} |")
    else:
        md.append(f"| RPM | {op.RPM:.0f} |")
    md.append(f"| Thrust/Rotor | {op.thrust_lb:.2f} lb |")
    md.append(f"| Power/Rotor | {op.power_hp:.2f} hp |")
    md.append(f"| Total Thrust | {total_thrust:.1f} lb |")
    md.append("")

    # Performance
    md.append("## Performance Summary\n")
    md.append("| Metric | Value | Status |")
    md.append("|--------|-------|--------|")

    tw_status = "✅ Good" if score.thrust_to_weight >= 1.5 else "⚠️ Marginal"
    md.append(f"| Thrust-to-Weight | {score.thrust_to_weight:.2f} | {tw_status} |")

    fom_status = "✅ " + _fom_rating(op.figure_of_merit)
    md.append(f"| Figure of Merit | {op.figure_of_merit:.3f} | {fom_status} |")

    mach_status = "✅ OK" if op.tip_mach <= 0.70 else "⚠️ High"
    md.append(f"| Tip Mach | {op.tip_mach:.3f} | {mach_status} |")

    mo_status = "✅ Capable" if score.motor_out_capable else "❌ Not Capable"
    md.append(f"| Motor-Out Hover | - | {mo_status} |")

    if score.is_geared and score.thrust_improvement_percent != 0:
        md.append(f"| Thrust vs Direct Drive | {score.thrust_improvement_percent:+.1f}% | - |")
    md.append("")

    # Rankings Table
    md.append("## Propeller Rankings\n")

    # Sort by rank
    sorted_scores = sorted(enumerate(result.all_scores), key=lambda x: x[1].rank)

    if result.use_gear_optimization:
        md.append("| Rank | Propeller | Gear Ratio | Thrust | T/W | FoM | Score |")
        md.append("|------|-----------|------------|--------|-----|-----|-------|")
    else:
        md.append("| Rank | Propeller | RPM | Thrust | T/W | FoM | Score |")
        md.append("|------|-----------|-----|--------|-----|-----|-------|")

    for idx, s in sorted_scores[:10]:
        op_i = result.operating_points[idx]
        if result.use_gear_optimization:
            ratio_str = f"{s.gear_ratio:.2f}:1" if s.is_geared else "1:1"
            md.append(f"| {s.rank} | {s.propeller_name} | {ratio_str} | "
                     f"{op_i.thrust_lb:.2f} lb | {s.thrust_to_weight:.2f} | "
                     f"{op_i.figure_of_merit:.3f} | {s.total_score:.3f} |")
        else:
            md.append(f"| {s.rank} | {s.propeller_name} | {op_i.RPM:.0f} | "
                     f"{op_i.thrust_lb:.2f} lb | {s.thrust_to_weight:.2f} | "
                     f"{op_i.figure_of_merit:.3f} | {s.total_score:.3f} |")

    md.append("")

    return "\n".join(md)


# =============================================================================
# COMPREHENSIVE FORMATTED OUTPUT
# =============================================================================
def format_results(
    result: SelectionResult,
    vehicle_weight_lb: float,
    n_rotors: int,
    engine_name: str = "Unknown",
    show_rankings: bool = True,
    top_n: int = 5
) -> str:
    """
    Generate comprehensive formatted results for presentation.

    This is the main function to call for presentation-ready output.

    Parameters
    ----------
    result : SelectionResult
        Complete selection results from PropellerSelector
    vehicle_weight_lb : float
        Vehicle weight in pounds
    n_rotors : int
        Number of rotors
    engine_name : str
        Name of the engine used
    show_rankings : bool
        Include ranking table (default: True)
    top_n : int
        Number of propellers to show in ranking (default: 5)

    Returns
    -------
    str
        Complete formatted output ready for presentation
    """
    sections = []

    # Header
    header = f"""
{'='*BOX_WIDTH}
{_center('PROPELLER SELECTION RESULTS')}
{_center(f'{result.mission_profile.value.upper()} MISSION PROFILE')}
{'='*BOX_WIDTH}

  Engine:          {engine_name}
  Vehicle Weight:  {vehicle_weight_lb:.1f} lb
  Rotor Count:     {n_rotors}
"""
    if result.use_gear_optimization:
        header += f"  Gear Optimization: ENABLED ({result.gearbox_efficiency*100:.1f}% efficiency)\n"

    sections.append(header)

    # Winner Card
    sections.append(format_winner_card(result))

    # Key Metrics
    sections.append(format_key_metrics(result, vehicle_weight_lb, n_rotors))

    # Rankings Table
    if show_rankings:
        sections.append(format_rankings_table(result, top_n=top_n))

    return "\n".join(sections)


# =============================================================================
# QUICK SUMMARY (ONE-LINER)
# =============================================================================
def format_quick_summary(result: SelectionResult, n_rotors: int = 8) -> str:
    """
    Generate a one-line summary for quick reference.

    Parameters
    ----------
    result : SelectionResult
        Selection results
    n_rotors : int
        Number of rotors

    Returns
    -------
    str
        One-line summary
    """
    prop = result.recommended_propeller
    score = result.all_scores[result.recommended_index]
    op = result.operating_points[result.recommended_index]

    total_thrust = op.thrust_lb * n_rotors

    if score.is_geared:
        return (f"BEST: {prop.name} @ {score.gear_ratio:.2f}:1 → "
                f"{total_thrust:.1f} lb total, T/W={score.thrust_to_weight:.2f}, "
                f"FoM={op.figure_of_merit:.3f}")
    else:
        return (f"BEST: {prop.name} @ {op.RPM:.0f} RPM → "
                f"{total_thrust:.1f} lb total, T/W={score.thrust_to_weight:.2f}, "
                f"FoM={op.figure_of_merit:.3f}")


# =============================================================================
# DEMO / MAIN
# =============================================================================
def run_formatted_demo():
    """
    Run the propeller selection and display formatted results.
    """
    # Setup
    engine = DesertAircraftEngine()
    propellers = get_propeller_database()

    vehicle_weight_lb = 205.0
    n_rotors = 8

    # Create selector
    selector = PropellerSelector(
        engine=engine,
        vehicle_weight_lb=vehicle_weight_lb,
        n_rotors=n_rotors,
        altitude_ft=0,
        temperature_C=15,
        gearbox_efficiency=0.95
    )

    # Run selection with gear ratio optimization
    result = selector.select_best_propeller(
        propellers,
        mission=MissionProfile.PAYLOAD,
        verbose=False,  # We'll use our own formatting
        optimize_gear_ratio=True
    )

    # Display formatted results
    print(format_results(
        result,
        vehicle_weight_lb=vehicle_weight_lb,
        n_rotors=n_rotors,
        engine_name=engine.name,
        show_rankings=True,
        top_n=5
    ))

    # Quick summary
    print("\n" + "=" * BOX_WIDTH)
    print("QUICK SUMMARY:")
    print(format_quick_summary(result, n_rotors))
    print("=" * BOX_WIDTH)

    # Export markdown
    md_content = export_to_markdown(
        result,
        vehicle_weight_lb=vehicle_weight_lb,
        n_rotors=n_rotors,
        engine_name=engine.name
    )

    with open('propeller_selection_results.md', 'w') as f:
        f.write(md_content)
    print("\nMarkdown export saved to: propeller_selection_results.md")

    return result


if __name__ == "__main__":
    run_formatted_demo()
