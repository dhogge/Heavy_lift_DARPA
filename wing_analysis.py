# =====================================================================
# FUEL BURN OVER 180 DEGREE TURN
# =====================================================================
def print_fuel_burn_180_turn():
    """Print fuel burn for a single 180-degree turn at cruise speed, laden, with and without wing."""
    eng, prop, n_rotors, fuel_key = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    speed_fps = CRUISE_SPEED_KTS * KTS_TO_FPS
    turn_time = TURN_ARC_FT / speed_fps
    results = []
    for with_wing in [False, True]:
        wlf = WING_LIFT_FRACTION if with_wing else 0.0
        wt = gross
        fuel_ml_turn = 0.0
        for t in np.arange(0, turn_time, DT_SEC):
            actual_dt = min(DT_SEC, turn_time - t)
            T_rot, _ = turn_thrust_per_rotor(wt, speed_fps, TURN_RADIUS_FT, n_rotors, with_wing, wing_frac=wlf)
            T_rot_N = T_rot * LB_TO_N
            p_rpm, e_rpm = find_rpm_clamped(prop, eng, T_rot_N)
            if p_rpm is None:
                hover_N = (wt / n_rotors) * LB_TO_N
                p_rpm, e_rpm = find_rpm_clamped(prop, eng, hover_N)
            if p_rpm is None:
                break
            fr = FuelModule.get_consumption(fuel_key, e_rpm)
            step = fr * n_rotors * (actual_dt / 60.0)
            fuel_ml_turn += step
            wt -= step * FUEL_DENSITY_LB_PER_ML
        results.append(fuel_ml_turn)
    print(f"  No wing:   {results[0]:.1f} ml  ({results[0]*FUEL_DENSITY_LB_PER_ML:.3f} lb)")
    print(f"  With wing: {results[1]:.1f} ml  ({results[1]*FUEL_DENSITY_LB_PER_ML:.3f} lb)")

"""
Wing assumptions:
L/D = 10
Constant lift
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from Prop_eng import (
    ENGINES, PROPELLERS, Drone_weight, Payload_weight,
    calc_thrust_N, calc_power_hp, calc_power_W,
    find_hover_rpm, get_engine_power_interp
)
from Fuel import FuelModule
from mission_simulation import (
    LB_TO_N, NM_TO_FT, KTS_TO_FPS,
    RHO_SL_IMP, RHO_SL_SI, FUEL_DENSITY_LB_PER_ML, DT_SEC,
    get_fuel_key, FUEL_LOAD_LB,
    EQUIV_FLAT_PLATE_AREA_SQFT, CLIMB_RATE_FPM
)

# =====================================================================
# MISSION PARAMETERS
# =====================================================================
CRUISE_ALTITUDE_FT = 250  
CRUISE_SPEED_KTS = 20.0   
turn_speed_kts = 20.0

# Track geometry
LANE_LENGTH_FT = 1000.0   
LANE_WIDTH_FT = 100.0 
TURN_RADIUS_FT = LANE_WIDTH_FT / 2.0  

# Mission distances
LADEN_DISTANCE_NM = 4.0
UNLADEN_DISTANCE_NM = 1.0

# Lap geometry 
TURN_ARC_FT = np.pi * TURN_RADIUS_FT  
LAP_DISTANCE_FT = 2 * LANE_LENGTH_FT + 2 * TURN_ARC_FT
LAP_DISTANCE_NM = LAP_DISTANCE_FT / NM_TO_FT

# Wing parameters
WING_LIFT_FRACTION = 0.60
WING_LD = 10.0

# Vehicle
ENGINE_KEY = 'DA-70'
PROP_IDX = 4 
LABEL = 'DA-70 x6'

G_FT = 32.174 


# =====================================================================
# CORE HELPERS
# =====================================================================
def get_config():
    """Return engine, prop, n_rotors, fuel_key."""
    eng = ENGINES[ENGINE_KEY]
    prop = PROPELLERS[PROP_IDX]
    return eng, prop, eng['n_rotors'], get_fuel_key(ENGINE_KEY)


def find_rpm_clamped(prop, eng, thrust_N):
    """Find prop RPM for thrust, clamp to engine idle. Returns (p_rpm, e_rpm) or (None, None)."""
    p_rpm = find_hover_rpm(prop, thrust_N)
    if p_rpm is None:
        return None, None
    e_rpm = p_rpm  # direct drive
    if e_rpm < eng['RPM'][0]:
        e_rpm = float(eng['RPM'][0])
        p_rpm = e_rpm
    if e_rpm > eng['RPM'][-1]:
        return None, None
    return p_rpm, e_rpm


def cruise_thrust_per_rotor(weight_lb, speed_fps, n_rotors, with_wing=False,
                            wing_frac=None):
    """Compute thrust per rotor during level straight cruise."""
    frac = wing_frac if wing_frac is not None else WING_LIFT_FRACTION
    drag_flat = 0.5 * RHO_SL_IMP * speed_fps ** 2 * EQUIV_FLAT_PLATE_AREA_SQFT

    if with_wing:
        L_wing = frac * weight_lb
        D_wing = L_wing / WING_LD
        W_rotor = (1.0 - frac) * weight_lb
        D_total = drag_flat + D_wing
        total = np.sqrt(W_rotor ** 2 + D_total ** 2)
    else:
        total = np.sqrt(weight_lb ** 2 + drag_flat ** 2)

    return total / n_rotors


def turn_thrust_per_rotor(weight_lb, speed_fps, turn_radius_ft, n_rotors,
                          with_wing=False, wing_frac=None):
    """
    tan(phi) = V^2 / (g * R)
    """
    frac = wing_frac if wing_frac is not None else WING_LIFT_FRACTION
    tan_phi = speed_fps ** 2 / (G_FT * turn_radius_ft)
    phi = np.arctan(tan_phi)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    W = weight_lb

    if with_wing:
        L_wing = frac * W
        rotor_vert = max(W - L_wing * cos_phi, 0.0)
        rotor_cent = max(W * tan_phi - L_wing * sin_phi, 0.0)
        total = np.sqrt(rotor_vert ** 2 + rotor_cent ** 2)
    else:
        total = W / cos_phi

    return total / n_rotors, np.degrees(phi)


def check_feasibility(prop, eng, thrust_per_rotor_N):
    """Check if the prop+engine can produce the required thrust."""
    p_rpm = find_hover_rpm(prop, thrust_per_rotor_N)
    if p_rpm is None or p_rpm > prop['RPM_limit']:
        return False
    actual_T = calc_thrust_N(prop, p_rpm)
    if actual_T < thrust_per_rotor_N * 0.95:
        return False
    e_rpm = p_rpm
    if e_rpm < eng['RPM'][0]:
        e_rpm = float(eng['RPM'][0])
    if e_rpm > eng['RPM'][-1]:
        return False
    required_hp = calc_power_hp(prop, p_rpm)
    interp = get_engine_power_interp(ENGINE_KEY)
    available_hp = float(interp(e_rpm))
    if required_hp > available_hp * 1.005:
        return False
    return True


# =====================================================================
# RACETRACK MISSION SIMULATION
# =====================================================================
def simulate_racetrack_mission(with_wing=False, wing_lift_frac=None):

    wlf = wing_lift_frac if wing_lift_frac is not None else WING_LIFT_FRACTION
    eng, prop, n_rotors, fuel_key = get_config()
    speed_fps = CRUISE_SPEED_KTS * KTS_TO_FPS
    turn_spd_fps = (turn_speed_kts * KTS_TO_FPS if turn_speed_kts is not None
                    else speed_fps)

    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    w = gross

    # Precompute lap structure
    straight_time = LANE_LENGTH_FT / speed_fps
    turn_time = TURN_ARC_FT / speed_fps 
    lap_time = 2 * straight_time + 2 * turn_time     

    phases = []

    def sim_hover(weight_lb, climb=True, label="Hover"):
        nonlocal w
        dur = (CRUISE_ALTITUDE_FT / CLIMB_RATE_FPM) * 60.0
        climb_fps = CLIMB_RATE_FPM / 60.0
        fuel_ml = 0.0
        wt = weight_lb

        for _ in np.arange(0, dur, DT_SEC):
            thrust_N = (wt / n_rotors) * LB_TO_N
            diam_m = prop['diameter_in'] * 0.0254
            disk = np.pi * (diam_m / 2) ** 2
            vi = np.sqrt(max(thrust_N, 0.1) / (2 * RHO_SL_SI * disk))
            if climb:
                factor = min(1.0 + (climb_fps * 0.3048) / (2 * vi), 1.30)
            else:
                factor = max(1.0 - (climb_fps * 0.3048) / (2 * vi), 0.70)
            t_needed = thrust_N * factor
            p_rpm, e_rpm = find_rpm_clamped(prop, eng, t_needed)
            if p_rpm is None:
                p_rpm, e_rpm = find_rpm_clamped(prop, eng, thrust_N)
            if p_rpm is None:
                break
            fr = FuelModule.get_consumption(fuel_key, e_rpm)
            step = fr * n_rotors * (DT_SEC / 60.0)
            fuel_ml += step
            wt -= step * FUEL_DENSITY_LB_PER_ML

        w = wt
        phases.append({'name': label, 'fuel_ml': fuel_ml,
                       'fuel_lb': fuel_ml * FUEL_DENSITY_LB_PER_ML,
                       'duration_sec': dur, 'type': 'hover'})

    def sim_racetrack(distance_nm, weight_lb, label="Racetrack"):
        nonlocal w
        total_dist_ft = distance_nm * NM_TO_FT
        wt = weight_lb
        fuel_ml_straight = 0.0
        fuel_ml_turn = 0.0
        time_straight = 0.0
        time_turn = 0.0
        n_turns = 0
        dist_covered = 0.0


        segment_cycle = [
            ('straight', LANE_LENGTH_FT, straight_time),
            ('turn', TURN_ARC_FT, turn_time),
            ('straight', LANE_LENGTH_FT, straight_time),
            ('turn', TURN_ARC_FT, turn_time),
        ]

        while dist_covered < total_dist_ft:
            for seg_type, seg_dist, seg_time in segment_cycle:
                remaining = total_dist_ft - dist_covered
                if remaining <= 0:
                    break

                if seg_dist > remaining:
                    frac = remaining / seg_dist
                    seg_dist = remaining
                    seg_time = seg_time * frac

                for t in np.arange(0, seg_time, DT_SEC):
                    actual_dt = min(DT_SEC, seg_time - t)

                    if seg_type == 'straight':
                        T_rot = cruise_thrust_per_rotor(wt, speed_fps, n_rotors,
                                                        with_wing, wing_frac=wlf)
                    else:
                        T_rot, _ = turn_thrust_per_rotor(wt, speed_fps, TURN_RADIUS_FT,
                                                          n_rotors, with_wing,
                                                          wing_frac=wlf)

                    T_rot_N = T_rot * LB_TO_N
                    p_rpm, e_rpm = find_rpm_clamped(prop, eng, T_rot_N)
                    if p_rpm is None:
                        hover_N = (wt / n_rotors) * LB_TO_N
                        p_rpm, e_rpm = find_rpm_clamped(prop, eng, hover_N)
                    if p_rpm is None:
                        break

                    fr = FuelModule.get_consumption(fuel_key, e_rpm)
                    step = fr * n_rotors * (actual_dt / 60.0)

                    if seg_type == 'straight':
                        fuel_ml_straight += step
                        time_straight += actual_dt
                    else:
                        fuel_ml_turn += step
                        time_turn += actual_dt

                    wt -= step * FUEL_DENSITY_LB_PER_ML

                dist_covered += seg_dist
                if seg_type == 'turn':
                    n_turns += 1

        total_fuel = fuel_ml_straight + fuel_ml_turn
        total_time = time_straight + time_turn
        w = wt

        phases.append({
            'name': label, 'fuel_ml': total_fuel,
            'fuel_lb': total_fuel * FUEL_DENSITY_LB_PER_ML,
            'duration_sec': total_time, 'type': 'racetrack',
            'fuel_ml_straight': fuel_ml_straight,
            'fuel_ml_turn': fuel_ml_turn,
            'time_straight': time_straight,
            'time_turn': time_turn,
            'n_turns': n_turns,
        })

    # MISSION

    # Hover climb laden
    sim_hover(w, climb=True, label="Hover Climb (laden)")

    # Cruise 4 nm laden
    sim_racetrack(LADEN_DISTANCE_NM, w, label=f"Racetrack {LADEN_DISTANCE_NM:.0f} nm (laden)")

    # Hover descend + payload drop
    sim_hover(w, climb=False, label="Hover Descend (laden)")
    w -= Payload_weight
    phases.append({'name': 'Payload Drop', 'fuel_ml': 0.0, 'fuel_lb': 0.0,
                   'duration_sec': 0.0, 'type': 'drop'})

    # Hover climb unladen
    sim_hover(w, climb=True, label="Hover Climb (unladen)")

    # Cruise 1 nm unladen
    sim_racetrack(UNLADEN_DISTANCE_NM, w, label=f"Racetrack {UNLADEN_DISTANCE_NM:.0f} nm (unladen)")

    # Hover descend land
    sim_hover(w, climb=False, label="Hover Descend (land)")

    return phases


# =====================================================================
# CORNERING ANALYSIS
# =====================================================================
def analyze_turn_envelope():

    eng, prop, n_rotors, fuel_key = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB

    speeds_kts = np.arange(5, 35, 1)
    results_nw = []
    results_w = []

    for spd in speeds_kts:
        V_fps = spd * KTS_TO_FPS

        for with_wing, result_list in [(False, results_nw), (True, results_w)]:
            T_rot, phi_deg = turn_thrust_per_rotor(gross, V_fps, TURN_RADIUS_FT,
                                                    n_rotors, with_wing)
            T_rot_N = T_rot * LB_TO_N
            feasible = check_feasibility(prop, eng, T_rot_N)

            p_rpm, e_rpm = find_rpm_clamped(prop, eng, T_rot_N)
            power_hp = calc_power_hp(prop, p_rpm) if p_rpm else 0
            fuel_rate = FuelModule.get_consumption(fuel_key, e_rpm) if e_rpm else 0

            result_list.append({
                'speed_kts': spd,
                'phi_deg': phi_deg,
                'thrust_per_rotor_lb': T_rot,
                'rpm': p_rpm if p_rpm else 0,
                'power_hp': power_hp,
                'fuel_rate_ml_min': fuel_rate,
                'feasible': feasible,
            })

    return speeds_kts, results_nw, results_w


def analyze_bank_angles():
    eng, prop, n_rotors, fuel_key = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    V_fps = CRUISE_SPEED_KTS * KTS_TO_FPS

    bank_angles = np.arange(10, 75, 5)
    results_nw = []
    results_w = []

    for phi_deg in bank_angles:
        phi = np.radians(phi_deg)
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        tan_phi = np.tan(phi)

        R_ft = V_fps ** 2 / (G_FT * tan_phi)
        omega_deg = np.degrees(G_FT * tan_phi / V_fps)
        load_factor = 1.0 / cos_phi

        for with_wing, result_list in [(False, results_nw), (True, results_w)]:
            W = gross
            if with_wing:
                L_wing = WING_LIFT_FRACTION * W
                rotor_vert = max(W - L_wing * cos_phi, 0.0)
                rotor_cent = max(W * tan_phi - L_wing * sin_phi, 0.0)
                thrust_total = np.sqrt(rotor_vert ** 2 + rotor_cent ** 2)
            else:
                thrust_total = W / cos_phi

            T_rot = thrust_total / n_rotors
            T_rot_N = T_rot * LB_TO_N
            feasible = check_feasibility(prop, eng, T_rot_N)

            p_rpm, e_rpm = find_rpm_clamped(prop, eng, T_rot_N)
            power_hp = calc_power_hp(prop, p_rpm) if p_rpm else 0
            fuel_rate = FuelModule.get_consumption(fuel_key, e_rpm) if e_rpm else 0

            result_list.append({
                'phi_deg': phi_deg,
                'turn_radius_ft': R_ft,
                'turn_rate_deg_s': omega_deg,
                'load_factor': load_factor,
                'thrust_per_rotor_lb': T_rot,
                'rpm': p_rpm if p_rpm else 0,
                'power_hp': power_hp,
                'fuel_rate_ml_min': fuel_rate,
                'feasible': feasible,
            })

    return bank_angles, results_nw, results_w


def find_max_turn_speed(with_wing=False):
    eng, prop, n_rotors, _ = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB

    lo, hi = 1.0, 50.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        V_fps = mid * KTS_TO_FPS
        T_rot, _ = turn_thrust_per_rotor(gross, V_fps, TURN_RADIUS_FT, n_rotors, with_wing)
        T_rot_N = T_rot * LB_TO_N
        if check_feasibility(prop, eng, T_rot_N):
            lo = mid
        else:
            hi = mid
    return lo


def find_max_bank_angle(with_wing=False):
    eng, prop, n_rotors, _ = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    V_fps = CRUISE_SPEED_KTS * KTS_TO_FPS

    lo, hi = 5.0, 80.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        phi = np.radians(mid)
        cos_phi, sin_phi, tan_phi = np.cos(phi), np.sin(phi), np.tan(phi)
        W = gross
        if with_wing:
            L_wing = WING_LIFT_FRACTION * W
            rotor_vert = max(W - L_wing * cos_phi, 0.0)
            rotor_cent = max(W * tan_phi - L_wing * sin_phi, 0.0)
            total = np.sqrt(rotor_vert ** 2 + rotor_cent ** 2)
        else:
            total = W / cos_phi
        T_rot_N = (total / n_rotors) * LB_TO_N
        if check_feasibility(prop, eng, T_rot_N):
            lo = mid
        else:
            hi = mid
    return lo


# =====================================================================
# PRINTING
# =====================================================================
def print_track_info():
    speed_fps = CRUISE_SPEED_KTS * KTS_TO_FPS
    n_laps_laden = (LADEN_DISTANCE_NM * NM_TO_FT) / LAP_DISTANCE_FT
    n_laps_unladen = (UNLADEN_DISTANCE_NM * NM_TO_FT) / LAP_DISTANCE_FT

    tan_phi = speed_fps ** 2 / (G_FT * TURN_RADIUS_FT)
    phi_deg = np.degrees(np.arctan(tan_phi))

    print(f"\n  Track Geometry:")
    print(f"    Lane:        {LANE_LENGTH_FT:.0f} x {LANE_WIDTH_FT:.0f} ft")
    print(f"    Turn radius: {TURN_RADIUS_FT:.0f} ft (half lane width)")
    print(f"    Lap:         2 x {LANE_LENGTH_FT:.0f}ft straight + 2 x 180° turn = {LAP_DISTANCE_FT:.0f} ft ({LAP_DISTANCE_NM:.3f} nm)")
    print(f"    Laden laps:  {n_laps_laden:.1f}  (~{n_laps_laden*2:.0f} turns)")
    print(f"    Unladen laps: {n_laps_unladen:.1f}  (~{n_laps_unladen*2:.0f} turns)")
    print(f"    Bank for R={TURN_RADIUS_FT:.0f}ft at {CRUISE_SPEED_KTS:.0f}kts: {phi_deg:.1f}°")


def print_fuel_table(phases_nw, phases_w):
    """Side-by-side fuel comparison with straight/turn breakdown."""
    print(f"\n  {'─' * 90}")
    print(f"  {LABEL}  |  Wing: {WING_LIFT_FRACTION*100:.0f}% cruise lift, L/D={WING_LD:.0f}, 0 lb penalty")
    print(f"  {'─' * 90}")
    print(f"  {'Phase':<32} {'No Wing':>10} {'With Wing':>10} {'Delta':>10} {'Delta':>10}")
    print(f"  {'':32} {'(ml)':>10} {'(ml)':>10} {'(ml)':>10} {'(lb)':>10}")
    print(f"  {'─' * 90}")

    total_nw = total_wg = 0
    for nw, wg in zip(phases_nw, phases_w):
        d_ml = wg['fuel_ml'] - nw['fuel_ml']
        d_lb = d_ml * FUEL_DENSITY_LB_PER_ML
        total_nw += nw['fuel_ml']
        total_wg += wg['fuel_ml']
        sign = "+" if d_ml >= 0 else ""
        if nw['fuel_ml'] == 0 and wg['fuel_ml'] == 0:
            print(f"  {nw['name']:<32} {'─':>10} {'─':>10} {'─':>10} {'─':>10}")
        else:
            print(f"  {nw['name']:<32} {nw['fuel_ml']:>10.1f} {wg['fuel_ml']:>10.1f} "
                  f"{sign}{d_ml:>9.1f} {sign}{d_lb:>9.3f}")

        # Sub-breakdown for racetrack phases
        if nw.get('type') == 'racetrack' and nw['fuel_ml'] > 0:
            print(f"  {'    └─ Straights':<32} {nw['fuel_ml_straight']:>10.1f} {wg['fuel_ml_straight']:>10.1f} "
                  f"{'':>10} {'':>10}")
            print(f"  {'    └─ Turns':<32} {nw['fuel_ml_turn']:>10.1f} {wg['fuel_ml_turn']:>10.1f} "
                  f"{'':>10} {'':>10}")

    d_total_ml = total_wg - total_nw
    d_total_lb = d_total_ml * FUEL_DENSITY_LB_PER_ML
    sign = "+" if d_total_ml >= 0 else ""
    print(f"  {'─' * 90}")
    print(f"  {'TOTAL':<32} {total_nw:>10.1f} {total_wg:>10.1f} "
          f"{sign}{d_total_ml:>9.1f} {sign}{d_total_lb:>9.3f}")

    if d_total_lb < 0:
        print(f"\n  >>> Net fuel savings: {-d_total_lb:.3f} lb  ({-d_total_ml:.0f} ml)")


def print_cornering_table(bank_angles, turns_nw, turns_w):
    """Print cornering comparison at various bank angles."""
    print(f"\n  {'─' * 105}")
    print(f"  CORNERING {LABEL}  |  {CRUISE_SPEED_KTS:.0f} kts  |  "
          f"Wing: {WING_LIFT_FRACTION*100:.0f}% lift (constant in turns)")
    print(f"  {'─' * 105}")
    print(f"  {'Bank':>6} {'Radius':>8} {'Rate':>8} {'Load':>6} │ "
          f"{'T/rot(lb)':>10} {'RPM':>7} {'P(hp)':>7} │ "
          f"{'T/rot(lb)':>10} {'RPM':>7} {'P(hp)':>7} │ {'T save':>7}")
    print(f"  {'(deg)':>6} {'(ft)':>8} {'(°/s)':>8} {'(g)':>6} │ "
          f"{'No Wing':>10} {'':>7} {'':>7} │ "
          f"{'Wing':>10} {'':>7} {'':>7} │ {'(%)':>7}")
    print(f"  {'─' * 105}")

    for nw, w in zip(turns_nw, turns_w):
        phi = nw['phi_deg']
        R = nw['turn_radius_ft']
        omega = nw['turn_rate_deg_s']
        n = nw['load_factor']

        nw_rpm = f"{nw['rpm']:>7.0f}" if nw['feasible'] else f"{'─':>7}"
        w_rpm = f"{w['rpm']:>7.0f}" if w['feasible'] else f"{'─':>7}"
        nw_pwr = f"{nw['power_hp']:>7.2f}" if nw['feasible'] else f"{'─':>7}"
        w_pwr = f"{w['power_hp']:>7.2f}" if w['feasible'] else f"{'─':>7}"

        if nw['feasible'] and w['feasible']:
            pct = (1.0 - w['thrust_per_rotor_lb'] / nw['thrust_per_rotor_lb']) * 100
            sav = f"{pct:>6.1f}%"
        else:
            sav = "  N/A  "

        print(f"  {phi:>6.0f} {R:>8.0f} {omega:>8.1f} {n:>6.2f} │ "
              f"{nw['thrust_per_rotor_lb']:>10.2f} {nw_rpm} {nw_pwr} │ "
              f"{w['thrust_per_rotor_lb']:>10.2f} {w_rpm} {w_pwr} │ {sav}")

    print(f"  {'─' * 105}")


def print_speed_envelope(speeds_kts, results_nw, results_w):
    """Print max speed for turns at track radius."""
    print(f"\n  {'─' * 75}")
    print(f"  TURN SPEED ENVELOPE R={TURN_RADIUS_FT:.0f} ft (track turns)")
    print(f"  {'─' * 75}")
    print(f"  {'Speed':>7} {'Bank':>7} │ {'T/rot':>8} {'Feas':>5} │ {'T/rot':>8} {'Feas':>5} │ {'Save':>6}")
    print(f"  {'(kts)':>7} {'(deg)':>7} │ {'No Wing':>8} {'':>5} │ {'Wing':>8} {'':>5} │ {'(%)':>6}")
    print(f"  {'─' * 75}")

    for nw, w in zip(results_nw, results_w):
        phi = nw['phi_deg']
        nw_f = "yes" if nw['feasible'] else "NO"
        w_f = "yes" if w['feasible'] else "NO"
        if nw['feasible'] and w['feasible']:
            pct = (1.0 - w['thrust_per_rotor_lb'] / nw['thrust_per_rotor_lb']) * 100
            sav = f"{pct:>5.1f}%"
        else:
            sav = "  N/A "

        print(f"  {nw['speed_kts']:>7.0f} {phi:>7.1f} │ "
              f"{nw['thrust_per_rotor_lb']:>8.2f} {nw_f:>5} │ "
              f"{w['thrust_per_rotor_lb']:>8.2f} {w_f:>5} │ {sav}")

    print(f"  {'─' * 75}")


# =====================================================================
# PLOTS
# =====================================================================
def generate_plots(phases_nw, phases_w, speeds_kts, spd_nw, spd_w,
                   bank_angles, ba_nw, ba_w, max_phi_nw, max_phi_w,
                   max_spd_nw, max_spd_w):
    """Generate comparison plots."""
    fig = plt.figure(figsize=(16, 22))
    gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)
    C_NW = '#64748b'
    C_W = '#059669'

    eng, prop, n_rotors, _ = get_config()

    ax1 = fig.add_subplot(gs[0, 0])
    names = []
    nw_fuel = []
    wg_fuel = []
    for nw, wg in zip(phases_nw, phases_w):
        if nw['fuel_ml'] > 0:
            names.append(nw['name'].replace(' (laden)', '\n(laden)').replace(' (unladen)', '\n(unladen)').replace(' (land)', '\n(land)'))
            nw_fuel.append(nw['fuel_ml'])
            wg_fuel.append(wg['fuel_ml'])

    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w/2, nw_fuel, w, label='No Wing', color=C_NW, alpha=0.8)
    ax1.bar(x + w/2, wg_fuel, w, label='With Wing', color=C_W, alpha=0.8)
    for i in range(len(x)):
        ax1.text(x[i] - w/2, nw_fuel[i] + 2, f'{nw_fuel[i]:.0f}', ha='center', fontsize=7, color=C_NW)
        ax1.text(x[i] + w/2, wg_fuel[i] + 2, f'{wg_fuel[i]:.0f}', ha='center', fontsize=7, color=C_W)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7)
    ax1.set_ylabel('Fuel (ml)')
    ax1.set_title('Fuel by Phase (Racetrack Mission)', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    ax2 = fig.add_subplot(gs[0, 1])
    rt_phases_nw = [p for p in phases_nw if p.get('type') == 'racetrack']
    rt_phases_w = [p for p in phases_w if p.get('type') == 'racetrack']
    rt_names = []
    nw_str_fuel = []
    nw_trn_fuel = []
    w_str_fuel = []
    w_trn_fuel = []
    for nw_p, w_p in zip(rt_phases_nw, rt_phases_w):
        short_name = nw_p['name'].replace('Racetrack ', '').replace(' nm ', 'nm\n')
        rt_names.append(short_name)
        nw_str_fuel.append(nw_p['fuel_ml_straight'])
        nw_trn_fuel.append(nw_p['fuel_ml_turn'])
        w_str_fuel.append(w_p['fuel_ml_straight'])
        w_trn_fuel.append(w_p['fuel_ml_turn'])

    x2 = np.arange(len(rt_names))
    bw = 0.2
    ax2.bar(x2 - 1.5*bw, nw_str_fuel, bw, label='No Wing Straights', color=C_NW, alpha=0.5)
    ax2.bar(x2 - 0.5*bw, nw_trn_fuel, bw, label='No Wing Turns', color=C_NW, alpha=0.9)
    ax2.bar(x2 + 0.5*bw, w_str_fuel, bw, label='Wing Straights', color=C_W, alpha=0.5)
    ax2.bar(x2 + 1.5*bw, w_trn_fuel, bw, label='Wing Turns', color=C_W, alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rt_names, fontsize=9)
    ax2.set_ylabel('Fuel (ml)')
    ax2.set_title('Racetrack: Straights vs Turns Fuel', fontweight='bold')
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3, axis='y')

    ax3 = fig.add_subplot(gs[1, 0])
    spd_nw_feas = [r['speed_kts'] for r in spd_nw if r['feasible']]
    spd_nw_T = [r['thrust_per_rotor_lb'] for r in spd_nw if r['feasible']]
    spd_w_feas = [r['speed_kts'] for r in spd_w if r['feasible']]
    spd_w_T = [r['thrust_per_rotor_lb'] for r in spd_w if r['feasible']]
    ax3.plot(spd_nw_feas, spd_nw_T, 'o--', color=C_NW, linewidth=2, label='No Wing', alpha=0.8, markersize=4)
    ax3.plot(spd_w_feas, spd_w_T, 's-', color=C_W, linewidth=2, label='With Wing', markersize=4)
    ax3.axvline(max_spd_nw, color=C_NW, linestyle=':', alpha=0.5,
                label=f'Max no-wing: {max_spd_nw:.1f} kts')
    ax3.axvline(max_spd_w, color=C_W, linestyle='-.', alpha=0.5,
                label=f'Max wing: {max_spd_w:.1f} kts')
    ax3.axvline(CRUISE_SPEED_KTS, color='orange', linestyle='-', alpha=0.3,
                label=f'Cruise: {CRUISE_SPEED_KTS:.0f} kts')
    ax3.set_xlabel('Speed (kts)')
    ax3.set_ylabel('Thrust per Rotor (lb)')
    ax3.set_title(f'Turn Speed Envelope (R={TURN_RADIUS_FT:.0f} ft)', fontweight='bold')
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1])
    ba_nw_feas = [r['phi_deg'] for r in ba_nw if r['feasible']]
    ba_nw_T = [r['thrust_per_rotor_lb'] for r in ba_nw if r['feasible']]
    ba_w_feas = [r['phi_deg'] for r in ba_w if r['feasible']]
    ba_w_T = [r['thrust_per_rotor_lb'] for r in ba_w if r['feasible']]
    ax4.plot(ba_nw_feas, ba_nw_T, 'o--', color=C_NW, linewidth=2, label='No Wing', alpha=0.8)
    ax4.plot(ba_w_feas, ba_w_T, 's-', color=C_W, linewidth=2, label='With Wing')
    ax4.axvline(max_phi_nw, color=C_NW, linestyle=':', alpha=0.5,
                label=f'Max no-wing: {max_phi_nw:.0f}°')
    ax4.axvline(max_phi_w, color=C_W, linestyle='-.', alpha=0.5,
                label=f'Max wing: {max_phi_w:.0f}°')
    V_fps = CRUISE_SPEED_KTS * KTS_TO_FPS
    track_phi = np.degrees(np.arctan(V_fps**2 / (G_FT * TURN_RADIUS_FT)))
    ax4.axvline(track_phi, color='orange', linestyle='-', alpha=0.3,
                label=f'Track turn: {track_phi:.0f}°')
    ax4.set_xlabel('Bank Angle (deg)')
    ax4.set_ylabel('Thrust per Rotor (lb)')
    ax4.set_title(f'Bank Angle Envelope ({CRUISE_SPEED_KTS:.0f} kts)', fontweight='bold')
    ax4.legend(fontsize=7)
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[2, 0])
    phis_s, savings = [], []
    for nw_t, w_t in zip(ba_nw, ba_w):
        if nw_t['feasible'] and w_t['feasible']:
            phis_s.append(nw_t['phi_deg'])
            savings.append((1.0 - w_t['thrust_per_rotor_lb'] / nw_t['thrust_per_rotor_lb']) * 100)
    ax5.plot(phis_s, savings, 's-', color=C_W, linewidth=2)
    ax5.fill_between(phis_s, savings, alpha=0.2, color=C_W)
    ax5.axvline(track_phi, color='orange', linestyle='-', alpha=0.3,
                label=f'Track turn: {track_phi:.0f}°')
    ax5.set_xlabel('Bank Angle (deg)')
    ax5.set_ylabel('Rotor Thrust Reduction (%)')
    ax5.set_title('Wing Benefit: Thrust Savings', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[2, 1])
    e_nw_s, e_nw_v, e_w_s, e_w_v = [], [], [], []
    for t in ba_nw:
        if t['feasible'] and t['turn_rate_deg_s'] > 0:
            tt = 180.0 / t['turn_rate_deg_s']
            e_nw_s.append(t['phi_deg'])
            e_nw_v.append(t['power_hp'] * n_rotors * tt)
    for t in ba_w:
        if t['feasible'] and t['turn_rate_deg_s'] > 0:
            tt = 180.0 / t['turn_rate_deg_s']
            e_w_s.append(t['phi_deg'])
            e_w_v.append(t['power_hp'] * n_rotors * tt)
    ax6.plot(e_nw_s, e_nw_v, 'o--', color=C_NW, linewidth=2, label='No Wing', alpha=0.8)
    ax6.plot(e_w_s, e_w_v, 's-', color=C_W, linewidth=2, label='With Wing')
    ax6.set_xlabel('Bank Angle (deg)')
    ax6.set_ylabel('Energy for 180° Turn (hp·s)')
    ax6.set_title('Energy Cost per Turn', fontweight='bold')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(gs[3, 0])
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    speed_fps = CRUISE_SPEED_KTS * KTS_TO_FPS

    conditions = ['Hover\n(laden)', 'Straight\n(laden)', 'Turn\n(laden)', 'Hover\n(unladen)', 'Straight\n(unladen)']
    unladen = gross - Payload_weight

    nw_vals = [
        gross / n_rotors,
        cruise_thrust_per_rotor(gross, speed_fps, n_rotors, False),
        turn_thrust_per_rotor(gross, speed_fps, TURN_RADIUS_FT, n_rotors, False)[0],
        unladen / n_rotors,
        cruise_thrust_per_rotor(unladen, speed_fps, n_rotors, False),
    ]
    w_vals = [
        gross / n_rotors,
        cruise_thrust_per_rotor(gross, speed_fps, n_rotors, True),
        turn_thrust_per_rotor(gross, speed_fps, TURN_RADIUS_FT, n_rotors, True)[0],
        unladen / n_rotors,
        cruise_thrust_per_rotor(unladen, speed_fps, n_rotors, True),
    ]

    x7 = np.arange(len(conditions))
    ax7.bar(x7 - 0.2, nw_vals, 0.35, label='No Wing', color=C_NW, alpha=0.8)
    ax7.bar(x7 + 0.2, w_vals, 0.35, label='With Wing', color=C_W, alpha=0.8)
    for i in range(len(x7)):
        ax7.text(x7[i] - 0.2, nw_vals[i] + 0.3, f'{nw_vals[i]:.1f}', ha='center', fontsize=7, color=C_NW)
        ax7.text(x7[i] + 0.2, w_vals[i] + 0.3, f'{w_vals[i]:.1f}', ha='center', fontsize=7, color=C_W)
    ax7.set_xticks(x7)
    ax7.set_xticklabels(conditions, fontsize=8)
    ax7.set_ylabel('Thrust per Rotor (lb)')
    ax7.set_title('Rotor Load by Flight Condition', fontweight='bold')
    ax7.legend()
    ax7.grid(True, alpha=0.3, axis='y')

    ax8 = fig.add_subplot(gs[3, 1])
    F_nw_s = [r['speed_kts'] for r in spd_nw if r['feasible']]
    F_nw_v = [r['fuel_rate_ml_min'] * n_rotors for r in spd_nw if r['feasible']]
    F_w_s = [r['speed_kts'] for r in spd_w if r['feasible']]
    F_w_v = [r['fuel_rate_ml_min'] * n_rotors for r in spd_w if r['feasible']]
    ax8.plot(F_nw_s, F_nw_v, 'o--', color=C_NW, linewidth=2, label='No Wing', alpha=0.8, markersize=4)
    ax8.plot(F_w_s, F_w_v, 's-', color=C_W, linewidth=2, label='With Wing', markersize=4)
    ax8.axvline(CRUISE_SPEED_KTS, color='orange', linestyle='-', alpha=0.3, label=f'Cruise {CRUISE_SPEED_KTS:.0f} kts')
    ax8.set_xlabel('Turn Speed (kts)')
    ax8.set_ylabel('Total Fuel Rate (ml/min, all engines)')
    ax8.set_title(f'Fuel Rate in Turns (R={TURN_RADIUS_FT:.0f} ft)', fontweight='bold')
    ax8.legend(fontsize=7)
    ax8.grid(True, alpha=0.3)

    fig.suptitle(f'Wing Design Analysis {LABEL} Racetrack Mission\n'
                 f'{LANE_LENGTH_FT:.0f}x{LANE_WIDTH_FT:.0f}ft lanes, '
                 f'R={TURN_RADIUS_FT:.0f}ft turns, '
                 f'{CRUISE_SPEED_KTS:.0f} kts, '
                 f'wing {WING_LIFT_FRACTION*100:.0f}% lift L/D={WING_LD:.0f}',
                 fontsize=13, fontweight='bold', y=0.995)

    plt.savefig('wing_analysis.png', dpi=150, bbox_inches='tight')
    print("\nSaved: wing_analysis.png")


# =====================================================================
# WING LIFT FRACTION SWEEP
# =====================================================================
def sweep_lift_fraction():

    fractions = np.arange(0.10, 0.71, 0.025)

    # Baseline (no wing) run once
    phases_nw = simulate_racetrack_mission(with_wing=False)
    total_nw = sum(p['fuel_ml'] for p in phases_nw)
    rt_nw = [p for p in phases_nw if p.get('type') == 'racetrack']
    str_nw = sum(p['fuel_ml_straight'] for p in rt_nw)
    trn_nw = sum(p['fuel_ml_turn'] for p in rt_nw)

    results = {
        'fractions': fractions,
        'total_nw_ml': total_nw,
        'total_w_ml': [],
        'savings_ml': [],
        'savings_lb': [],
        'savings_straight_ml': [],
        'savings_turn_ml': [],
    }

    for f in fractions:
        phases_w = simulate_racetrack_mission(with_wing=True, wing_lift_frac=f)
        total_w = sum(p['fuel_ml'] for p in phases_w)
        rt_w = [p for p in phases_w if p.get('type') == 'racetrack']
        str_w = sum(p['fuel_ml_straight'] for p in rt_w)
        trn_w = sum(p['fuel_ml_turn'] for p in rt_w)

        results['total_w_ml'].append(total_w)
        results['savings_ml'].append(total_nw - total_w)
        results['savings_lb'].append((total_nw - total_w) * FUEL_DENSITY_LB_PER_ML)
        results['savings_straight_ml'].append(str_nw - str_w)
        results['savings_turn_ml'].append(trn_nw - trn_w)

    return results


def generate_sweep_plot(sweep):
    fractions_pct = sweep['fractions'] * 100
    savings_lb = np.array(sweep['savings_lb'])
    savings_str_lb = np.array(sweep['savings_straight_ml']) * FUEL_DENSITY_LB_PER_ML
    savings_trn_lb = np.array(sweep['savings_turn_ml']) * FUEL_DENSITY_LB_PER_ML

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={'hspace': 0.3})

    # ---- Top: Fuel savings in lb ----
    ax1.plot(fractions_pct, savings_lb, 'o-', color='#059669', linewidth=2.5,
             markersize=6, label='Total fuel savings', zorder=3)
    ax1.fill_between(fractions_pct, savings_lb, alpha=0.15, color='#059669')

    # Mark the 60% reference point
    idx_60 = np.argmin(np.abs(sweep['fractions'] - 0.60))
    ax1.plot(fractions_pct[idx_60], savings_lb[idx_60], 'D', color='#dc2626',
             markersize=12, zorder=5, label=f'60% → {savings_lb[idx_60]:.2f} lb')

    ax1.axhline(1.0, color='orange', linestyle='--', alpha=0.5, label='1 lb reference')

    ax1.set_xlabel('Wing Lift Fraction (% of vehicle weight)', fontsize=12)
    ax1.set_ylabel('Fuel Savings (lb)', fontsize=12)
    ax1.set_title(f'Fuel Weight Savings vs Wing Lift Fraction\n'
                  f'{LABEL} Racetrack Mission (5 nm, {CRUISE_SPEED_KTS:.0f} kts)',
                  fontweight='bold', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(10, 70)
    ax1.set_ylim(bottom=0)

    ax1_ml = ax1.twinx()
    ax1_ml.set_ylim(ax1.get_ylim()[0] / FUEL_DENSITY_LB_PER_ML,
                     ax1.get_ylim()[1] / FUEL_DENSITY_LB_PER_ML)
    ax1_ml.set_ylabel('Fuel Savings (ml)', fontsize=11, alpha=0.6)

    ax2.stackplot(fractions_pct, savings_str_lb, savings_trn_lb,
                  labels=['From straights', 'From turns'],
                  colors=['#059669', '#0ea5e9'], alpha=0.7)
    ax2.plot(fractions_pct, savings_lb, 'k-', linewidth=1.5, alpha=0.5, label='Total')

    ax2.set_xlabel('Wing Lift Fraction (% of vehicle weight)', fontsize=12)
    ax2.set_ylabel('Fuel Savings (lb)', fontsize=12)
    ax2.set_title('Savings Breakdown: Straights vs Turns', fontweight='bold', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(10, 70)
    ax2.set_ylim(bottom=0)

    plt.savefig('wing_lift_sweep.png', dpi=150, bbox_inches='tight')
    print("\nSaved: wing_lift_sweep.png")

    return fig


# =====================================================================
# TURN SPEED SWEEP mission-level fuel vs turn speed
# =====================================================================
def sweep_turn_speed(with_wing=False, wing_frac=None):
    """
    Sweep turn speed from near-hover to cruise speed and compute mission
    fuel totals, corner fuel fraction, total time, and bank angle.

    Returns dict of arrays keyed by metric name.
    """
    eng, prop, n_rotors, fuel_key = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB

    speeds = np.arange(5, int(CRUISE_SPEED_KTS) + 1, 1.0)
    results = {
        'turn_speed_kts': [], 'bank_deg': [], 'turn_time_s': [],
        'total_fuel_ml': [], 'corner_fuel_ml': [], 'straight_fuel_ml': [],
        'corner_fuel_pct': [], 'total_time_min': [],
        'feasible': [],
    }

    for spd in speeds:
        V_fps = spd * KTS_TO_FPS
        tan_phi = V_fps ** 2 / (G_FT * TURN_RADIUS_FT)
        phi_deg = np.degrees(np.arctan(tan_phi))
        t_turn = TURN_ARC_FT / V_fps  # 180-deg turn time

        # Check feasibility at this turn speed
        T_rot, _ = turn_thrust_per_rotor(gross, V_fps, TURN_RADIUS_FT,
                                          n_rotors, with_wing, wing_frac)
        T_rot_N = T_rot * LB_TO_N
        feas = check_feasibility(prop, eng, T_rot_N)

        if not feas:
            continue

        phases = simulate_racetrack_mission(with_wing=with_wing,
                                            wing_lift_frac=wing_frac,
                                            turn_speed_kts=spd)
        total_fuel = sum(p['fuel_ml'] for p in phases)
        rt = [p for p in phases if p.get('type') == 'racetrack']
        corner_fuel = sum(p.get('fuel_ml_turn', 0) for p in rt)
        straight_fuel = sum(p.get('fuel_ml_straight', 0) for p in rt)
        total_time = sum(p['duration_sec'] for p in phases) / 60.0

        results['turn_speed_kts'].append(spd)
        results['bank_deg'].append(phi_deg)
        results['turn_time_s'].append(t_turn)
        results['total_fuel_ml'].append(total_fuel)
        results['corner_fuel_ml'].append(corner_fuel)
        results['straight_fuel_ml'].append(straight_fuel)
        results['corner_fuel_pct'].append(100 * corner_fuel / total_fuel if total_fuel > 0 else 0)
        results['total_time_min'].append(total_time)
        results['feasible'].append(feas)

    # Convert to arrays
    for k in results:
        results[k] = np.array(results[k])

    return results


def print_turn_speed_sweep(sw_nw, sw_w):
    """Print turn speed sweep results side-by-side."""
    print(f"\n  {'─' * 110}")
    print(f"  TURN SPEED SWEEP Mission fuel vs corner speed  "
          f"(cruise {CRUISE_SPEED_KTS:.0f} kts, R={TURN_RADIUS_FT:.0f} ft)")
    print(f"  {'─' * 110}")
    print(f"  {'Turn':>6} {'Bank':>6} {'Turn':>6} │ "
          f"{'Total':>8} {'Corner':>8} {'Corn%':>6} {'Time':>6} │ "
          f"{'Total':>8} {'Corner':>8} {'Corn%':>6} {'Time':>6}")
    print(f"  {'(kts)':>6} {'(deg)':>6} {'(s)':>6} │ "
          f"{'(ml)':>8} {'(ml)':>8} {'':>6} {'(min)':>6} │ "
          f"{'(ml)':>8} {'(ml)':>8} {'':>6} {'(min)':>6}")
    print(f"  {'':>20} │ {'───── No Wing ─────':^34} │ {'───── With Wing ────':^34}")
    print(f"  {'─' * 110}")

    # Build lookup by speed for each
    nw_map = {s: i for i, s in enumerate(sw_nw['turn_speed_kts'])}
    w_map = {s: i for i, s in enumerate(sw_w['turn_speed_kts'])}

    all_speeds = sorted(set(sw_nw['turn_speed_kts']) | set(sw_w['turn_speed_kts']))
    for spd in all_speeds:
        V_fps = spd * KTS_TO_FPS
        phi = np.degrees(np.arctan(V_fps**2 / (G_FT * TURN_RADIUS_FT)))
        t_turn = TURN_ARC_FT / V_fps

        if spd in nw_map:
            i = nw_map[spd]
            nw_str = (f"{sw_nw['total_fuel_ml'][i]:>8.0f} "
                      f"{sw_nw['corner_fuel_ml'][i]:>8.0f} "
                      f"{sw_nw['corner_fuel_pct'][i]:>5.1f}% "
                      f"{sw_nw['total_time_min'][i]:>6.1f}")
        else:
            nw_str = f"{'N/A':>8} {'':>8} {'':>6} {'':>6}"

        if spd in w_map:
            i = w_map[spd]
            w_str = (f"{sw_w['total_fuel_ml'][i]:>8.0f} "
                     f"{sw_w['corner_fuel_ml'][i]:>8.0f} "
                     f"{sw_w['corner_fuel_pct'][i]:>5.1f}% "
                     f"{sw_w['total_time_min'][i]:>6.1f}")
        else:
            w_str = f"{'N/A':>8} {'':>8} {'':>6} {'':>6}"

        marker = " <-- cruise" if spd == CRUISE_SPEED_KTS else ""
        print(f"  {spd:>6.0f} {phi:>6.1f} {t_turn:>6.1f} │ {nw_str} │ {w_str}{marker}")

    print(f"  {'─' * 110}")


def _add_bank_angle_axis(ax, sw_data):
    """Add a secondary x-axis showing bank angle above a turn-speed axis."""
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    # Pick a few reference speeds and label with bank angle
    spd_arr = sw_data['turn_speed_kts']
    bank_arr = sw_data['bank_deg']
    tick_spds = [s for s in [5, 8, 10, 12, 15, 18, 20] if s <= spd_arr[-1]]
    tick_labels = []
    for s in tick_spds:
        idx = np.argmin(np.abs(spd_arr - s))
        tick_labels.append(f"{bank_arr[idx]:.0f}")
    ax_top.set_xticks(tick_spds)
    ax_top.set_xticklabels(tick_labels, fontsize=8)
    ax_top.set_xlabel('Bank Angle (deg)', fontsize=9)
    return ax_top


def generate_turn_speed_plot(sw_nw, sw_w):
    """Generate turn speed sweep plots with bank-angle secondary axis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11),
                             gridspec_kw={'hspace': 0.50, 'wspace': 0.3})
    C_NW = '#64748b'
    C_W = '#059669'

    # Use the with-wing data for the bank axis (it has the full range)
    bank_ref = sw_w

    # ---- Panel 1: Total mission fuel vs turn speed ----
    ax = axes[0, 0]
    ax.plot(sw_nw['turn_speed_kts'], sw_nw['total_fuel_ml'], 'o--',
            color=C_NW, linewidth=2, markersize=5, label='No Wing')
    ax.plot(sw_w['turn_speed_kts'], sw_w['total_fuel_ml'], 's-',
            color=C_W, linewidth=2, markersize=5, label='With Wing')
    ax.axvline(CRUISE_SPEED_KTS, color='orange', linestyle='-', alpha=0.4,
               label=f'Cruise {CRUISE_SPEED_KTS:.0f} kts')
    # Mark min fuel points
    if len(sw_nw['total_fuel_ml']) > 0:
        imin = np.argmin(sw_nw['total_fuel_ml'])
        ax.plot(sw_nw['turn_speed_kts'][imin], sw_nw['total_fuel_ml'][imin],
                '*', color=C_NW, markersize=14, zorder=5)
        ax.annotate(f"min {sw_nw['total_fuel_ml'][imin]:.0f} ml\n"
                    f"@ {sw_nw['turn_speed_kts'][imin]:.0f} kts",
                    xy=(sw_nw['turn_speed_kts'][imin], sw_nw['total_fuel_ml'][imin]),
                    xytext=(10, 20), textcoords='offset points', fontsize=8,
                    color=C_NW, arrowprops=dict(arrowstyle='->', color=C_NW, lw=1))
    if len(sw_w['total_fuel_ml']) > 0:
        imin = np.argmin(sw_w['total_fuel_ml'])
        ax.plot(sw_w['turn_speed_kts'][imin], sw_w['total_fuel_ml'][imin],
                '*', color=C_W, markersize=14, zorder=5)
        ax.annotate(f"min {sw_w['total_fuel_ml'][imin]:.0f} ml\n"
                    f"@ {sw_w['turn_speed_kts'][imin]:.0f} kts",
                    xy=(sw_w['turn_speed_kts'][imin], sw_w['total_fuel_ml'][imin]),
                    xytext=(10, -30), textcoords='offset points', fontsize=8,
                    color=C_W, arrowprops=dict(arrowstyle='->', color=C_W, lw=1))
    ax.set_xlabel('Turn Speed (kts)')
    ax.set_ylabel('Total Mission Fuel (ml)')
    ax.set_title('Total Mission Fuel vs Turn Speed', fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    _add_bank_angle_axis(ax, bank_ref)

    # ---- Panel 2: Corner fuel fraction vs turn speed ----
    ax = axes[0, 1]
    ax.plot(sw_nw['turn_speed_kts'], sw_nw['corner_fuel_pct'], 'o--',
            color=C_NW, linewidth=2, markersize=5, label='No Wing')
    ax.plot(sw_w['turn_speed_kts'], sw_w['corner_fuel_pct'], 's-',
            color=C_W, linewidth=2, markersize=5, label='With Wing')
    ax.axvline(CRUISE_SPEED_KTS, color='orange', linestyle='-', alpha=0.4,
               label=f'Cruise {CRUISE_SPEED_KTS:.0f} kts')
    ax.axhline(50, color='red', linestyle=':', alpha=0.4, label='50% (MATLAB ref)')
    ax.set_xlabel('Turn Speed (kts)')
    ax.set_ylabel('Corner Fuel Fraction (%)')
    ax.set_title('Corner Fuel Fraction vs Turn Speed', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    _add_bank_angle_axis(ax, bank_ref)

    # ---- Panel 3: Fuel breakdown stacked area ----
    ax = axes[1, 0]
    # No-wing breakdown
    nw_other = (sw_nw['total_fuel_ml'] - sw_nw['corner_fuel_ml']
                - sw_nw['straight_fuel_ml'])
    ax.fill_between(sw_nw['turn_speed_kts'], 0, sw_nw['straight_fuel_ml'],
                    alpha=0.4, color=C_NW, label='Straights (no wing)')
    ax.fill_between(sw_nw['turn_speed_kts'],
                    sw_nw['straight_fuel_ml'],
                    sw_nw['straight_fuel_ml'] + sw_nw['corner_fuel_ml'],
                    alpha=0.7, color=C_NW, label='Corners (no wing)')
    ax.fill_between(sw_nw['turn_speed_kts'],
                    sw_nw['straight_fuel_ml'] + sw_nw['corner_fuel_ml'],
                    sw_nw['total_fuel_ml'],
                    alpha=0.2, color=C_NW, label='Hover/other (no wing)')
    # With-wing total as line
    ax.plot(sw_w['turn_speed_kts'], sw_w['total_fuel_ml'], 's-',
            color=C_W, linewidth=2.5, markersize=4, label='Total (with wing)')
    ax.plot(sw_w['turn_speed_kts'], sw_w['corner_fuel_ml'], 's--',
            color=C_W, linewidth=1.5, markersize=3, alpha=0.7,
            label='Corners (with wing)')
    ax.set_xlabel('Turn Speed (kts)')
    ax.set_ylabel('Fuel (ml)')
    ax.set_title('Fuel Breakdown vs Turn Speed', fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)
    _add_bank_angle_axis(ax, bank_ref)

    # ---- Panel 4: Bank angle + turn time vs speed (dual y-axis) ----
    ax = axes[1, 1]
    # Use longest data (with-wing has all speeds)
    ax.plot(sw_w['turn_speed_kts'], sw_w['bank_deg'], 'o-',
            color='#2563eb', linewidth=2, markersize=5, label='Bank Angle')
    ax.set_xlabel('Turn Speed (kts)')
    ax.set_ylabel('Bank Angle (deg)', color='#2563eb')
    ax.tick_params(axis='y', labelcolor='#2563eb')
    ax.axhline(30, color='#2563eb', linestyle=':', alpha=0.3, label='30 deg')
    ax.axhline(45, color='#2563eb', linestyle='--', alpha=0.3, label='45 deg')

    # Shade infeasible region for no-wing
    if len(sw_nw['turn_speed_kts']) > 0:
        nw_max = sw_nw['turn_speed_kts'][-1]
        if nw_max < CRUISE_SPEED_KTS:
            ax.axvspan(nw_max, CRUISE_SPEED_KTS + 0.5, alpha=0.10, color='red',
                       label=f'No-wing infeasible (>{nw_max:.0f} kts)')

    ax2 = ax.twinx()
    ax2.plot(sw_w['turn_speed_kts'], sw_w['turn_time_s'], 's-',
             color='#dc2626', linewidth=2, markersize=5, label='Turn Time (180 deg)')
    ax2.set_ylabel('Turn Time per 180 deg (s)', color='#dc2626')
    ax2.tick_params(axis='y', labelcolor='#dc2626')

    ax.set_title('Bank Angle & Turn Time vs Speed', fontweight='bold')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc='center right')
    ax.grid(True, alpha=0.3)

    fig.suptitle(f'Turn Speed Sweep {LABEL}\n'
                 f'R={TURN_RADIUS_FT:.0f} ft turns, cruise {CRUISE_SPEED_KTS:.0f} kts',
                 fontsize=13, fontweight='bold', y=1.00)

    plt.savefig('/home/user/Heavy_lift/turn_speed_sweep.png', dpi=150, bbox_inches='tight')
    print("\nSaved: turn_speed_sweep.png")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    eng, prop, n_rotors, fuel_key = get_config()
    gross = Drone_weight + Payload_weight + FUEL_LOAD_LB
    speed_fps = CRUISE_SPEED_KTS * KTS_TO_FPS

    print("=" * 90)
    print("  WING DESIGN ANALYSIS DA-70 x6 RACETRACK MISSION")
    print("=" * 90)
    print(f"\n  Vehicle: {Drone_weight} lb airframe + {Payload_weight} lb payload "
          f"+ {FUEL_LOAD_LB} lb fuel = {gross} lb")
    print(f"  Config:  {eng['name']} + {prop['name']}, {n_rotors} rotors")

    print_track_info()

    print(f"\n  Wing parameters:")
    print(f"    Lift fraction (cruise): {WING_LIFT_FRACTION*100:.0f}%")
    print(f"    Wing L/D:               {WING_LD:.0f}")
    print(f"    Weight penalty:         0 lb")

    T_cr_nw = cruise_thrust_per_rotor(gross, speed_fps, n_rotors, False)
    T_cr_w = cruise_thrust_per_rotor(gross, speed_fps, n_rotors, True)
    T_trn_nw, phi_trn = turn_thrust_per_rotor(gross, speed_fps, TURN_RADIUS_FT, n_rotors, False)
    T_trn_w, _ = turn_thrust_per_rotor(gross, speed_fps, TURN_RADIUS_FT, n_rotors, True)

    print(f"\n  Thrust per rotor (laden, {CRUISE_SPEED_KTS:.0f} kts):")
    print(f"    Straight:  No wing {T_cr_nw:.2f} lb → Wing {T_cr_w:.2f} lb  "
          f"({(1-T_cr_w/T_cr_nw)*100:.0f}% reduction)")
    print(f"    Turn (R={TURN_RADIUS_FT:.0f}ft, {phi_trn:.1f}°):  "
          f"No wing {T_trn_nw:.2f} lb → Wing {T_trn_w:.2f} lb  "
          f"({(1-T_trn_w/T_trn_nw)*100:.0f}% reduction)")

    print(f"\n\n{'=' * 90}")
    print(f"  FUEL SAVINGS ANALYSIS")
    print(f"{'=' * 90}")

    phases_nw = simulate_racetrack_mission(with_wing=False)
    phases_w = simulate_racetrack_mission(with_wing=True)
    print_fuel_table(phases_nw, phases_w)

    print(f"\n\n{'=' * 90}")
    print(f"  CORNERING PERFORMANCE")
    print(f"{'=' * 90}")

    bank_angles, ba_nw, ba_w = analyze_bank_angles()
    max_phi_nw = find_max_bank_angle(with_wing=False)
    max_phi_w = find_max_bank_angle(with_wing=True)
    print_cornering_table(bank_angles, ba_nw, ba_w)

    print(f"\n  Max bank at {CRUISE_SPEED_KTS:.0f} kts:  "
          f"No wing {max_phi_nw:.1f}° → With wing {max_phi_w:.1f}°")

    speeds_kts, spd_nw, spd_w = analyze_turn_envelope()
    max_spd_nw = find_max_turn_speed(with_wing=False)
    max_spd_w = find_max_turn_speed(with_wing=True)

    print(f"\n  Max turn speed (R={TURN_RADIUS_FT:.0f}ft):")
    print(f"    No wing: {max_spd_nw:.1f} kts")
    print(f"    Wing:    {max_spd_w:.1f} kts  (+{max_spd_w - max_spd_nw:.1f} kts)")
    print(f"    (Cruise is {CRUISE_SPEED_KTS:.0f} kts "
          f"{'FEASIBLE' if max_spd_nw >= CRUISE_SPEED_KTS else 'NOT feasible'} without wing, "
          f"{'FEASIBLE' if max_spd_w >= CRUISE_SPEED_KTS else 'NOT feasible'} with wing)")

    print_speed_envelope(speeds_kts, spd_nw, spd_w)

    total_nw = sum(p['fuel_ml'] for p in phases_nw)
    total_w = sum(p['fuel_ml'] for p in phases_w)
    delta_ml = total_nw - total_w
    delta_lb = delta_ml * FUEL_DENSITY_LB_PER_ML

    V_fps = CRUISE_SPEED_KTS * KTS_TO_FPS
    track_phi = np.degrees(np.arctan(V_fps**2 / (G_FT * TURN_RADIUS_FT)))


    # ---- Wing lift fraction sweep ----
    print(f"\n\n{'=' * 90}")
    print(f"  WING LIFT FRACTION SWEEP (10% → 70%)")
    print(f"{'=' * 90}")

    sweep = sweep_lift_fraction()
    print(f"\n  {'Lift %':>7} {'Fuel w/ Wing':>13} {'Savings':>10} {'Savings':>10}")
    print(f"  {'':>7} {'(ml)':>13} {'(ml)':>10} {'(lb)':>10}")
    print(f"  {'─' * 50}")
    for i, f in enumerate(sweep['fractions']):
        print(f"  {f*100:>6.1f}% {sweep['total_w_ml'][i]:>13.0f} "
              f"{sweep['savings_ml'][i]:>10.0f} {sweep['savings_lb'][i]:>10.3f}")
    print(f"  {'─' * 50}")
    print(f"  Baseline (no wing): {sweep['total_nw_ml']:.0f} ml")

    generate_sweep_plot(sweep)

    generate_plots(phases_nw, phases_w, speeds_kts, spd_nw, spd_w,
                   bank_angles, ba_nw, ba_w, max_phi_nw, max_phi_w,
                   max_spd_nw, max_spd_w)

    print_fuel_burn_180_turn()
