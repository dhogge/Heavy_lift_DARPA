"""
Boiler plate yap


"""

import numpy as np
from scipy import interpolate
from datetime import datetime

# =============================================================================
# CONFIGURATION
# =============================================================================
Drone_weight = 45 # lb
Payload_weight = 200 # lb

VEHICLE_WEIGHT_LB = Drone_weight + Payload_weight
N_ROTORS = 6
GEARBOX_EFFICIENCY = 0.90 # someone can get a better estimate

# =============================================================================
# ENGINE DATA (use data thief to add more curves)
# =============================================================================
ENGINES = {
    'DA-70': {
        'name': 'Desert Aircraft DA-70',
        'max_power_hp': 6.96,
        'weight_lb': 4.2,  # Engine dry weight in lb
        'n_rotors': 6,
        'RPM': np.array([
            3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900,
            4000, 4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900,
            5000, 5100, 5200, 5300, 5400, 5500, 5600, 5700, 5800, 5900,
            6000, 6100, 6200, 6300, 6400, 6500, 6600, 6700, 6800, 6900,
            7000, 7100, 7200
        ]),
        'power_hp': np.array([
            1.4, 1.8, 2.2, 2.5, 3.2, 3.7, 3.8, 3.9, 4.0, 4.15,
            4.3, 4.45, 4.6, 4.75, 4.85, 5.0, 5.1, 5.15, 5.2, 5.25,
            5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.85, 5.88, 5.9, 5.95,
            6.0, 6.1, 6.25, 6.35, 6.4, 6.5, 6.6, 6.7, 6.9, 6.92,
            6.96, 6.8, 6.2
        ])
    },
    'DA-100': {
        'name': 'Desert Aircraft DA-100',
        'max_power_hp': 10.08,
        'weight_lb': 5.57,  # Engine dry weight in lb
        'n_rotors': 6,
        'RPM': np.array([
            2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900,
            3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900,
            4000, 4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900,
            5000, 5100, 5200, 5300, 5400, 5500, 5600, 5700, 5800, 5900,
            6000, 6100, 6200, 6300, 6400, 6500, 6600, 6700, 6800, 6900,
            7000
        ]),
        'power_hp': np.array([
            2.40, 2.45, 2.50, 2.55, 2.60, 2.70, 2.80, 2.90, 3.00, 3.10,
            3.20, 3.25, 3.30, 3.40, 3.50, 3.55, 3.60, 3.80, 4.00, 4.15,
            4.30, 4.50, 4.70, 4.85, 5.00, 5.20, 5.50, 5.70, 5.90, 5.95,
            6.00, 6.10, 6.30, 6.50, 6.70, 7.00, 7.30, 7.50, 7.80, 7.90,
            8.00, 8.20, 8.40, 8.70, 9.00, 9.40, 9.70, 9.90, 10.00, 10.08,
            10.00
        ])
    },
    'DA-100-EFI': {
        'name': 'Desert Aircraft DA100 EFI',
        'max_power_hp': 8.2,
        'weight_lb': 5.57,  # Estimated - EFI adds weight
        'n_rotors': 6,
        'RPM': np.array([
            3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500,
            8000, 8500, 9000
        ]),
        'power_hp': np.array([
            2.5, 3.5, 4.5, 5.2, 5.8, 6.3, 6.8, 7.2, 7.5, 7.8,
            8.0, 8.2, 8.1
        ])
    },
    'DA-120-EFI': {
        'name': 'Desert Aircraft DA120 Boxer EFI',
        'max_power_hp': 10.0,
        'weight_lb': 5.5,  # Estimated for larger boxer engine
        'n_rotors': 4,
        'RPM': np.array([
            2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500,
            7000, 7500, 8000
        ]),
        'power_hp': np.array([
            1.7, 2.7, 3.8, 4.6, 5.5, 6.3, 7.0, 7.5, 8.0, 8.6,
            9.2, 9.6, 10.0
        ])
    },
    'DA-120': {
        'name': 'Desert Aircraft DA-120',
        'max_power_hp': 11.70,
        'weight_lb': 4.95,  # Estimated based on DA class
        'n_rotors': 4,
        'RPM': np.array([
            2500, 2750, 3000, 3250, 3500, 3750, 4000, 4250, 4500, 4750,
            5000, 5250, 5500, 5750, 6000, 6250, 6500, 6750, 7000, 7250,
            7500
        ]),
        'power_hp': np.array([
            2.0, 2.5, 3.5, 4.5, 5.8, 6.5, 7.5, 8.3, 9.0, 9.5,
            10.0, 10.2, 10.5, 10.8, 11.0, 11.4, 11.7, 11.5, 11.0, 9.5,
            8.0
        ])
    }
}

# =============================================================================
# PROP DATA 
# Coefficients: thrust_N = a*RPM^2 + b*RPM + c AND power_W  = a*RPM^3 + b*RPM^2 + c*RPM + d
# From Mezjik data sheets
# ADD WEIGHTS 
# =============================================================================
PROPELLERS = [
    {'name': 'Mejzlik 30x10 2B MC', 'diameter_in': 30, 'RPM_limit': 6000,
     'weight_lb': 0.44,  
     'thrust_coeffs': (1.16278e-05, -0.00868, 4.02909),
     'power_coeffs': (5.78813e-08, -0.000111113, 0.13008, -23.37469)},

    {'name': 'Mejzlik 28x9.4 3B MC HD', 'diameter_in': 28, 'RPM_limit': 6400,
     'weight_lb': 0.55, 
     'thrust_coeffs': (1.04992e-05, -0.00537, 1.36583),
     'power_coeffs': (5.19503e-08, -7.38399e-05, 0.07958, -9.69514)},

    {'name': 'Mejzlik 32x10.6 2B MC', 'diameter_in': 32, 'RPM_limit': 5600,
     'weight_lb': 0.53, 
     'thrust_coeffs': (1.3969e-05, -0.00724, 2.12707),
     'power_coeffs': (7.33767e-08, -0.000115701, 0.12043, -18.30705)},

    {'name': 'Mejzlik 31x12 2B GAS EVO LF', 'diameter_in': 31, 'RPM_limit': 5800,
     'weight_lb': 0.44,
     'thrust_coeffs': (1.19381e-05, -0.00494, 0.74012),
     'power_coeffs': (5.81607e-08, -7.45416e-05, 0.09765, 0.84091)},

    {'name': 'Mejzlik 26x8.7 2B MC', 'diameter_in': 26, 'RPM_limit': 6900,
     'weight_lb': 0.26, 
     'thrust_coeffs': (5.00151e-06, -0.00060339, -0.01967),
     'power_coeffs': (1.67383e-08, -2.87449e-06, 0.00209, -0.15722)},

    {'name': 'Mejzlik 28x9.4 2B MC', 'diameter_in': 28, 'RPM_limit': 6400,
     'weight_lb': 0.35,  
     'thrust_coeffs': (8.10761e-06, -0.00562, 2.19669),
     'power_coeffs': (3.74036e-08, -7.24729e-05, 0.09333, -10.97923)},

    {'name': 'Mejzlik 31x12 3B GAS', 'diameter_in': 31, 'RPM_limit': 5800,
     'weight_lb': 0.66,  
     'thrust_coeffs': (1.51239e-05, -0.0045, 0.07942),
     'power_coeffs': (7.92056e-08, -7.04876e-05, 0.09702, 0.93463)},

    {'name': 'Mejzlik 32x18 2B GAS', 'diameter_in': 32, 'RPM_limit': 5600,
     'weight_lb': 0.62,
     'thrust_coeffs': (1.44241e-05, -0.00094461, 0.09055),
     'power_coeffs': (7.56393e-08, -3.33959e-05, 0.05757, 0.4202)},

    {'name': 'Mejzlik 22x7.4 2B MC', 'diameter_in': 22, 'RPM_limit': 8200,
     'weight_lb': 0.18,
     'thrust_coeffs': (2.82913e-06, -0.00153, 0.5428),
     'power_coeffs': (9.95305e-09, -1.89723e-05, 0.02893, -4.56571)},

    {'name': 'Mejzlik 24x8.1 2B MC', 'diameter_in': 24, 'RPM_limit': 7500,
     'weight_lb': 0.22, 
     'thrust_coeffs': (4.54567e-06, -0.00451, 2.95605),
     'power_coeffs': (1.91929e-08, -5.95356e-05, 0.11097, -30.24365)},
]


# =============================================================================
# CORE FUNCTIONS
# =============================================================================
def calc_thrust_N(prop, rpm):
    """Prop thrust in N"""
    a, b, c = prop['thrust_coeffs']
    return a * rpm**2 + b * rpm + c


def calc_power_W(prop, rpm):
    """Prop power in W"""
    a, b, c, d = prop['power_coeffs']
    return a * rpm**3 + b * rpm**2 + c * rpm + d


def calc_power_hp(prop, rpm):
    """Prop power in hp"""
    return calc_power_W(prop, rpm) / 745.7


def get_engine_power_interp(engine_key):
    """Interpolating function for engine power curve"""
    eng = ENGINES[engine_key]
    return interpolate.interp1d(eng['RPM'], eng['power_hp'], kind='cubic',
                                fill_value='extrapolate', bounds_error=False)


def find_direct_drive_operating_point(prop, engine_key):
    """
    Engine power = Prop power for no gear
    """
    eng = ENGINES[engine_key]
    power_interp = get_engine_power_interp(engine_key)

    rpm_range = np.arange(int(eng['RPM'][0]), min(prop['RPM_limit'], int(eng['RPM'][-1])) + 1, 25)

    P_prop = np.maximum(calc_power_hp(prop, rpm_range), 0)
    P_eng = power_interp(rpm_range)
    diff = P_eng - P_prop

    # Sign change
    sign_changes = np.where(np.diff(np.sign(diff)))[0]

    if len(sign_changes) > 0:
        idx = sign_changes[-1]
        rpm_equil = np.interp(0, [diff[idx], diff[idx + 1]], [rpm_range[idx], rpm_range[idx + 1]])
    elif np.all(diff > 0):
        rpm_equil = float(rpm_range[-1])  # Limited by prop RPM
    else:
        rpm_equil = float(rpm_range[0])  # Engine underpowered

    thrust_N = calc_thrust_N(prop, rpm_equil)
    power_hp = calc_power_hp(prop, rpm_equil)

    return {
        'prop_rpm': rpm_equil,
        'engine_rpm': rpm_equil,
        'gear_ratio': 1.0,
        'thrust_N': thrust_N,
        'thrust_lb': thrust_N * 0.2248,
        'power_hp': power_hp
    }


def find_geared_operating_point(prop, engine_key, gear_ratio):
    """
    Engine_RPM = gear_ratio * Prop_RPM
    Power_available = Engine_Power * gearbox_efficiency
    """
    eng = ENGINES[engine_key]
    power_interp = get_engine_power_interp(engine_key)

    engine_rpm_max = float(eng['RPM'][-1])
    engine_rpm_min = float(eng['RPM'][0])

    # Propeller RPM range - limit by engine RPM constraints
    prop_rpm_max_by_engine = engine_rpm_max / gear_ratio
    prop_rpm_min_by_engine = engine_rpm_min / gear_ratio

    prop_rpm_start = max(1000, prop_rpm_min_by_engine)
    prop_rpm_end = min(prop['RPM_limit'], prop_rpm_max_by_engine)

    if prop_rpm_start >= prop_rpm_end:
        return None

    prop_rpm_range = np.arange(prop_rpm_start, prop_rpm_end + 1, 25)
    engine_rpm_range = prop_rpm_range * gear_ratio

    # Double-check valid RPM range
    valid = (engine_rpm_range >= engine_rpm_min) & (engine_rpm_range <= engine_rpm_max)
    if not np.any(valid):
        return None

    prop_rpm_valid = prop_rpm_range[valid]
    engine_rpm_valid = engine_rpm_range[valid]

    P_prop = np.maximum(calc_power_hp(prop, prop_rpm_valid), 0)
    P_eng_avail = power_interp(engine_rpm_valid) * GEARBOX_EFFICIENCY
    diff = P_eng_avail - P_prop

    # Find equilibrium
    sign_changes = np.where(np.diff(np.sign(diff)))[0]

    if len(sign_changes) > 0:
        idx = sign_changes[-1]
        prop_rpm_equil = np.interp(0, [diff[idx], diff[idx + 1]],
                                   [prop_rpm_valid[idx], prop_rpm_valid[idx + 1]])
    elif np.all(diff > 0):
        prop_rpm_equil = float(prop_rpm_valid[-1])
    elif np.all(diff < 0):
        return None
    else:
        prop_rpm_equil = float(prop_rpm_valid[np.argmax(diff)])

    engine_rpm_equil = prop_rpm_equil * gear_ratio

    # Final clamp to ensure we never exceed engine limits
    engine_rpm_equil = np.clip(engine_rpm_equil, engine_rpm_min, engine_rpm_max)
    prop_rpm_equil = engine_rpm_equil / gear_ratio

    thrust_N = calc_thrust_N(prop, prop_rpm_equil)
    power_hp = calc_power_hp(prop, prop_rpm_equil)

    return {
        'prop_rpm': prop_rpm_equil,
        'engine_rpm': engine_rpm_equil,
        'gear_ratio': gear_ratio,
        'thrust_N': thrust_N,
        'thrust_lb': thrust_N * 0.2248,
        'power_hp': power_hp
    }


def optimize_gear_ratio(prop, engine_key):
    """
    Optimizes for thrust
    2 stage sweep
    """
    # Coarse sweep
    ratios = np.linspace(0.5, 3.0, 1000)
    best_thrust = 0
    best_ratio = 1.0

    for ratio in ratios:
        result = find_geared_operating_point(prop, engine_key, ratio)
        if result and result['thrust_N'] > best_thrust:
            best_thrust = result['thrust_N']
            best_ratio = ratio

    # Fine sweep
    fine_ratios = np.linspace(max(0.5, best_ratio - 0.1), min(3.0, best_ratio + 0.1), 500)
    for ratio in fine_ratios:
        result = find_geared_operating_point(prop, engine_key, ratio)
        if result and result['thrust_N'] > best_thrust:
            best_thrust = result['thrust_N']
            best_ratio = ratio

    return best_ratio, find_geared_operating_point(prop, engine_key, best_ratio)


def calc_figure_of_merit(prop, rpm):
    """Prop hover efficiency"""
    thrust_N = calc_thrust_N(prop, rpm)
    power_W = calc_power_W(prop, rpm)
    diameter_m = prop['diameter_in'] * 0.0254
    disk_area = np.pi * (diameter_m / 2) ** 2
    rho = 1.225

    if power_W <= 0 or thrust_N <= 0:
        return 0.0

    P_ideal = thrust_N * np.sqrt(abs(thrust_N) / (2 * rho * disk_area))
    return min(P_ideal / power_W, 1.0)


def find_hover_rpm(prop, thrust_required_N):
    """
    Finds RPM needed to achieve a specific thrust
    """
    from scipy.optimize import brentq

    a, b, c = prop['thrust_coeffs']

    def thrust_diff(rpm):
        return a * rpm**2 + b * rpm + c - thrust_required_N

    rpm_min = 1000
    rpm_max = prop['RPM_limit']

    # Check if solution exists in range
    try:
        if thrust_diff(rpm_min) * thrust_diff(rpm_max) > 0:
            if abs(thrust_diff(rpm_max)) < abs(thrust_diff(rpm_min)):
                return rpm_max  # Max RPM still not enough thrust
            else:
                return None  # Can't achieve this thrust
        return brentq(thrust_diff, rpm_min, rpm_max)
    except ValueError:
        return None


def generate_propeller_engine_curves(prop, engine_key, gear_ratio=1.0):
    """
    Generate power curves for prop and engine at RPM
    """
    eng = ENGINES[engine_key]
    power_interp = get_engine_power_interp(engine_key)

    # Determine RPM range based on configuration
    if gear_ratio == 1.0:
        # Direct drive
        rpm_min = max(1000, int(eng['RPM'][0]))
        rpm_max = min(prop['RPM_limit'], int(eng['RPM'][-1]))
        prop_rpm = np.linspace(rpm_min, rpm_max, 50)
        engine_rpm = prop_rpm
        efficiency = 1.0
    else:
        # Geared
        prop_rpm_max = prop['RPM_limit']
        engine_rpm_max = eng['RPM'][-1]
        engine_rpm_min = eng['RPM'][0]

        # Prop RPM range where engine RPM stays valid
        prop_rpm_min = max(1000, engine_rpm_min / gear_ratio)
        prop_rpm_max_valid = min(prop_rpm_max, engine_rpm_max / gear_ratio)

        if prop_rpm_min >= prop_rpm_max_valid:
            return None

        prop_rpm = np.linspace(prop_rpm_min, prop_rpm_max_valid, 50)
        engine_rpm = prop_rpm * gear_ratio
        efficiency = GEARBOX_EFFICIENCY

    # Power curves
    prop_power_hp = np.array([max(0, calc_power_hp(prop, rpm)) for rpm in prop_rpm])
    engine_power_hp = power_interp(engine_rpm) * efficiency

    # Thrust at each RPM
    thrust_N = np.array([calc_thrust_N(prop, rpm) for rpm in prop_rpm])
    thrust_lb = thrust_N * 0.2248

    return {
        'prop_rpm': prop_rpm,
        'engine_rpm': engine_rpm,
        'prop_power_hp': prop_power_hp,
        'engine_power_hp': engine_power_hp,
        'thrust_lb': thrust_lb,
        'gear_ratio': gear_ratio
    }


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================
def analyze_all(verbose=True):
    """All prop-engine combinations"""
    results = {}

    for engine_key in ENGINES:
        eng = ENGINES[engine_key]
        n_rotors = eng.get('n_rotors', N_ROTORS)
        results[engine_key] = {'direct': [], 'geared': [], 'curves': []}

        # Per-engine hover thrust requirement
        hover_thrust_per_rotor_lb = VEHICLE_WEIGHT_LB / n_rotors
        hover_thrust_per_rotor_N = hover_thrust_per_rotor_lb / 0.2248

        if verbose:
            print(f"\n{'='*80}")
            print(f"  ENGINE: {eng['name']} ({eng['max_power_hp']:.2f} hp, {eng['weight_lb']:.1f} lb, {n_rotors} rotors)")
            print(f"{'='*80}")

        # Direct Drive Analysis
        if verbose:
            print(f"\n--- DIRECT DRIVE (1:1) ---")
            print(f"{'Propeller':<28} {'Wt(lb)':>6} {'RPM':>6} {'HovRPM':>7} {'Thrust':>10} {'T/W':>6} {'FoM':>6}")
            print("-" * 80)

        for prop in PROPELLERS:
            dd = find_direct_drive_operating_point(prop, engine_key)
            dd['fom'] = calc_figure_of_merit(prop, dd['prop_rpm'])
            dd['n_rotors'] = n_rotors
            dd['total_thrust_lb'] = dd['thrust_lb'] * n_rotors
            dd['tw_ratio'] = dd['total_thrust_lb'] / VEHICLE_WEIGHT_LB
            dd['prop_name'] = prop['name']
            dd['prop_weight_lb'] = prop['weight_lb']

            # Calculate hover RPM for direct drive
            hover_rpm = find_hover_rpm(prop, hover_thrust_per_rotor_N)
            dd['hover_rpm'] = hover_rpm
            dd['hover_rpm_direct'] = hover_rpm  # Store for geared comparison

            results[engine_key]['direct'].append(dd)

            hover_str = f"{hover_rpm:>7.0f}" if hover_rpm else "   N/A "

            if verbose:
                print(f"{prop['name']:<28} {prop['weight_lb']:>6.2f} {dd['prop_rpm']:>6.0f} {hover_str} {dd['thrust_lb']:>8.2f}lb "
                      f"{dd['tw_ratio']:>6.2f} {dd['fom']:>6.3f}")

        # Geared Analysis
        if verbose:
            print(f"\n--- OPTIMIZED GEARING (90% eff) ---")
            print(f"{'Propeller':<28} {'Ratio':>6} {'MaxTPropRPM':>11} {'MaxTEngRPM':>11} {'HovPropRPM':>11} {'HovEngRPM':>10} {'Thrust':>10} {'T/W':>6} {'HovFoM':>8}")
            print("-" * 118)

        for i, prop in enumerate(PROPELLERS):
            optimal_ratio, geared = optimize_gear_ratio(prop, engine_key)
            if geared:
                geared['fom'] = calc_figure_of_merit(prop, geared['prop_rpm'])
                geared['n_rotors'] = n_rotors
                geared['total_thrust_lb'] = geared['thrust_lb'] * n_rotors
                geared['tw_ratio'] = geared['total_thrust_lb'] / VEHICLE_WEIGHT_LB
                geared['prop_name'] = prop['name']
                geared['prop_weight_lb'] = prop['weight_lb']

                # Calculate hover RPM for geared (prop RPM and corresponding engine RPM)
                hover_rpm_prop = find_hover_rpm(prop, hover_thrust_per_rotor_N)
                if hover_rpm_prop:
                    geared['hover_rpm_prop'] = hover_rpm_prop
                    geared['hover_rpm_engine'] = hover_rpm_prop * optimal_ratio
                else:
                    geared['hover_rpm_prop'] = None
                    geared['hover_rpm_engine'] = None

                # Generate power curves for this combination
                curves = generate_propeller_engine_curves(prop, engine_key, optimal_ratio)
                results[engine_key]['curves'].append({
                    'prop_name': prop['name'],
                    'gear_ratio': optimal_ratio,
                    'curves': curves
                })

                results[engine_key]['geared'].append(geared)

                hover_prop_str = f"{hover_rpm_prop:>11.0f}" if hover_rpm_prop else "        N/A"
                hover_eng_str = f"{geared['hover_rpm_engine']:>10.0f}" if geared.get('hover_rpm_engine') else "       N/A"

                # Calculate hover FoM at hover RPM
                if hover_rpm_prop:
                    hover_fom = calc_figure_of_merit(prop, hover_rpm_prop)
                else:
                    hover_fom = None

                if verbose:
                    hover_fom_str = f"{hover_fom:>8.3f}" if hover_fom else "     N/A"
                    print(f"{prop['name']:<28} {optimal_ratio:>5.2f}x {geared['prop_rpm']:>11.0f} {geared['engine_rpm']:>11.0f} "
                          f"{hover_prop_str} {hover_eng_str} "
                          f"{geared['thrust_lb']:>8.2f}lb {geared['tw_ratio']:>6.2f} {hover_fom_str}")
            else:
                results[engine_key]['geared'].append(None)
                results[engine_key]['curves'].append(None)
                if verbose:
                    print(f"{prop['name']:<28} {'N/A':>6}")

    return results


def get_top_configurations(results, top_n=5):
    """
    Extract and rank top configurations by thrust, separated by geared vs direct drive.
    Returns dict with 'direct' and 'geared' lists.
    """
    direct_configs = []
    geared_configs = []

    for engine_key in results:
        eng = ENGINES[engine_key]

        # Direct drive configs
        for dd in results[engine_key]['direct']:
            n_rotors = dd.get('n_rotors', N_ROTORS)
            component_weight = eng['weight_lb'] + dd['prop_weight_lb']
            direct_configs.append({
                'engine': eng['name'],
                'engine_key': engine_key,
                'engine_weight_lb': eng['weight_lb'],
                'n_rotors': n_rotors,
                'prop': dd['prop_name'],
                'prop_weight_lb': dd['prop_weight_lb'],
                'component_weight_lb': component_weight,
                'type': 'Direct',
                'gear_ratio': 1.0,
                'thrust_lb': dd['thrust_lb'],
                'total_thrust_lb': dd['total_thrust_lb'],
                'tw_ratio': dd['tw_ratio'],
                'component_tw': dd['thrust_lb'] / component_weight,
                'prop_rpm': dd['prop_rpm'],
                'engine_rpm': dd['engine_rpm'],
                'fom': dd['fom']
            })

        # Geared configs
        for geared in results[engine_key]['geared']:
            if geared:
                n_rotors = geared.get('n_rotors', N_ROTORS)
                component_weight = eng['weight_lb'] + geared['prop_weight_lb'] + 1.0  # +1 lb for gearing
                geared_configs.append({
                    'engine': eng['name'],
                    'engine_key': engine_key,
                    'engine_weight_lb': eng['weight_lb'],
                    'n_rotors': n_rotors,
                    'prop': geared['prop_name'],
                    'prop_weight_lb': geared['prop_weight_lb'],
                    'component_weight_lb': component_weight,
                    'type': 'Geared',
                    'gear_ratio': geared['gear_ratio'],
                    'thrust_lb': geared['thrust_lb'],
                    'total_thrust_lb': geared['total_thrust_lb'],
                    'tw_ratio': geared['tw_ratio'],
                    'component_tw': geared['thrust_lb'] / component_weight,
                    'prop_rpm': geared['prop_rpm'],
                    'engine_rpm': geared['engine_rpm'],
                    'fom': geared['fom']
                })

    # Sort by thrust (descending)
    direct_configs.sort(key=lambda x: x['thrust_lb'], reverse=True)
    geared_configs.sort(key=lambda x: x['thrust_lb'], reverse=True)

    return {
        'direct': direct_configs[:top_n],
        'geared': geared_configs[:top_n]
    }


def print_top_configurations(top_configs):
    """
    Print the top configurations in formatted tables for both geared and direct drive.
    """
    # Direct Drive Table
    print("\n" + "=" * 130)
    print("  TOP DIRECT DRIVE CONFIGURATIONS (1:1)")
    print("=" * 130)
    print(f"{'Rank':<5} {'Engine':<26} {'Propeller':<28} {'Thrust':>8} {'Eng+Prop':>9} {'TotalWt':>9} {'Comp T/W':>9} {'Sys T/W':>8} {'RPM':>6}")
    print("-" * 130)

    for i, cfg in enumerate(top_configs['direct'], 1):
        n = cfg.get('n_rotors', N_ROTORS)
        total_weight = cfg['component_weight_lb'] * n
        print(f"{i:<5} {cfg['engine']:<26} {cfg['prop']:<28} "
              f"{n:>2}R {cfg['thrust_lb']:>6.2f}lb {cfg['component_weight_lb']:>7.2f}lb {total_weight:>7.2f}lb "
              f"{cfg['component_tw']:>9.2f} {cfg['tw_ratio']:>8.2f} {cfg['prop_rpm']:>6.0f}")

    print("-" * 130)

    # Geared Table
    print("\n" + "=" * 140)
    print("  TOP GEARED CONFIGURATIONS (90% efficiency)")
    print("=" * 140)
    print(f"{'Rank':<5} {'Engine':<26} {'Propeller':<28} {'Ratio':>6} {'Thrust':>8} {'Eng+Prop':>9} {'TotalWt':>9} {'Comp T/W':>9} {'Sys T/W':>8} {'PropRPM':>8}")
    print("-" * 140)

    for i, cfg in enumerate(top_configs['geared'], 1):
        n = cfg.get('n_rotors', N_ROTORS)
        total_weight = cfg['component_weight_lb'] * n
        print(f"{i:<5} {cfg['engine']:<26} {cfg['prop']:<28} "
              f"{n:>2}R {cfg['gear_ratio']:>5.2f}x {cfg['thrust_lb']:>6.2f}lb {cfg['component_weight_lb']:>7.2f}lb {total_weight:>7.2f}lb "
              f"{cfg['component_tw']:>9.2f} {cfg['tw_ratio']:>8.2f} {cfg['prop_rpm']:>8.0f}")

    print("-" * 140)
    print(f"\nNotes:")
    print(f"  R         = Number of rotors for that engine (DA-120 class: 4, DA-70/100 class: 6)")
    print(f"  Comp T/W  = Thrust per rotor / (Engine + Propeller weight)")
    print(f"  Sys T/W   = Total thrust (N rotors) / Vehicle weight ({VEHICLE_WEIGHT_LB} lb)")
    print(f"  TotalWt   = Total propulsion weight (Eng+Prop per rotor x N rotors)")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "=" * 80)
    print("  PROPELLER-ENGINE MATCHING: DIRECT DRIVE vs GEARED")
    print("=" * 80)
    print(f"\nVehicle: {VEHICLE_WEIGHT_LB} lb | Rotors: per engine (4 or 6) | Gearbox Efficiency: {GEARBOX_EFFICIENCY*100:.0f}%")

    # Run analysis
    results = analyze_all(verbose=True)
    
    
    # Get and display top 5 configurations
    top_configs = get_top_configurations(results, top_n=5)
    print_top_configurations(top_configs)
    

if __name__ == "__main__":
    main()
