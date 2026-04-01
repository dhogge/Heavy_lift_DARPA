"""

"""

import numpy as np
from Prop_eng import (
    ENGINES, PROPELLERS, N_ROTORS, Drone_weight, Payload_weight,
    GEARBOX_EFFICIENCY,
    calc_thrust_N, calc_power_W, calc_power_hp,
    find_hover_rpm, get_engine_power_interp,
    find_direct_drive_operating_point, find_geared_operating_point,
    optimize_gear_ratio, analyze_all, get_top_configurations
)  
from Fuel import FuelModule

# =============================================================================
# UNIT CONVERSIONS
# =============================================================================
NM_TO_FT = 6076.12 
KTS_TO_FPS = 1.68781
LB_TO_N = 4.44822     
RHO_SL_IMP = 0.002378  
RHO_SL_SI = 1.225        
FUEL_DENSITY_LB_PER_ML = 0.00165  

# =============================================================================
# MISSION PARAMETERS 
# =============================================================================
CLIMB_ALTITUDE_FT = 200        
CLIMB_RATE_FPM = 500      
EQUIV_FLAT_PLATE_AREA_SQFT = 2.0 
DT_SEC = 1.0      
K_INDUCED = 1.15     


# =============================================================================
# ENGINE KEY MAPPING: Prop_eng -> Fuel.py
# =============================================================================
FUEL_KEY_MAP = {
    'DA-70':      'DA70',
    'DA-100':     'DA100',
    'DA-100-EFI': 'DA100',
    'DA-120-EFI': 'DA120',
    'DA-120':     'DA120',
}


def get_fuel_key(engine_key):
    """Map a Prop_eng engine key to the Fuel.py engine name."""
    return FUEL_KEY_MAP.get(engine_key, engine_key.replace('-', ''))


# =============================================================================
# MISSION PHASE DATA
# =============================================================================
class PhaseResult:
    """Stores results for one mission phase."""
    def __init__(self, name):
        self.name = name
        self.duration_sec = 0.0
        self.distance_nm = 0.0
        self.fuel_ml = 0.0
        self.fuel_lb = 0.0
        self.start_weight_lb = 0.0
        self.end_weight_lb = 0.0
        self.avg_prop_rpm = 0.0
        self.avg_engine_rpm = 0.0
        self.avg_power_hp_per_rotor = 0.0
        self.avg_fuel_rate_ml_min = 0.0 


# =============================================================================
# MISSION SIMULATION CLASS
# =============================================================================
class MissionSimulation:
    """
    """

    def __init__(self, engine_key, prop_index, gear_ratio=1.0,
                 climb_alt_ft=CLIMB_ALTITUDE_FT,
                 climb_rate_fpm=CLIMB_RATE_FPM,
                 flat_plate_sqft=EQUIV_FLAT_PLATE_AREA_SQFT):
        # Configuration
        self.engine_key = engine_key
        self.engine = ENGINES[engine_key]
        self.prop = PROPELLERS[prop_index]
        self.gear_ratio = gear_ratio
        self.geared = abs(gear_ratio - 1.0) > 0.01
        self.fuel_key = get_fuel_key(engine_key)
        self.n_rotors = self.engine.get('n_rotors', N_ROTORS)

        # Mission parameters
        self.climb_alt_ft = climb_alt_ft
        self.climb_rate_fpm = climb_rate_fpm
        self.flat_plate_sqft = flat_plate_sqft

        # Results
        self.phases = []

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------
    def _engine_rpm(self, prop_rpm):
        return prop_rpm * self.gear_ratio

    def _available_power_hp(self, engine_rpm):
        interp = get_engine_power_interp(self.engine_key)
        hp = float(interp(engine_rpm))
        if self.geared:
            hp *= GEARBOX_EFFICIENCY
        return hp

    def _find_rpm_for_thrust(self, thrust_N):

        prop_rpm = find_hover_rpm(self.prop, thrust_N)
        if prop_rpm is None:
            return None, None

        eng_rpm = self._engine_rpm(prop_rpm)

        rpm_data = self.engine['RPM']
        if eng_rpm > rpm_data[-1]:
            return None, None
        if eng_rpm < rpm_data[0]:

            eng_rpm = float(rpm_data[0])
            prop_rpm = eng_rpm / self.gear_ratio

        # Check engine has enough power
        required_hp = calc_power_hp(self.prop, prop_rpm)
        available_hp = self._available_power_hp(eng_rpm)
        if required_hp > available_hp * 1.005: 
            return None, None

        return prop_rpm, eng_rpm

    # -----------------------------------------------------------------
    # Cruise speed computation
    # -----------------------------------------------------------------
    def _max_power_per_rotor_hp(self):
        if self.geared:
            op = find_geared_operating_point(
                self.prop, self.engine_key, self.gear_ratio)
        else:
            op = find_direct_drive_operating_point(self.prop, self.engine_key)
        return op['power_hp']

    def compute_cruise_speeds(self, weight_lb):
        """
        momentum theory,nadvance ratio skew corrections.
        """
        P_avail = self._max_power_per_rotor_hp()

        T_rotor_lb = weight_lb / self.n_rotors
        T_rotor_N = T_rotor_lb * LB_TO_N
        diam_ft = self.prop['diameter_in'] / 12.0
        R_ft = diam_ft / 2.0
        A_disk = np.pi * R_ft ** 2

        v_ih = np.sqrt(T_rotor_lb / (2.0 * RHO_SL_IMP * A_disk))
        
        hover_rpm = find_hover_rpm(self.prop, T_rotor_N)
        P_hover = calc_power_hp(self.prop, hover_rpm) if hover_rpm else 0.0
        P_ind_hover = T_rotor_lb * v_ih / 550.0
        
        P_profile = max(P_hover - K_INDUCED * P_ind_hover, 0.05 * P_hover)

        omega = hover_rpm * (np.pi / 30.0) if hover_rpm else 1.0
        tip_speed_fps = omega * R_ft

        V_kts = np.linspace(0.5, 150.0, 2000)
        V_fps = V_kts * KTS_TO_FPS

        P_ind = np.empty_like(V_fps)
        P_par = np.empty_like(V_fps)
        P_tot = np.empty_like(V_fps)
        Tilt_angles = np.empty_like(V_fps)

        vih4 = v_ih ** 4

        for i, V in enumerate(V_fps):
            D = 0.5 * RHO_SL_IMP * V ** 2 * self.flat_plate_sqft
            theta = np.arctan2(D, weight_lb)
            Tilt_angles[i] = np.degrees(theta)
            
            T = np.sqrt(weight_lb ** 2 + D ** 2) / self.n_rotors

            # Glauert induced velocity
            V2 = V ** 2
            vi = np.sqrt(max((-V2 + np.sqrt(V2 ** 2 + 4.0 * vih4)) / 2.0, 0.0))

            # Advance Ratio & Profile Power
            mu = (V * np.cos(theta)) / tip_speed_fps
            P_prof_corr = P_profile * (1.0 + 4.65 * mu**2)

            # Skew Angle & Dynamic Induced Factor
            chi = np.arctan2(V * np.cos(theta), V * np.sin(theta) + vi)
            kappa_G = np.tan(chi / 2.0)
            K_dyn = K_INDUCED * (1.0 + 0.5 * kappa_G**2)

            P_ind[i] = K_dyn * T * vi / 550.0
            P_par[i] = D * V / (self.n_rotors * 550.0)
            P_tot[i] = P_ind[i] + P_par[i] + P_prof_corr

        i_endur = int(np.argmin(P_tot))
        V_endurance = float(V_kts[i_endur])
        Theta_endurance = float(Tilt_angles[i_endur])

        P_over_V = P_tot / V_fps
        i_range = int(np.argmin(P_over_V))
        V_range = float(V_kts[i_range])
        Theta_range = float(Tilt_angles[i_range])

        feasible = np.where(P_tot <= P_avail)[0]
        if len(feasible) > 0:
            V_max = float(V_kts[feasible[-1]])
            Theta_max = float(Tilt_angles[feasible[-1]])
        else:
            V_max = 0.0
            Theta_max = 0.0

        return {
            'V_best_range_kts':         V_range,
            'V_best_endurance_kts':     V_endurance,
            'V_max_kts':                V_max,
            'Theta_best_range_deg':     Theta_range,
            'Theta_best_endurance_deg': Theta_endurance,
            'Theta_max_speed_deg':      Theta_max,
            'P_at_best_range_hp':       float(P_tot[i_range]),
            'P_at_best_endur_hp':       float(P_tot[i_endur]),
            'P_available_hp':           float(P_avail),
            'P_hover_hp':               float(P_hover),
            'P_profile_hp':             float(P_profile),
            'v_i_hover_fps':            float(v_ih),
            'V_kts': V_kts,
            'P_total_hp':    P_tot,
            'Tilt_deg':      Tilt_angles
        }
        """
        """
        P_avail = self._max_power_per_rotor_hp()

        # --- Per-rotor hover baseline ---
        T_rotor_lb = weight_lb / self.n_rotors
        T_rotor_N = T_rotor_lb * LB_TO_N
        diam_ft = self.prop['diameter_in'] / 12.0
        A_disk = np.pi * (diam_ft / 2.0) ** 2           # ft^2

        # Hover induced velocity  (imperial: lbf, slug/ft^3, ft^2 -> ft/s)
        v_ih = np.sqrt(T_rotor_lb / (2.0 * RHO_SL_IMP * A_disk))

        # Hover power from the static prop model
        hover_rpm = find_hover_rpm(self.prop, T_rotor_N)
        P_hover = calc_power_hp(self.prop, hover_rpm) if hover_rpm else 0.0

        # Ideal induced power in hover
        P_ind_hover = T_rotor_lb * v_ih / 550.0         # hp

        # Profile power = (hover shaft power) - k * (ideal induced power)
        P_profile = max(P_hover - K_INDUCED * P_ind_hover,
                        0.05 * P_hover)

        # --- Sweep forward speeds ---
        V_kts = np.linspace(0.5, 150.0, 2000)
        V_fps = V_kts * KTS_TO_FPS

        P_ind = np.empty_like(V_fps)
        P_par = np.empty_like(V_fps)
        P_tot = np.empty_like(V_fps)

        vih4 = v_ih ** 4

        for i, V in enumerate(V_fps):
            D = 0.5 * RHO_SL_IMP * V ** 2 * self.flat_plate_sqft
            T = np.sqrt(weight_lb ** 2 + D ** 2) / self.n_rotors

            # Glauert induced velocity
            V2 = V ** 2
            vi = np.sqrt(max((-V2 + np.sqrt(V2 ** 2 + 4.0 * vih4)) / 2.0, 0.0))

            P_ind[i] = K_INDUCED * T * vi / 550.0
            P_par[i] = D * V / (self.n_rotors * 550.0)
            P_tot[i] = P_ind[i] + P_par[i] + P_profile

        # --- Extract characteristic speeds ---
        i_endur = int(np.argmin(P_tot))
        V_endurance = float(V_kts[i_endur])

        P_over_V = P_tot / V_fps
        i_range = int(np.argmin(P_over_V))
        V_range = float(V_kts[i_range])

        feasible = np.where(P_tot <= P_avail)[0]
        V_max = float(V_kts[feasible[-1]]) if len(feasible) > 0 else 0.0

        return {
            'V_best_range_kts':     V_range,
            'V_best_endurance_kts': V_endurance,
            'V_max_kts':            V_max,
            'P_at_best_range_hp':   float(P_tot[i_range]),
            'P_at_best_endur_hp':   float(P_tot[i_endur]),
            'P_available_hp':       float(P_avail),
            'P_hover_hp':           float(P_hover),
            'P_profile_hp':         float(P_profile),
            'v_i_hover_fps':        float(v_ih),
            # curve data
            'V_kts': V_kts,
            'P_total_hp':    P_tot,
            'P_induced_hp':  P_ind,
            'P_parasite_hp': P_par,
        }

    @staticmethod
    def _print_speed_analysis(label, spd):
        """Print the cruise speed analysis for a given weight condition."""
        print(f"\n  Cruise Speed Analysis — {label}")
        print(f"  {'-' * 60}")
        print(f"    Hover power/rotor:           {spd['P_hover_hp']:.2f} hp")
        print(f"    Profile power/rotor:         {spd['P_profile_hp']:.2f} hp")
        print(f"    Hover induced velocity:      {spd['v_i_hover_fps']:.1f} ft/s")
        print(f"    Available power/rotor:       {spd['P_available_hp']:.2f} hp")
        print(f"    ---")
        print(f"    Best-endurance speed:        {spd['V_best_endurance_kts']:.1f} kts  "
              f"({spd['P_at_best_endur_hp']:.2f} hp/rotor)")
        print(f"    Best-range speed:            {spd['V_best_range_kts']:.1f} kts  "
              f"({spd['P_at_best_range_hp']:.2f} hp/rotor)")
        print(f"    Maximum speed:               {spd['V_max_kts']:.1f} kts  "
              f"({spd['P_available_hp']:.2f} hp/rotor)")
        print(f"    ---")
        print(f"    Cruise Tilt Angles & Speeds")
        print(f"      At best-endurance ({spd['V_best_endurance_kts']:.1f} kts):  "
              f"{spd['Theta_best_endurance_deg']:.2f}°")
        print(f"      At best-range     ({spd['V_best_range_kts']:.1f} kts):  "
              f"{spd['Theta_best_range_deg']:.2f}°")
        print(f"      At max speed      ({spd['V_max_kts']:.1f} kts):  "
              f"{spd['Theta_max_speed_deg']:.2f}°")

    # -----------------------------------------------------------------
    # Phase simulations
    # -----------------------------------------------------------------
    def _simulate_hover_climb(self, weight_lb):
        """Phase 1: vertical climb at constant rate."""
        phase = PhaseResult("Hover Climb (with payload)")
        phase.start_weight_lb = weight_lb

        duration_sec = (self.climb_alt_ft / self.climb_rate_fpm) * 60.0
        climb_fps = self.climb_rate_fpm / 60.0

        w = weight_lb
        fuel_ml = 0.0
        rpms_p, rpms_e, powers, frates = [], [], [], []

        for _ in np.arange(0, duration_sec, DT_SEC):
            thrust_hover_N = (w / self.n_rotors) * LB_TO_N

            # Extra thrust for climb via momentum theory approximation
            diameter_m = self.prop['diameter_in'] * 0.0254
            disk_area = np.pi * (diameter_m / 2) ** 2
            v_ind = np.sqrt(max(thrust_hover_N, 0.1) / (2 * RHO_SL_SI * disk_area))
            climb_factor = 1.0 + (climb_fps * 0.3048) / (2 * v_ind)
            climb_factor = min(climb_factor, 1.30)  # cap at 30 % extra

            thrust_needed = thrust_hover_N * climb_factor

            p_rpm, e_rpm = self._find_rpm_for_thrust(thrust_needed)
            if p_rpm is None:
                # Fall back to pure hover thrust
                p_rpm, e_rpm = self._find_rpm_for_thrust(thrust_hover_N)
            if p_rpm is None:
                print(f"  WARNING: cannot sustain flight at {w:.1f} lb")
                break

            hp = calc_power_hp(self.prop, p_rpm)
            fr = FuelModule.get_consumption(self.fuel_key, e_rpm)  # ml/min per engine

            step_fuel = fr * self.n_rotors * (DT_SEC / 60.0)  # total ml this step
            fuel_ml += step_fuel
            w -= step_fuel * FUEL_DENSITY_LB_PER_ML

            rpms_p.append(p_rpm)
            rpms_e.append(e_rpm)
            powers.append(hp)
            frates.append(fr)

        phase.duration_sec = duration_sec
        phase.distance_nm = 0.0
        phase.fuel_ml = fuel_ml
        phase.fuel_lb = fuel_ml * FUEL_DENSITY_LB_PER_ML
        phase.end_weight_lb = w
        phase.avg_prop_rpm = float(np.mean(rpms_p)) if rpms_p else 0
        phase.avg_engine_rpm = float(np.mean(rpms_e)) if rpms_e else 0
        phase.avg_power_hp_per_rotor = float(np.mean(powers)) if powers else 0
        phase.avg_fuel_rate_ml_min = float(np.mean(frates)) if frates else 0

        self.phases.append(phase)
        return w

    def _simulate_cruise(self, distance_nm, speed_kts, weight_lb, label):
        """Forward-flight cruise phase (constant speed, level flight)."""
        phase = PhaseResult(label)
        phase.start_weight_lb = weight_lb

        speed_fps = speed_kts * KTS_TO_FPS
        duration_sec = (distance_nm * NM_TO_FT) / speed_fps

        w = weight_lb
        fuel_ml = 0.0
        rpms_p, rpms_e, powers, frates = [], [], [], []

        for _ in np.arange(0, duration_sec, DT_SEC):
            # Parasitic drag
            drag_lb = 0.5 * RHO_SL_IMP * speed_fps ** 2 * self.flat_plate_sqft

            # Total thrust vector magnitude  T = sqrt(W^2 + D^2)
            total_thrust_lb = np.sqrt(w ** 2 + drag_lb ** 2)
            thrust_per_rotor_N = (total_thrust_lb / self.n_rotors) * LB_TO_N

            p_rpm, e_rpm = self._find_rpm_for_thrust(thrust_per_rotor_N)
            if p_rpm is None:
                # Fall back to hover-only thrust
                hover_N = (w / self.n_rotors) * LB_TO_N
                p_rpm, e_rpm = self._find_rpm_for_thrust(hover_N)
            if p_rpm is None:
                print(f"  WARNING: cannot sustain cruise at {w:.1f} lb")
                break

            hp = calc_power_hp(self.prop, p_rpm)
            fr = FuelModule.get_consumption(self.fuel_key, e_rpm)

            step_fuel = fr * self.n_rotors * (DT_SEC / 60.0)
            fuel_ml += step_fuel
            w -= step_fuel * FUEL_DENSITY_LB_PER_ML

            rpms_p.append(p_rpm)
            rpms_e.append(e_rpm)
            powers.append(hp)
            frates.append(fr)

        phase.duration_sec = duration_sec
        phase.distance_nm = distance_nm
        phase.fuel_ml = fuel_ml
        phase.fuel_lb = fuel_ml * FUEL_DENSITY_LB_PER_ML
        phase.end_weight_lb = w
        phase.avg_prop_rpm = float(np.mean(rpms_p)) if rpms_p else 0
        phase.avg_engine_rpm = float(np.mean(rpms_e)) if rpms_e else 0
        phase.avg_power_hp_per_rotor = float(np.mean(powers)) if powers else 0
        phase.avg_fuel_rate_ml_min = float(np.mean(frates)) if frates else 0

        self.phases.append(phase)
        return w

    def _simulate_hover_descent(self, weight_lb, label="Hover Descent"):
        """Vertical descent at constant rate (same altitude as climb)."""
        phase = PhaseResult(label)
        phase.start_weight_lb = weight_lb

        duration_sec = (self.climb_alt_ft / self.climb_rate_fpm) * 60.0
        descent_fps = self.climb_rate_fpm / 60.0  # same rate as climb

        w = weight_lb
        fuel_ml = 0.0
        rpms_p, rpms_e, powers, frates = [], [], [], []

        for _ in np.arange(0, duration_sec, DT_SEC):
            thrust_hover_N = (w / self.n_rotors) * LB_TO_N


            diameter_m = self.prop['diameter_in'] * 0.0254
            disk_area = np.pi * (diameter_m / 2) ** 2
            v_ind = np.sqrt(max(thrust_hover_N, 0.1) / (2 * RHO_SL_SI * disk_area))
            descent_factor = max(1.0 - (descent_fps * 0.3048) / (2 * v_ind), 0.70)

            thrust_needed = thrust_hover_N * descent_factor

            p_rpm, e_rpm = self._find_rpm_for_thrust(thrust_needed)
            if p_rpm is None:
                # Fall back to pure hover thrust
                p_rpm, e_rpm = self._find_rpm_for_thrust(thrust_hover_N)
            if p_rpm is None:
                print(f"  WARNING: cannot sustain flight at {w:.1f} lb")
                break

            hp = calc_power_hp(self.prop, p_rpm)
            fr = FuelModule.get_consumption(self.fuel_key, e_rpm)

            step_fuel = fr * self.n_rotors * (DT_SEC / 60.0)
            fuel_ml += step_fuel
            w -= step_fuel * FUEL_DENSITY_LB_PER_ML

            rpms_p.append(p_rpm)
            rpms_e.append(e_rpm)
            powers.append(hp)
            frates.append(fr)

        phase.duration_sec = duration_sec
        phase.distance_nm = 0.0
        phase.fuel_ml = fuel_ml
        phase.fuel_lb = fuel_ml * FUEL_DENSITY_LB_PER_ML
        phase.end_weight_lb = w
        phase.avg_prop_rpm = float(np.mean(rpms_p)) if rpms_p else 0
        phase.avg_engine_rpm = float(np.mean(rpms_e)) if rpms_e else 0
        phase.avg_power_hp_per_rotor = float(np.mean(powers)) if powers else 0
        phase.avg_fuel_rate_ml_min = float(np.mean(frates)) if frates else 0

        self.phases.append(phase)
        return w

    def _simulate_payload_drop(self, weight_lb):
        """Instantaneous payload release (on ground)."""
        phase = PhaseResult("Payload Drop")
        phase.start_weight_lb = weight_lb
        phase.end_weight_lb = weight_lb - Payload_weight
        self.phases.append(phase)
        return phase.end_weight_lb

    # -----------------------------------------------------------------
    # Full mission
    # -----------------------------------------------------------------
    def run(self, fuel_load_lb, cruise_speed_kts=None):
        """

        """
        self.phases.clear()
        gross_weight = Drone_weight + Payload_weight + fuel_load_lb

        # ---- Header ----
        drive_str = f"Geared ({self.gear_ratio:.2f}x, {GEARBOX_EFFICIENCY*100:.0f}% eff)" \
                    if self.geared else "Direct Drive (1:1)"
        print("\n" + "=" * 70)
        print("  HEAVY-LIFT DRONE MISSION SIMULATION")
        print("=" * 70)
        print(f"\n  Configuration")
        print(f"    Engine:      {self.engine['name']}")
        print(f"    Propeller:   {self.prop['name']}")
        print(f"    Drive:       {drive_str}")
        print(f"    Rotors:      {self.n_rotors}")
        print(f"\n  Weights")
        print(f"    Airframe:    {Drone_weight:.1f} lb")
        print(f"    Payload:     {Payload_weight:.1f} lb")
        print(f"    Fuel load:   {fuel_load_lb:.1f} lb  "
              f"({fuel_load_lb / FUEL_DENSITY_LB_PER_ML:.0f} ml)")
        print(f"    Gross T/O:   {gross_weight:.1f} lb")
        print(f"\n  Mission Parameters")
        print(f"    Climb altitude:   {self.climb_alt_ft} ft")
        print(f"    Climb rate:       {self.climb_rate_fpm} ft/min")
        print(f"    Flat plate area:  {self.flat_plate_sqft} sq ft")

        w = gross_weight

        # --- Determine cruise speeds ---
        if cruise_speed_kts is not None:
            V_cruise_laden = cruise_speed_kts
            V_cruise_unladen = cruise_speed_kts
            print(f"\n  Cruise speed (fixed):  {cruise_speed_kts:.1f} kts")

            # Compute tilt angle at the fixed cruise speed
            spd_laden = self.compute_cruise_speeds(gross_weight)
            V_arr = spd_laden['V_kts']
            T_arr = spd_laden['Tilt_deg']
            idx = int(np.argmin(np.abs(V_arr - cruise_speed_kts)))
            tilt_at_cruise = float(T_arr[idx])
            print(f"  Tilt angle at {cruise_speed_kts:.1f} kts (laden):   {tilt_at_cruise:.2f}°")

            unladen_weight = gross_weight - Payload_weight
            spd_unladen = self.compute_cruise_speeds(unladen_weight)
            V_arr_u = spd_unladen['V_kts']
            T_arr_u = spd_unladen['Tilt_deg']
            idx_u = int(np.argmin(np.abs(V_arr_u - cruise_speed_kts)))
            tilt_at_cruise_u = float(T_arr_u[idx_u])
            print(f"  Tilt angle at {cruise_speed_kts:.1f} kts (unladen): {tilt_at_cruise_u:.2f}°")
        else:
            spd_laden = self.compute_cruise_speeds(gross_weight)
            self._print_speed_analysis(f"Laden ({gross_weight:.0f} lb)", spd_laden)
            V_cruise_laden = spd_laden['V_best_range_kts']

            unladen_weight = gross_weight - Payload_weight
            spd_unladen = self.compute_cruise_speeds(unladen_weight)
            self._print_speed_analysis(f"Unladen ({unladen_weight:.0f} lb)", spd_unladen)
            V_cruise_unladen = spd_unladen['V_best_range_kts']

        # Phase 1 – Hover Climb (laden)
        self._print_phase_header(1, f"Hover Climb to {self.climb_alt_ft} ft (with payload)")
        w = self._simulate_hover_climb(w)
        self._print_phase_result(self.phases[-1])

        # Phase 2 – Cruise 4 nm with payload
        self._print_phase_header(2,
            f"Cruise 4 nm with payload at {V_cruise_laden:.1f} kts")
        w = self._simulate_cruise(4.0, V_cruise_laden, w,
                                  "Cruise 4 nm (with payload)")
        self._print_phase_result(self.phases[-1])

        # Phase 3 – Hover Descend to ground (laden)
        self._print_phase_header(3,
            f"Hover Descend to ground (with payload)")
        w = self._simulate_hover_descent(w, "Hover Descent (with payload)")
        self._print_phase_result(self.phases[-1])

        # Phase 4 – Payload Drop (on ground)
        self._print_phase_header(4, f"Payload Drop on ground ({Payload_weight:.0f} lb)")
        w = self._simulate_payload_drop(w)
        p = self.phases[-1]
        print(f"    Weight: {p.start_weight_lb:.1f} -> {p.end_weight_lb:.1f} lb")

        # Phase 5 – Hover Climb back to altitude (unladen)
        self._print_phase_header(5,
            f"Hover Climb to {self.climb_alt_ft} ft (no payload)")
        w = self._simulate_hover_climb(w)
        # Rename so summary shows the distinction
        self.phases[-1].name = "Hover Climb (no payload)"
        self._print_phase_result(self.phases[-1])

        # Phase 6 – Cruise 1 nm without payload
        self._print_phase_header(6,
            f"Cruise 1 nm (no payload) at {V_cruise_unladen:.1f} kts")
        w = self._simulate_cruise(1.0, V_cruise_unladen, w,
                                  "Cruise 1 nm (no payload)")
        self._print_phase_result(self.phases[-1])

        # Summary
        self._print_summary(fuel_load_lb)

    # -----------------------------------------------------------------
    # Pretty printing
    # -----------------------------------------------------------------
    @staticmethod
    def _print_phase_header(num, title):
        print(f"\n  Phase {num}: {title}")
        print(f"  {'-' * 60}")

    def _print_phase_result(self, p):
        mins = p.duration_sec / 60.0
        print(f"    Duration:         {p.duration_sec:.0f} s  ({mins:.1f} min)")
        if p.distance_nm > 0:
            print(f"    Distance:         {p.distance_nm:.1f} nm")
        print(f"    Avg prop RPM:     {p.avg_prop_rpm:.0f}")
        print(f"    Avg engine RPM:   {p.avg_engine_rpm:.0f}")
        print(f"    Avg power/rotor:  {p.avg_power_hp_per_rotor:.2f} hp")
        print(f"    Avg fuel rate:    {p.avg_fuel_rate_ml_min:.1f} ml/min per engine  "
              f"({p.avg_fuel_rate_ml_min * self.n_rotors:.1f} ml/min total)")
        print(f"    Fuel consumed:    {p.fuel_ml:.1f} ml  ({p.fuel_lb:.3f} lb)")
        print(f"    Weight:           {p.start_weight_lb:.1f} -> {p.end_weight_lb:.1f} lb")

    def _print_summary(self, fuel_load_lb):
        total_fuel_ml = sum(p.fuel_ml for p in self.phases)
        total_fuel_lb = total_fuel_ml * FUEL_DENSITY_LB_PER_ML
        total_time = sum(p.duration_sec for p in self.phases)
        total_dist = sum(p.distance_nm for p in self.phases)
        remaining_lb = fuel_load_lb - total_fuel_lb
        remaining_ml = remaining_lb / FUEL_DENSITY_LB_PER_ML

        print("\n" + "=" * 90)
        print("  MISSION SUMMARY")
        print("=" * 90)
        hdr = (f"  {'Phase':<33} {'Time':>8} {'Dist':>7} "
               f"{'Fuel(ml)':>10} {'Fuel(lb)':>10} {'End Wt(lb)':>11}")
        print(hdr)
        print("  " + "-" * 86)

        for p in self.phases:
            t_str = f"{p.duration_sec:.0f}s" if p.duration_sec > 0 else "-"
            d_str = f"{p.distance_nm:.1f} nm" if p.distance_nm > 0 else "-"
            fm_str = f"{p.fuel_ml:.1f}" if p.fuel_ml > 0 else "-"
            fl_str = f"{p.fuel_lb:.3f}" if p.fuel_lb > 0 else "-"
            print(f"  {p.name:<33} {t_str:>8} {d_str:>7} "
                  f"{fm_str:>10} {fl_str:>10} {p.end_weight_lb:>11.1f}")

        print("  " + "-" * 86)
        print(f"  {'TOTAL':<33} {total_time:>7.0f}s {total_dist:>5.1f} nm "
              f"{total_fuel_ml:>10.1f} {total_fuel_lb:>10.3f} "
              f"{self.phases[-1].end_weight_lb:>11.1f}")
        print("  " + "-" * 86)

        pct = (remaining_lb / fuel_load_lb) * 100 if fuel_load_lb > 0 else 0
        print(f"\n  Fuel loaded:      {fuel_load_lb:.1f} lb  "
              f"({fuel_load_lb / FUEL_DENSITY_LB_PER_ML:.0f} ml)")
        print(f"  Fuel consumed:    {total_fuel_lb:.3f} lb  ({total_fuel_ml:.0f} ml)")
        print(f"  Fuel remaining:   {remaining_lb:.3f} lb  ({remaining_ml:.0f} ml)")
        print(f"  Reserve:          {pct:.1f}%")
        print(f"\n  Total mission time:  {total_time / 60:.1f} min")
        print(f"  Total distance:      {total_dist:.1f} nm")
        print()


# =============================================================================
# CONFIGURATIONS TO SIMULATE
# =============================================================================
CONFIGS = [
    # (engine_key, prop_index, gear_ratio, label)
    ('DA-70',  4, 1.0, 'DA-70  x6 + Mejzlik 26x8.7  (direct)'),   # 6-rotor
]

CRUISE_SPEED_KTS = 30.0
FUEL_LOAD_LB = 10.0


# =============================================================================
# MAIN
# =============================================================================
def main():
    for engine_key, prop_idx, gear_ratio, label in CONFIGS:
        print(f"\n{'#' * 72}")
        print(f"#  {label}")
        print(f"{'#' * 72}")
        sim = MissionSimulation(engine_key, prop_idx, gear_ratio)
        sim.run(FUEL_LOAD_LB, cruise_speed_kts=CRUISE_SPEED_KTS)


if __name__ == "__main__":
    main()
