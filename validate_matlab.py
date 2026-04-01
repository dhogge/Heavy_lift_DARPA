"""

"""

import numpy as np
import sys
sys.path.insert(0, '.')
from Fuel import FuelModule
from Prop_eng import ENGINES, PROPELLERS, Drone_weight, Payload_weight, find_hover_rpm
from mission_simulation import LB_TO_N, FUEL_DENSITY_LB_PER_ML, get_fuel_key, FUEL_LOAD_LB

# Use the SAME engine/prop as wing_analysis.py
ENGINE_KEY = 'DA-70'
PROP_IDX = 4
eng = ENGINES[ENGINE_KEY]
prop = PROPELLERS[PROP_IDX]
n_rotors = eng['n_rotors']
fuel_key = get_fuel_key(ENGINE_KEY)

print('=' * 70)
print('VALIDATION: Using MATLAB assumptions with our fuel model')
print('=' * 70)
print(f'Engine: {ENGINE_KEY}, Prop: {prop["name"]}, Rotors: {n_rotors}')
print(f'Fuel key: {fuel_key}')
print()

# ================================================================
# MATLAB ASSUMPTIONS (Jordan Massey code)
# ================================================================
# Course
cruise_loaded_dist = 4 * 1852  # m
cruise_unloaded_dist = 1 * 1852  # m
climb_height = 250 * 0.3048  # m

# Geometry
turn_radius = 10  # m
lap_dist = 2 * 250  # m (straights only)
n_laps = (int(np.ceil(cruise_loaded_dist / lap_dist))
          + int(np.ceil(cruise_unloaded_dist / lap_dist)))

# Speeds (with wing)
cruise_speed = 31  # m/s
climb_speed = 10  # m/s
descent_ratio = 0.5

# Times
turn_time_each = 10  # s
corner_time = 2 * turn_time_each * n_laps  # s
corner_time_min = corner_time / 60

climb_time = 2 * climb_height / climb_speed  # s
climb_time_min = climb_time / 60
descend_time_min = climb_time_min / descent_ratio

cruise_loaded_time = cruise_loaded_dist / cruise_speed  # s
cruise_loaded_time_min = cruise_loaded_time / 60
cruise_unloaded_time = cruise_unloaded_dist / cruise_speed  # s
cruise_unloaded_time_min = cruise_unloaded_time / 60

reserve_time = 5  # min

# MATLAB RPMs
cruise_loaded_krpm = 5.300
cruise_unloaded_krpm = 2.000
climb_krpm = 5.500
descent_krpm = climb_krpm * np.sqrt(descent_ratio)
corner_krpm = 6.500
reserve_krpm = cruise_unloaded_krpm

print('--- MATLAB RPM Assumptions ---')
rpms = {
    'Climb': climb_krpm * 1000,
    'Descent': descent_krpm * 1000,
    'Cruise Loaded': cruise_loaded_krpm * 1000,
    'Cruise Unloaded': cruise_unloaded_krpm * 1000,
    'Corner': corner_krpm * 1000,
    'Reserve': reserve_krpm * 1000,
}

print(f'  n_laps = {n_laps}, total turns = {2 * n_laps}')
print()

# ================================================================
# Use OUR fuel model at the MATLAB RPMs
# ================================================================
print('--- Fuel rates from OUR DA-70 fuel model at MATLAB RPMs ---')
for name, rpm in rpms.items():
    rate = FuelModule.get_consumption(fuel_key, rpm)
    print(f'  {name:20s}: {rpm:6.0f} RPM -> {rate:6.2f} ml/min/engine '
          f'-> {rate * n_rotors:6.1f} ml/min total')

print()
print('--- Mission Fuel Budget (MATLAB assumptions + our fuel model) ---')
print(f'{"Stage":<20s} {"Time (min)":>10s} {"RPM":>8s} '
      f'{"Rate (ml/min)":>14s} {"Fuel (ml)":>10s} {"Fuel (g)":>10s}')
print('-' * 75)

stages = [
    ('Climb',           climb_time_min,           climb_krpm * 1000),
    ('Descent',         descend_time_min,         descent_krpm * 1000),
    ('Cruise Loaded',   cruise_loaded_time_min,   cruise_loaded_krpm * 1000),
    ('Cruise Unloaded', cruise_unloaded_time_min, cruise_unloaded_krpm * 1000),
    ('Corner',          corner_time_min,          corner_krpm * 1000),
    ('Reserve',         reserve_time,             reserve_krpm * 1000),
]

fuel_density = 0.75  # g/ml for gasoline
total_fuel_ml = 0
total_time = 0
fuel_by_stage = {}

for name, time_min, rpm in stages:
    rate = FuelModule.get_consumption(fuel_key, rpm)  # ml/min per engine
    total_rate = rate * n_rotors  # ml/min all engines
    fuel_ml = total_rate * time_min  # ml
    fuel_g = fuel_ml * fuel_density
    total_fuel_ml += fuel_ml
    total_time += time_min
    fuel_by_stage[name] = fuel_ml
    print(f'{name:<20s} {time_min:10.2f} {rpm:8.0f} '
          f'{total_rate:14.1f} {fuel_ml:10.1f} {fuel_g:10.1f}')

print('-' * 75)
total_fuel_g = total_fuel_ml * fuel_density
total_fuel_kg = total_fuel_g / 1000
total_fuel_lb = total_fuel_kg * 2.205
print(f'{"TOTAL":<20s} {total_time:10.2f} {"":8s} '
      f'{"":14s} {total_fuel_ml:10.1f} {total_fuel_g:10.1f}')
print(f'  Total: {total_fuel_g:.0f} g = {total_fuel_kg:.2f} kg = '
      f'{total_fuel_lb:.2f} lb')
print(f'  Total time: {total_time:.2f} min')

# ================================================================
# Fuel FRACTIONS
# ================================================================
print()
print('--- Fuel Breakdown (% of total) ---')
for name, fuel_ml in fuel_by_stage.items():
    pct = 100 * fuel_ml / total_fuel_ml
    bar = '#' * int(pct / 2)
    print(f'  {name:<20s}: {pct:5.1f}%  {bar}')

corner_pct = 100 * fuel_by_stage['Corner'] / total_fuel_ml
print(f'\n  >>> CORNER FUEL FRACTION: {corner_pct:.1f}% <<<')
if corner_pct > 40:
    print('  CONFIRMED: Corners are ~50% of fuel under MATLAB assumptions')
else:
    print(f'  Note: corners are {corner_pct:.1f}%, not quite 50%')

# ================================================================
# Sensitivity: What drives the 50%?
# ================================================================
print()
print('=' * 70)
print('SENSITIVITY: Which MATLAB assumptions matter most?')
print('=' * 70)

# Test 1: MATLAB speed but physics-based turn time (arc/speed)
print()
print('Test 1: MATLAB 31 m/s cruise, but physics turn time (arc/speed)')
our_turn_radius_m = 15.24  # 50 ft
turn_arc_m = np.pi * our_turn_radius_m
our_turn_time_each = turn_arc_m / cruise_speed  # at 31 m/s
our_corner_time_min_1 = 2 * our_turn_time_each * n_laps / 60
corner_fuel_1 = (FuelModule.get_consumption(fuel_key, corner_krpm * 1000)
                 * n_rotors * our_corner_time_min_1)
total_fuel_1 = sum(
    FuelModule.get_consumption(fuel_key, rpm) * n_rotors * t
    for name, t, rpm in stages if name != 'Corner'
) + corner_fuel_1
pct_1 = 100 * corner_fuel_1 / total_fuel_1
print(f'  Turn time = arc/speed = {our_turn_time_each:.1f} s '
      f'(vs MATLAB 10 s)')
print(f'  Corner fuel fraction: {pct_1:.1f}%')

# Test 2: Our 20 kts speed with MATLAB geometry
print()
print('Test 2: Our 20 kts cruise, MATLAB geometry (19 laps, 10s turns)')
v_20kts = 20 * 0.5144  # m/s
cruise_loaded_time_2 = cruise_loaded_dist / v_20kts / 60
cruise_unloaded_time_2 = cruise_unloaded_dist / v_20kts / 60
corner_fuel_2 = (FuelModule.get_consumption(fuel_key, corner_krpm * 1000)
                 * n_rotors * corner_time_min)
total_fuel_2_nc = (
    FuelModule.get_consumption(fuel_key, climb_krpm * 1000)
    * n_rotors * climb_time_min
    + FuelModule.get_consumption(fuel_key, descent_krpm * 1000)
    * n_rotors * descend_time_min
    + FuelModule.get_consumption(fuel_key, cruise_loaded_krpm * 1000)
    * n_rotors * cruise_loaded_time_2
    + FuelModule.get_consumption(fuel_key, cruise_unloaded_krpm * 1000)
    * n_rotors * cruise_unloaded_time_2
    + FuelModule.get_consumption(fuel_key, reserve_krpm * 1000)
    * n_rotors * reserve_time
)
total_fuel_2 = total_fuel_2_nc + corner_fuel_2
pct_2 = 100 * corner_fuel_2 / total_fuel_2
stages_2_cruise = cruise_loaded_time_2 + cruise_unloaded_time_2
print(f'  Cruise time: {stages_2_cruise:.1f} min '
      f'(vs MATLAB {cruise_loaded_time_min + cruise_unloaded_time_min:.1f} min)')
print(f'  Corner fuel fraction: {pct_2:.1f}%')
print(f'  -> Slower cruise increases cruise fuel, diluting corner fraction')
