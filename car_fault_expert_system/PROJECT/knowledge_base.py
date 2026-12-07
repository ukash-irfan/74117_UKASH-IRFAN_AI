import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RULES_CSV = os.path.join(BASE_DIR, "data", "car_faults_dataset.csv")

SYMPTOM_LABELS = {
    "engine_not_cranking": "Engine does not crank / will not turn over",
    "cranks_but_no_start": "Engine cranks normally but fails to start",
    "dashboard_lights_dim": "Dashboard warning lights are very dim",
    "dashboard_lights_bright": "Dashboard warning lights are bright / normal",
    "clicking_sound_on_start": "Clicking sound heard when turning the ignition key",
    "no_clicking_sound": "No clicking sound heard when turning the ignition key",
    "fuel_gauge_empty": "Fuel gauge is empty or below reserve",
    "no_fuel_pump_hum": "No faint fuel pump hum heard when switching ignition ON",
    "spark_plug_wet_with_fuel": "Spark plug is wet with fuel but spark is weak or missing",
    "engine_overheating": "Engine is overheating / temperature gauge is high",
    "white_smoke_exhaust": "White smoke coming from the exhaust",
    "blue_grey_smoke_exhaust": "Blue or grey smoke coming from the exhaust",
    "black_smoke_exhaust": "Black smoke coming from the exhaust",
    "coolant_leak_visible": "Visible coolant leak under or around the vehicle",
    "radiator_fan_not_spinning": "Radiator cooling fan is not spinning",
    "squealing_noise_engine_bay": "High-pitched squealing noise from the engine bay",
    "noise_increases_with_rpm": "Noise pitch or frequency increases with engine RPM",
    "grinding_noise_braking": "Grinding noise when applying the brakes",
    "squeaking_noise_braking": "Squeaking noise when applying the brakes",
    "clunking_noise_over_bumps": "Clunking noise when driving over bumps or potholes",
    "vibration_steering_at_high_speed": "Steering wheel vibrates at highway / high speeds",
    "vibration_braking": "Steering wheel or brake pedal vibrates while braking",
    "battery_warning_light_on": "Battery warning light stays on while driving",
    "dim_headlights_while_driving": "Headlights dim or flicker while driving",
    "rough_idle": "Engine idles roughly or shakes at standstill",
    "engine_stalling_at_stop": "Engine stalls at traffic stops or idle",
    "poor_acceleration": "Poor acceleration or sluggish throttle response",
    "burning_oil_smell_cabin": "Burning oil smell inside the cabin",
    "sweet_smell_cabin": "Sweet coolant-like smell inside the cabin",
    "burning_rubber_smell": "Burning rubber smell around the vehicle",
    "car_pulls_to_one_side": "Vehicle pulls to one side on a straight road",
}

GOAL_OPTIONS = {
    "battery_dead_or_weak": "Is there a dead or weak battery issue?",
    "complete_charging_failure": "Is there a complete battery and charging system failure?",
    "starter_motor_fault": "Is there a starter motor, relay, or ignition switch fault?",
    "fuel_pump_failure": "Is there a fuel pump, fuse, or relay failure?",
    "ignition_spark_failure": "Is there an ignition coil, spark plug, or sensor fault?",
    "blown_head_gasket": "Is there a blown cylinder head gasket?",
    "cooling_system_leak": "Is there a cooling system leak?",
    "oil_leak_on_hot_parts": "Is engine oil leaking onto hot components?",
    "engine_burning_oil": "Is the engine burning oil?",
    "rich_fuel_mixture": "Is there a rich air-fuel mixture issue?",
    "worn_serpentine_belt": "Is there a worn or loose serpentine belt?",
    "belt_slippage_or_seized_pulley": "Is there belt slippage or a seized pulley?",
    "worn_brake_pads": "Are the brake pads severely worn?",
    "suspension_component_wear": "Is there suspension or steering linkage wear?",
    "wheel_balance_alignment_issue": "Is there a wheel balancing or alignment issue?",
    "warped_brake_rotors": "Are the brake rotors warped?",
    "alternator_charging_fault": "Is there an alternator or charging system fault?",
    "air_or_fuel_delivery_issue": "Is there an idle or air-fuel delivery issue?",
}

INITIAL_RULES = [
    {
        "id": "R01",
        "if": ["engine_not_cranking", "dashboard_lights_dim"],
        "then_fact": "battery_dead_or_weak",
        "fault": "Dead or Weak 12V Battery",
        "solution": "Test battery voltage (should be ~12.6V), clean corroded terminals, jump-start, or replace the battery.",
    },
    {
        "id": "R02",
        "if": ["engine_not_cranking", "clicking_sound_on_start"],
        "then_fact": "battery_dead_or_weak",
        "fault": "Low Battery Cranking Amperage",
        "solution": "Check battery load capacity and tighten loose battery terminal clamps.",
    },
    {
        "id": "R03",
        "if": ["battery_warning_light_on", "dim_headlights_while_driving"],
        "then_fact": "alternator_charging_fault",
        "fault": "Alternator Charging System Fault",
        "solution": "Measure charging voltage with engine running (should be 13.8V–14.4V); inspect alternator belt and regulator.",
    },
    {
        "id": "R04",
        "if": ["battery_dead_or_weak", "alternator_charging_fault"],
        "then_fact": "complete_charging_failure",
        "fault": "Complete Battery & Charging System Failure",
        "solution": "Replace or rebuild the failing alternator and recharge or replace the drained battery.",
    },
    {
        "id": "R05",
        "if": ["engine_not_cranking", "dashboard_lights_bright", "no_clicking_sound"],
        "then_fact": "starter_motor_fault",
        "fault": "Starter Motor, Relay, or Ignition Switch Fault",
        "solution": "Inspect starter relay, fuses, neutral safety switch, and starter solenoid wiring.",
    },
    {
        "id": "R06",
        "if": ["cranks_but_no_start", "no_fuel_pump_hum"],
        "then_fact": "fuel_pump_failure",
        "fault": "Fuel Pump, Fuse, or Relay Failure",
        "solution": "Check fuel pump fuse and relay first; test fuel rail pressure and replace fuel pump if silent.",
    },
    {
        "id": "R07",
        "if": ["cranks_but_no_start", "fuel_gauge_empty"],
        "then_fact": "out_of_fuel",
        "fault": "Empty Fuel Tank / Fuel Starvation",
        "solution": "Refuel the tank and prime the ignition key ON/OFF twice before cranking.",
    },
    {
        "id": "R08",
        "if": ["cranks_but_no_start", "spark_plug_wet_with_fuel"],
        "then_fact": "ignition_spark_failure",
        "fault": "Ignition Coil, Spark Plug, or Crank Sensor Fault",
        "solution": "Check spark plugs, ignition coils, and crankshaft position sensor signal.",
    },
    {
        "id": "R09",
        "if": ["engine_overheating", "white_smoke_exhaust"],
        "then_fact": "blown_head_gasket",
        "fault": "Blown Cylinder Head Gasket",
        "solution": "Do not drive further; perform a block combustion leak test and inspect coolant/oil mixing.",
    },
    {
        "id": "R10",
        "if": ["engine_overheating", "coolant_leak_visible"],
        "then_fact": "cooling_system_leak",
        "fault": "Radiator, Hose, or Water Pump Coolant Leak",
        "solution": "Pressure-test the cooling system when cool and replace leaking hoses, radiator, or water pump.",
    },
    {
        "id": "R11",
        "if": ["engine_overheating", "radiator_fan_not_spinning"],
        "then_fact": "cooling_fan_failure",
        "fault": "Radiator Cooling Fan or Thermostat Fault",
        "solution": "Check fan fuse, relay, temperature sensor, and thermostat opening.",
    },
    {
        "id": "R12",
        "if": ["sweet_smell_cabin", "coolant_leak_visible"],
        "then_fact": "cooling_system_leak",
        "fault": "Heater Core or Engine Bay Coolant Leak",
        "solution": "Inspect heater core hoses and cabin floor dampness; top up with manufacturer-approved coolant.",
    },
    {
        "id": "R13",
        "if": ["blue_grey_smoke_exhaust", "burning_oil_smell_cabin"],
        "then_fact": "engine_burning_oil",
        "fault": "Internal Engine Oil Burning (Piston Rings / Valve Seals)",
        "solution": "Check engine oil level, PCV valve operation, and perform a cylinder compression test.",
    },
    {
        "id": "R14",
        "if": ["burning_oil_smell_cabin"],
        "then_fact": "oil_leak_on_hot_parts",
        "fault": "Valve Cover Gasket Oil Leak onto Exhaust",
        "solution": "Inspect valve cover gasket and oil filter housing for seepage dripping onto exhaust manifolds.",
    },
    {
        "id": "R15",
        "if": ["black_smoke_exhaust", "poor_acceleration"],
        "then_fact": "rich_fuel_mixture",
        "fault": "Rich Air-Fuel Mixture (Clogged Air Filter / Faulty MAF or O2 Sensor)",
        "solution": "Inspect air filter, clean MAF sensor, and scan oxygen sensor and fuel trim readings.",
    },
    {
        "id": "R16",
        "if": ["squealing_noise_engine_bay", "noise_increases_with_rpm"],
        "then_fact": "worn_serpentine_belt",
        "fault": "Worn or Loose Serpentine Drive Belt",
        "solution": "Inspect serpentine belt for glazing or cracks and check automatic belt tensioner.",
    },
    {
        "id": "R17",
        "if": ["worn_serpentine_belt", "burning_rubber_smell"],
        "then_fact": "belt_slippage_or_seized_pulley",
        "fault": "Severe Belt Slippage or Seized Accessory Pulley",
        "solution": "Turn off engine immediately and spin idler, tensioner, and AC pulleys by hand to find seized bearings.",
    },
    {
        "id": "R18",
        "if": ["grinding_noise_braking"],
        "then_fact": "worn_brake_pads",
        "fault": "Critically Worn Brake Pads (Metal-on-Metal)",
        "solution": "Stop driving immediately and replace brake pads and inspect brake rotors for scoring.",
    },
    {
        "id": "R19",
        "if": ["squeaking_noise_braking"],
        "then_fact": "worn_brake_pads",
        "fault": "Brake Pad Wear Indicator Triggered",
        "solution": "Inspect remaining brake pad thickness and service caliper slide pins.",
    },
    {
        "id": "R20",
        "if": ["vibration_braking"],
        "then_fact": "warped_brake_rotors",
        "fault": "Warped or Uneven Front Brake Rotors",
        "solution": "Measure rotor runout and resurface or replace front brake rotors with new pads.",
    },
    {
        "id": "R21",
        "if": ["clunking_noise_over_bumps"],
        "then_fact": "suspension_component_wear",
        "fault": "Worn Ball Joint, Control Arm Bushing, or Sway Bar Link",
        "solution": "Lift front end safely and check ball joints, tie rods, and sway bar end links for play.",
    },
    {
        "id": "R22",
        "if": ["vibration_steering_at_high_speed", "car_pulls_to_one_side"],
        "then_fact": "wheel_balance_alignment_issue",
        "fault": "Wheel Imbalance & Front-End Alignment Out of Spec",
        "solution": "Check tire pressures, balance all four wheels, and perform a four-wheel alignment.",
    },
    {
        "id": "R23",
        "if": ["rough_idle", "engine_stalling_at_stop", "poor_acceleration"],
        "then_fact": "air_or_fuel_delivery_issue",
        "fault": "Dirty Throttle Body, Vacuum Leak, or Clogged Fuel Injector",
        "solution": "Clean throttle body, check intake vacuum hoses for cracks, and test fuel injectors.",
    },
]

SAMPLE_SCENARIOS = {
    "Battery & Charging Failure": [
        "engine_not_cranking",
        "dashboard_lights_dim",
        "battery_warning_light_on",
        "dim_headlights_while_driving",
    ],
    "Cranks But No Fuel": [
        "cranks_but_no_start",
        "no_fuel_pump_hum",
    ],
    "Overheating & Head Gasket": [
        "engine_overheating",
        "white_smoke_exhaust",
    ],
    "Critical Brake Grinding": [
        "grinding_noise_braking",
        "vibration_braking",
    ],
    "Belt & Pulley Burning": [
        "squealing_noise_engine_bay",
        "noise_increases_with_rpm",
        "burning_rubber_smell",
    ],
    "Rough Idle & Stalling": [
        "rough_idle",
        "engine_stalling_at_stop",
        "poor_acceleration",
    ],
}


def load_rules(csv_path: str = DEFAULT_RULES_CSV):
    if not os.path.exists(csv_path):
        return [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]

    rules = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = (row.get("rule_id") or "").strip()
            conds = [c.strip() for c in (row.get("if_symptoms") or "").split("|") if c.strip()]
            then_fact = (row.get("then_fact") or "").strip()
            if not rid or not conds or not then_fact:
                continue
            item = {"id": rid, "if": conds, "then_fact": then_fact}
            if (row.get("fault_title") or "").strip():
                item["fault"] = row["fault_title"].strip()
            if (row.get("repair_solution") or "").strip():
                item["solution"] = row["repair_solution"].strip()
            rules.append(item)

    return rules if rules else [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
