import subprocess
import json
import os # To construct path to script

def run_smogon_calc(gen, attacker_info, defender_info, move_info, field_info=None):
    """
    Runs the smogon damage calculator via a Node.js subprocess.

    Args:
        gen (int): The generation number.
        attacker_info (dict): Attacker details matching JS structure.
        defender_info (dict): Defender details matching JS structure.
        move_info (dict): Move details matching JS structure.
        field_info (dict, optional): Field details matching JS structure.

    Returns:
        list or None: A list of damage rolls, or None if calculation failed.
    """
    # --- Prepare Input Data ---
    # You'll need functions here to convert poke-env objects/data
    # into the dictionary formats expected by the JS script
    # (matching the `input.attacker`, `input.defender` structure above)
    # Example placeholder structure:
    calc_input = {
        "gen": gen,
        "attacker": attacker_info, # e.g., {"species": "Gengar", "item": "Choice Specs", ...}
        "defender": defender_info, # e.g., {"species": "Chansey", "item": "Eviolite", ...}
        "move": move_info,         # e.g., {"name": "Focus Blast", "crit": False}
        "field": field_info        # e.g., {"defenderSide": {"isLightScreen": True}} or None
    }
    input_json = json.dumps(calc_input)

    # --- Run the Subprocess ---
    script_dir = os.path.dirname(__file__) # Or specify absolute path
    script_path = os.path.join(script_dir, 'js_calculator', 'calculate_damage.js') # Adjust path as needed
    node_path = 'node' # Assumes node is in PATH

    try:
        process = subprocess.run(
            [node_path, script_path],
            input=input_json,
            capture_output=True,
            text=True,
            check=True, # Raise an exception if Node.js script exits with non-zero code
            encoding='utf-8'
        )
        output_json = process.stdout
        result = json.loads(output_json)
        return result.get("damage") # Extract the damage array

    except subprocess.CalledProcessError as e:
        print(f"Error running damage calculator script:")
        print(f"Stderr: {e.stderr}")
        return None
    except json.JSONDecodeError:
        print(f"Error decoding JSON output from calculator script:")
        print(f"Stdout: {process.stdout}")
        return None
    except FileNotFoundError:
        print(f"Error: '{node_path}' or '{script_path}' not found.")
        print("Ensure Node.js is installed and in PATH, and the script path is correct.")
        return None

    # --- Example Usage (replace with actual data from poke-env) ---
    gen = 9 # Example: Generation 9

    # You would need functions to extract this info from poke-env objects
    attacker_data = {
        "species": "Flutter Mane",
        "item": "Choice Specs",
        "nature": "Timid",
        "evs": {"spa": 252, "spe": 252, "spd": 4},
        "ivs": {"spa": 31, "spe": 31, "spd": 31, "hp": 31, "atk": 31, "def": 31}, # Assuming max IVs for simplicity
        "boosts": {"spa": 0}, # No boosts currently active
        "status": "", # No status condition
        "level": 100 # Assuming level 100
        # Add other relevant fields like ability if necessary for the calc, e.g., "ability": "Protosynthesis"
    }
    defender_data = {
        "species": "Clodsire",
        "item": "Leftovers",
        "nature": "Careful",
        "evs": {"hp": 252, "spd": 252, "def": 4},
        "ivs": {"hp": 31, "spd": 31, "def": 31, "spa": 31, "spe": 31, "atk": 31}, # Assuming max IVs
        "boosts": {}, # No boosts
        "status": "", # No status
        "level": 100
        # Add other relevant fields like ability if necessary, e.g., "ability": "Water Absorb"
    }
    move_data = {
        "name": "Moonblast",
        "crit": False # Not a forced critical hit
        # Add other relevant move overrides if needed (e.g., power changes)
    }
    # Optional: Example field data
    field_data = {
        "isGravity": False,
        "weather": None, # e.g., "Sun", "Rain"
        "terrain": None, # e.g., "Electric", "Grassy"
        "attackerSide": { # Conditions affecting the attacker's side
             "isTailwind": False,
             "isHelpingHand": False
             # ... etc
        },
        "defenderSide": { # Conditions affecting the defender's side
            "isLightScreen": False,
            "isReflect": False,
            "spikes": 0
            # ... etc
        }
    }

    # Call the function with the prepared data
    damage_rolls = run_smogon_calc(gen, attacker_data, defender_data, move_data, field_data) # Pass field_data=None if not needed

    # Process the result
    if damage_rolls:
        print(f"Damage Rolls: {damage_rolls}")
        min_damage = min(damage_rolls)
        max_damage = max(damage_rolls)
        # The official calc often uses percentage calculations as well,
        # which you'd need the defender's max HP for.
        # defender_max_hp = calculate_hp(...) # You'd need a function for this based on species, level, IVs, EVs
        # print(f"Damage Range: {min_damage}-{max_damage} ({min_damage/defender_max_hp*100:.1f}% - {max_damage/defender_max_hp*100:.1f}%)")
        print(f"Damage Range (raw): {min_damage}-{max_damage}")

    else:
        print("Damage calculation failed.")
