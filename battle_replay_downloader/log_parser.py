# log_parser.py
#
# Description:
# This module provides functions to parse raw Pokémon Showdown replay logs.
# It reconstructs the full game state at each player decision point (move/switch/tera),
# including teams, items, abilities, moves, HP, statuses, hazards, weather, boosts, etc.
# At each decision, it snapshots the state and records the action, outputting a list of (state, action) pairs.

import re
from collections import defaultdict, deque
import copy
from typing import List, Dict, Any

class ParsedPokemonState:
    def __init__(self, species: str):
        self.species = species
        self.moves = set()
        self.item = None
        self.ability = None
        self.tera_type = None
        self.hp = None
        self.max_hp = None
        self.status = None
        self.boosts = {}
        self.side = None
        self.active = False

    def to_dict(self):
        return {
            'species': self.species,
            'moves': sorted(list(self.moves)),
            'item': self.item,
            'ability': self.ability,
            'tera_type': self.tera_type,
            'hp': self.hp,
            'max_hp': self.max_hp,
            'status': self.status,
            'boosts': dict(self.boosts),
            'side': self.side,
            'active': self.active
        }

class ParsedBattleState:
    def __init__(self, player_name: str, team: Dict[str, ParsedPokemonState], bench: set, active: str, side_conditions: set, hazards: set, boosts: dict):
        self.player_name = player_name
        self.team = {k: v for k, v in team.items()}
        self.bench = set(bench)
        self.active = active
        self.side_conditions = set(side_conditions)
        self.hazards = set(hazards)
        self.boosts = copy.deepcopy(boosts)

    def to_dict(self):
        return {
            'player_name': self.player_name,
            'team': {k: v.to_dict() for k, v in self.team.items()},
            'bench': list(self.bench),
            'active': self.active,
            'side_conditions': list(self.side_conditions),
            'hazards': list(self.hazards),
            'boosts': copy.deepcopy(self.boosts)
        }

class FullParsedState:
    def __init__(self, p1_state: ParsedBattleState, p2_state: ParsedBattleState, field_state: dict):
        self.p1_state = p1_state
        self.p2_state = p2_state
        self.field_state = copy.deepcopy(field_state)

    def to_dict(self):
        return {
            'p1_state': self.p1_state.to_dict(),
            'p2_state': self.p2_state.to_dict(),
            'field_state': copy.deepcopy(self.field_state)
        }

def parse_pokemon_species(species_str):
    """
    Cleans up the Pokémon species name, removing gender and other suffixes.
    Example: "Samurott-Hisui, M" -> "Samurott-Hisui"
             "Zamazenta-*" -> "Zamazenta"
    """
    species = species_str.split(',')[0]
    if species.endswith('-*'):
        species = species[:-2]
    return species

def sanitize_name(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())

def parse_replay_to_perspective_datasets(log: str):
    """
    Parses a Pokémon Showdown replay log and outputs three datasets:
    - p1_perspective: (state, action) pairs as seen by player 1
    - p2_perspective: (state, action) pairs as seen by player 2
    - observer_perspective: (state, action) pairs as seen by an observer (all info revealed so far)
    """
    lines = log.split('\n')
    # --- Initial Team Info ---
    team_preview = {'p1': {}, 'p2': {}}
    player_names = {'p1': '', 'p2': ''}
    for line in lines:
        parts = line.strip().split('|')
        if len(parts) < 2:
            continue
        msg_type = parts[1]
        if msg_type == 'player':
            player_id, player_name = parts[2], parts[3]
            if player_id in player_names:
                player_names[player_id] = player_name
        elif msg_type == 'poke':
            player_id, species = parts[2], parse_pokemon_species(parts[3])
            if player_id in team_preview:
                team_preview[player_id][species] = ParsedPokemonState(species)

    # --- State for Each Perspective ---
    # For each player, their own team is fully known, opponent's team is only revealed as log progresses
    # Observer sees all info revealed to either player
    p1_team = copy.deepcopy(team_preview['p1'])
    p2_team = copy.deepcopy(team_preview['p2'])
    p1_known_opp_team = {k: ParsedPokemonState(k) for k in team_preview['p2']}
    p2_known_opp_team = {k: ParsedPokemonState(k) for k in team_preview['p1']}
    observer_known_p1_team = copy.deepcopy(p1_team)
    observer_known_p2_team = copy.deepcopy(p2_team)

    # Bench and active
    p1_bench = set(p1_team.keys())
    p2_bench = set(p2_team.keys())
    p1_active = None
    p2_active = None
    p1_side_conditions = set()
    p2_side_conditions = set()
    p1_hazards = set()
    p2_hazards = set()
    p1_boosts = defaultdict(lambda: {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0})
    p2_boosts = defaultdict(lambda: {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0})
    observer_boosts = defaultdict(lambda: {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0})
    # Field state
    field_state = {"weather": None, "weather_turns": 0, "terrain": None, "turn": 0}

    # --- Output Datasets ---
    p1_dataset = []
    p2_dataset = []
    observer_dataset = []

    # --- Decision Point Tracking ---
    def capture_decision_point(player_id, action, move_or_species=None, tera_type=None):
        """Captures a decision point for the specified player"""
        if player_id == 'p1':
            # Create deep copies of team states with proper active marking
            p1_team_copy = {}
            for name, pokemon in p1_team.items():
                pokemon_copy = copy.deepcopy(pokemon)
                pokemon_copy.active = (name == p1_active)
                p1_team_copy[name] = pokemon_copy
            
            p2_opp_copy = {}
            for name, pokemon in p2_known_opp_team.items():
                pokemon_copy = copy.deepcopy(pokemon)
                pokemon_copy.active = (name == p2_active)
                p2_opp_copy[name] = pokemon_copy
                
            state = FullParsedState(
                ParsedBattleState(player_names['p1'], p1_team_copy, p1_bench.copy(), p1_active, p1_side_conditions.copy(), p1_hazards.copy(), copy.deepcopy(dict(p1_boosts))),
                ParsedBattleState(player_names['p2'], p2_opp_copy, p2_bench.copy(), p2_active, p2_side_conditions.copy(), p2_hazards.copy(), copy.deepcopy(dict(p2_boosts))),
                copy.deepcopy(field_state)
            )
            action_data = {"type": action}
            if move_or_species:
                if action == "move":
                    action_data["move"] = move_or_species
                elif action == "switch":
                    action_data["species"] = move_or_species
                elif action == "tera":
                    action_data["species"] = move_or_species
                    action_data["tera_type"] = tera_type
            p1_dataset.append((state, action_data))
        elif player_id == 'p2':
            # Create deep copies of team states with proper active marking
            p2_team_copy = {}
            for name, pokemon in p2_team.items():
                pokemon_copy = copy.deepcopy(pokemon)
                pokemon_copy.active = (name == p2_active)
                p2_team_copy[name] = pokemon_copy
            
            p1_opp_copy = {}
            for name, pokemon in p1_known_opp_team.items():
                pokemon_copy = copy.deepcopy(pokemon)
                pokemon_copy.active = (name == p1_active)
                p1_opp_copy[name] = pokemon_copy
                
            state = FullParsedState(
                ParsedBattleState(player_names['p2'], p2_team_copy, p2_bench.copy(), p2_active, p2_side_conditions.copy(), p2_hazards.copy(), copy.deepcopy(dict(p2_boosts))),
                ParsedBattleState(player_names['p1'], p1_opp_copy, p1_bench.copy(), p1_active, p1_side_conditions.copy(), p1_hazards.copy(), copy.deepcopy(dict(p1_boosts))),
                copy.deepcopy(field_state)
            )
            action_data = {"type": action}
            if move_or_species:
                if action == "move":
                    action_data["move"] = move_or_species
                elif action == "switch":
                    action_data["species"] = move_or_species
                elif action == "tera":
                    action_data["species"] = move_or_species
                    action_data["tera_type"] = tera_type
            p2_dataset.append((state, action_data))
        
        # Observer always sees both players' decisions
        obs_p1_copy = {}
        for name, pokemon in observer_known_p1_team.items():
            pokemon_copy = copy.deepcopy(pokemon)
            pokemon_copy.active = (name == p1_active)
            obs_p1_copy[name] = pokemon_copy
            
        obs_p2_copy = {}
        for name, pokemon in observer_known_p2_team.items():
            pokemon_copy = copy.deepcopy(pokemon)
            pokemon_copy.active = (name == p2_active)
            obs_p2_copy[name] = pokemon_copy
            
        observer_state = FullParsedState(
            ParsedBattleState(player_names['p1'], obs_p1_copy, p1_bench.copy(), p1_active, p1_side_conditions.copy(), p1_hazards.copy(), copy.deepcopy(dict(observer_boosts))),
            ParsedBattleState(player_names['p2'], obs_p2_copy, p2_bench.copy(), p2_active, p2_side_conditions.copy(), p2_hazards.copy(), copy.deepcopy(dict(observer_boosts))),
            copy.deepcopy(field_state)
        )
        action_data = {"type": action}
        if move_or_species:
            if action == "move":
                action_data["move"] = move_or_species
            elif action == "switch":
                action_data["species"] = move_or_species
            elif action == "tera":
                action_data["species"] = move_or_species
                action_data["tera_type"] = tera_type
        observer_dataset.append((observer_state, action_data))

    # --- Main Parsing Loop ---
    for line in lines:
        parts = line.strip().split('|')
        if len(parts) < 2:
            continue
        msg_type = parts[1]

        # --- Switch (active change) ---
        if msg_type == 'switch':
            player_slot = parts[2].split(':')[0]
            species = parse_pokemon_species(parts[3])
            hp_status = parts[4] if len(parts) > 4 else None
            player_id = player_slot[:2]
            
            # Capture decision point BEFORE making the switch (only if not initial switch)
            if (player_id == 'p1' and p1_active is not None) or (player_id == 'p2' and p2_active is not None):
                capture_decision_point(player_id, "switch", species)
            
            if player_id == 'p1':
                # Set all p1 team to inactive first
                for pokemon in p1_team.values():
                    pokemon.active = False
                # Set the switching-in pokemon as active
                p1_active = species
                if species in p1_bench:
                    p1_bench.remove(species)
                p1_team[species].active = True
                if hp_status:
                    if '/' in hp_status:
                        hp, max_hp = hp_status.split('/')[0:2]
                        if ' ' in max_hp:
                            max_hp, status = max_hp.split(' ', 1)
                            p1_team[species].status = status
                        # Handle cases like "0 fnt" for HP
                        hp_parts = hp.split()
                        hp_val = int(hp_parts[0])
                        if len(hp_parts) > 1:
                            p1_team[species].status = hp_parts[1]
                        p1_team[species].hp = hp_val
                        p1_team[species].max_hp = int(max_hp.split()[0])
                    else:
                        # Handle cases like "0 fnt" 
                        hp_parts = hp_status.split()
                        hp_val = int(hp_parts[0])
                        if len(hp_parts) > 1:
                            p1_team[species].status = hp_parts[1]
                        p1_team[species].hp = hp_val
            elif player_id == 'p2':
                # Set all p2 team to inactive first
                for pokemon in p2_team.values():
                    pokemon.active = False
                # Set the switching-in pokemon as active
                p2_active = species
                if species in p2_bench:
                    p2_bench.remove(species)
                p2_team[species].active = True
                if hp_status:
                    if '/' in hp_status:
                        hp, max_hp = hp_status.split('/')[0:2]
                        if ' ' in max_hp:
                            max_hp, status = max_hp.split(' ', 1)
                            p2_team[species].status = status
                        # Handle cases like "0 fnt" for HP
                        hp_parts = hp.split()
                        hp_val = int(hp_parts[0])
                        if len(hp_parts) > 1:
                            p2_team[species].status = hp_parts[1]
                        p2_team[species].hp = hp_val
                        p2_team[species].max_hp = int(max_hp.split()[0])
                    else:
                        # Handle cases like "0 fnt"
                        hp_parts = hp_status.split()
                        hp_val = int(hp_parts[0])
                        if len(hp_parts) > 1:
                            p2_team[species].status = hp_parts[1]
                        p2_team[species].hp = hp_val
            # Update observer
            if player_id == 'p1':
                observer_known_p1_team[species].active = True
            elif player_id == 'p2':
                observer_known_p2_team[species].active = True

        # --- Move (reveal move to opponents, capture decision point) ---
        elif msg_type == 'move':
            player_slot = parts[2].split(':')[0]
            move = parts[3]
            player_id = player_slot[:2]
            
            # Capture decision point BEFORE updating revealed info
            capture_decision_point(player_id, "move", move)
            
            # Then update revealed move info
            if player_id == 'p1' and p1_active:
                p1_team[p1_active].moves.add(move)
                # p2 only sees this move if it is revealed
                p2_known_opp_team[p1_active].moves.add(move)
                observer_known_p1_team[p1_active].moves.add(move)
            elif player_id == 'p2' and p2_active:
                p2_team[p2_active].moves.add(move)
                p1_known_opp_team[p2_active].moves.add(move)
                observer_known_p2_team[p2_active].moves.add(move)



        # --- Tera ---
        elif msg_type == 'terastallize':
            player_slot = parts[2].split(':')[0]
            tera_type = parts[3]
            player_id = player_slot[:2]
            
            # Capture decision point
            current_active = p1_active if player_id == 'p1' else p2_active
            capture_decision_point(player_id, "tera", current_active, tera_type)
            
            # Update tera type info
            if player_id == 'p1' and p1_active:
                p1_team[p1_active].tera_type = tera_type
                p2_known_opp_team[p1_active].tera_type = tera_type
                observer_known_p1_team[p1_active].tera_type = tera_type
            elif player_id == 'p2' and p2_active:
                p2_team[p2_active].tera_type = tera_type
                p1_known_opp_team[p2_active].tera_type = tera_type
                observer_known_p2_team[p2_active].tera_type = tera_type

        # --- Item ---
        elif msg_type == '-item' or msg_type == '-enditem':
            player_slot = parts[2].split(':')[0]
            item = parts[3]
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_team[p1_active].item = item
                p2_known_opp_team[p1_active].item = item
                observer_known_p1_team[p1_active].item = item
            elif player_id == 'p2' and p2_active:
                p2_team[p2_active].item = item
                p1_known_opp_team[p2_active].item = item
                observer_known_p2_team[p2_active].item = item

        # --- Ability ---
        elif msg_type == '-ability':
            player_slot = parts[2].split(':')[0]
            ability = parts[3]
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_team[p1_active].ability = ability
                p2_known_opp_team[p1_active].ability = ability
                observer_known_p1_team[p1_active].ability = ability
            elif player_id == 'p2' and p2_active:
                p2_team[p2_active].ability = ability
                p1_known_opp_team[p2_active].ability = ability
                observer_known_p2_team[p2_active].ability = ability

        # --- Status ---
        elif msg_type == '-status':
            player_slot = parts[2].split(':')[0]
            status = parts[3]
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_team[p1_active].status = status
                p2_known_opp_team[p1_active].status = status
                observer_known_p1_team[p1_active].status = status
            elif player_id == 'p2' and p2_active:
                p2_team[p2_active].status = status
                p1_known_opp_team[p2_active].status = status
                observer_known_p2_team[p2_active].status = status

        # --- Damage/Heal ---
        elif msg_type == '-damage' or msg_type == '-heal':
            player_slot = parts[2].split(':')[0]
            hp_status = parts[3]
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                if '/' in hp_status:
                    hp, max_hp = hp_status.split('/')[0:2]
                    if ' ' in max_hp:
                        max_hp, status = max_hp.split(' ', 1)
                        p1_team[p1_active].status = status
                    # Handle cases like "0 fnt" for HP
                    hp_parts = hp.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        p1_team[p1_active].status = hp_parts[1]
                    p1_team[p1_active].hp = hp_val
                    p1_team[p1_active].max_hp = int(max_hp.split()[0])
                else:
                    # Handle cases like "0 fnt"
                    hp_parts = hp_status.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        p1_team[p1_active].status = hp_parts[1]
                    p1_team[p1_active].hp = hp_val
            elif player_id == 'p2' and p2_active:
                if '/' in hp_status:
                    hp, max_hp = hp_status.split('/')[0:2]
                    if ' ' in max_hp:
                        max_hp, status = max_hp.split(' ', 1)
                        p2_team[p2_active].status = status
                    # Handle cases like "0 fnt" for HP
                    hp_parts = hp.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        p2_team[p2_active].status = hp_parts[1]
                    p2_team[p2_active].hp = hp_val
                    p2_team[p2_active].max_hp = int(max_hp.split()[0])
                else:
                    # Handle cases like "0 fnt"
                    hp_parts = hp_status.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        p2_team[p2_active].status = hp_parts[1]
                    p2_team[p2_active].hp = hp_val

        # --- Hazards/Side Conditions ---
        elif msg_type == '-sidestart':
            player_id = parts[2].split(':')[0]
            condition = parts[3]
            if player_id == 'p1':
                p1_side_conditions.add(condition)
            elif player_id == 'p2':
                p2_side_conditions.add(condition)
        elif msg_type == '-sideend':
            player_id = parts[2].split(':')[0]
            condition = parts[3]
            if player_id == 'p1' and condition in p1_side_conditions:
                p1_side_conditions.remove(condition)
            elif player_id == 'p2' and condition in p2_side_conditions:
                p2_side_conditions.remove(condition)
        elif msg_type == '-fieldstart':
            field_state["weather"] = parts[2]
            field_state["weather_turns"] = 1
        elif msg_type == '-fieldend':
            field_state["weather"] = None
            field_state["weather_turns"] = 0
        elif msg_type == '-weather':
            field_state["weather"] = parts[2]
            field_state["weather_turns"] = 1
        elif msg_type == '-terrainstart':
            field_state["terrain"] = parts[2]
        elif msg_type == '-terrainend':
            field_state["terrain"] = None

        # --- Boosts ---
        elif msg_type == '-boost':
            player_slot = parts[2].split(':')[0]
            stat = parts[3]
            amount = int(parts[4]) if len(parts) > 4 else 1
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_boosts[p1_active][stat] += amount
            elif player_id == 'p2' and p2_active:
                p2_boosts[p2_active][stat] += amount
            observer_boosts[p1_active if player_id == 'p1' else p2_active][stat] += amount
        elif msg_type == '-unboost':
            player_slot = parts[2].split(':')[0]
            stat = parts[3]
            amount = int(parts[4]) if len(parts) > 4 else 1
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_boosts[p1_active][stat] -= amount
            elif player_id == 'p2' and p2_active:
                p2_boosts[p2_active][stat] -= amount
            observer_boosts[p1_active if player_id == 'p1' else p2_active][stat] -= amount
        elif msg_type == '-setboost':
            player_slot = parts[2].split(':')[0]
            stat = parts[3]
            amount = int(parts[4]) if len(parts) > 4 else 0
            player_id = player_slot[:2]
            if player_id == 'p1' and p1_active:
                p1_boosts[p1_active][stat] = amount
            elif player_id == 'p2' and p2_active:
                p2_boosts[p2_active][stat] = amount
            observer_boosts[p1_active if player_id == 'p1' else p2_active][stat] = amount

        # --- Turn ---
        elif msg_type == 'turn':
            field_state["turn"] = int(parts[2])

    return {
        'p1_perspective': p1_dataset,
        'p2_perspective': p2_dataset,
        'observer_perspective': observer_dataset
    } 