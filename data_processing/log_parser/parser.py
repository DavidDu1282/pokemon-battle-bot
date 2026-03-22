# parser.py
#
# Description:
# This module provides functions to parse raw Pokémon Showdown replay logs.
# It reconstructs the full game state at each player decision point (move/switch/tera),
# including teams, items, abilities, moves, HP, statuses, hazards, weather, boosts, etc.
# At each decision, it snapshots the state and records the action, outputting a list of (state, action) pairs.

import re
from collections import defaultdict, deque
import copy
import random
from typing import List, Dict, Any

from pokemon_ai.utils.utils import get_move_pp
import logging

logger = logging.getLogger(__name__)

class ParsedPokemonState:
    def __init__(self, species: str):
        self.species = species
        self.moves = set()
        self.pp = {} # New: To track PP of each move
        self.item = None
        self.ability = None
        self.tera_type = None
        self.hp = 100
        self.max_hp = 100
        self.status = None
        self.boosts = {}
        self.side = None
        self.active = False

    def to_dict(self):
        # The list of moves is padded and shuffled by the feature extractor,
        # so we can return the raw set here.
        return {
            'pokemon_form': self.species, # Changed 'species' to 'pokemon_form' for consistency
            'moves': list(self.moves), # Return as a list of known moves
            'pp': dict(self.pp),
            'item': self.item,
            'ability': self.ability,
            'tera_type': self.tera_type,
            'hp': self.hp,
            'max_hp': self.max_hp,
            'status': self.status,
            'boosts': dict(self.boosts),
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
        """
        Converts the battle state to a dictionary structured similarly to
        how the feature extractor processes poke-env Battle objects.
        """
        # Create a single 'team' dictionary, marking the active Pokemon.
        team_as_dicts = {}
        for species, pokemon_state in self.team.items():
            pokemon_state.active = (species == self.active)
            team_as_dicts[species] = pokemon_state.to_dict()

        # Combine side conditions and hazards into a single dictionary,
        # which is closer to what the feature extractor expects.
        # Note: The current parser doesn't track layers/turns, so value is always 1.
        side_conditions_dict = {condition: 1 for condition in self.side_conditions}
        side_conditions_dict.update({hazard: 1 for hazard in self.hazards})

        return {
            'player_name': self.player_name,
            'team': team_as_dicts,
            'side_conditions': list(self.side_conditions),
            'hazards': list(self.hazards),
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

    p1_just_terastallized = False
    p2_just_terastallized = False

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
        """Capture the current state and action for a player's decision point."""
        # For the first decision (lead selection), neither player should know the opponent's active Pokemon
        is_lead_selection = field_state['turn'] == 0

        # Create deep copies of the teams to avoid modifying the original state
        p1_team_copy = copy.deepcopy(p1_team)
        p2_team_copy = copy.deepcopy(p2_team)
        p1_opp_copy = copy.deepcopy(p1_known_opp_team)
        p2_opp_copy = copy.deepcopy(p2_known_opp_team)

        # For P1's perspective
        if player_id == 'p1':
            # P1's perspective: knows own team, learns opponent's team over time
            state = FullParsedState(
                ParsedBattleState(player_names['p1'], p1_team_copy, p1_bench.copy(), 
                                p1_active, p1_side_conditions.copy(), 
                                p1_hazards.copy(), copy.deepcopy(dict(p1_boosts))),
                ParsedBattleState(player_names['p2'], p1_opp_copy, p2_bench.copy(), 
                                None if is_lead_selection else p2_active, 
                                p2_side_conditions.copy(), p2_hazards.copy(), 
                                copy.deepcopy(dict(p2_boosts))),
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
            # P2's perspective: knows own team, learns opponent's team over time
            state = FullParsedState(
                ParsedBattleState(player_names['p1'], p2_opp_copy, p1_bench.copy(), 
                                None if is_lead_selection else p1_active, 
                                p1_side_conditions.copy(), p1_hazards.copy(), 
                                copy.deepcopy(dict(p1_boosts))),
                ParsedBattleState(player_names['p2'], p2_team_copy, p2_bench.copy(), 
                                p2_active, p2_side_conditions.copy(), 
                                p2_hazards.copy(), copy.deepcopy(dict(p2_boosts))),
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

        # --- Switch ---
        if msg_type == 'switch' or msg_type == 'drag':
            player_slot = parts[2].split(':')[0]
            pokemon_info = parts[3]
            hp_status = parts[4] if len(parts) > 4 else None
            species = parse_pokemon_species(pokemon_info.split(',')[0])
            player_id = player_slot[:2]
            
            if player_id == 'p1':
                # If this is a switch (not initial), capture decision point
                if msg_type == 'switch':
                    if p1_dataset and p1_dataset[-1][1]["type"] == "choose_move":
                        action_data = {"type": "switch", "species": species}
                        p1_dataset[-1] = (p1_dataset[-1][0], action_data)
                        observer_dataset[-2] = (observer_dataset[-2][0], action_data) # p1's choice is at -2
                    else:
                        capture_decision_point(player_id, "switch", species)
                
                # Add Pokemon to team if not already there (dynamic discovery)
                if species not in p1_team:
                    p1_team[species] = ParsedPokemonState(species)
                if species not in p2_known_opp_team:
                    p2_known_opp_team[species] = ParsedPokemonState(species)
                if species not in observer_known_p1_team:
                    observer_known_p1_team[species] = ParsedPokemonState(species)
                
                # Set all p1 team to inactive first
                for pokemon in p1_team.values():
                    pokemon.active = False
                # Set the switching-in pokemon as active
                p1_active = species
                if species in p1_bench:
                    p1_bench.remove(species)
                p1_team[species].active = True
                if hp_status:
                    # Helper function to update HP info
                    def update_switch_hp_info(pokemon_dict, species, hp_status):
                        if species not in pokemon_dict:
                            pokemon_dict[species] = ParsedPokemonState(species)
                        
                        if '/' in hp_status:
                            hp, max_hp = hp_status.split('/')[0:2]
                            if ' ' in max_hp:
                                max_hp, status = max_hp.split(' ', 1)
                                pokemon_dict[species].status = status
                            # Handle cases like "0 fnt" for HP
                            hp_parts = hp.split()
                            hp_val = int(hp_parts[0])
                            if len(hp_parts) > 1:
                                pokemon_dict[species].status = hp_parts[1]
                            pokemon_dict[species].hp = hp_val
                            pokemon_dict[species].max_hp = int(max_hp.split()[0])
                        else:
                            # Handle cases like "0 fnt" 
                            hp_parts = hp_status.split()
                            hp_val = int(hp_parts[0])
                            if len(hp_parts) > 1:
                                pokemon_dict[species].status = hp_parts[1]
                            pokemon_dict[species].hp = hp_val
                    
                    # Update p1's own team
                    update_switch_hp_info(p1_team, species, hp_status)
                    # Update p2's view of p1's Pokemon (opponent info is visible)
                    update_switch_hp_info(p2_known_opp_team, species, hp_status)
                    # Update observer view
                    update_switch_hp_info(observer_known_p1_team, species, hp_status)
            elif player_id == 'p2':
                # If this is a switch (not initial), capture decision point
                if msg_type == 'switch':
                    if p2_dataset and p2_dataset[-1][1]["type"] == "choose_move":
                        action_data = {"type": "switch", "species": species}
                        p2_dataset[-1] = (p2_dataset[-1][0], action_data)
                        observer_dataset[-1] = (observer_dataset[-1][0], action_data) # p2's choice is at -1
                    else:
                        capture_decision_point(player_id, "switch", species)

                # Add Pokemon to team if not already there (dynamic discovery)
                if species not in p2_team:
                    p2_team[species] = ParsedPokemonState(species)
                if species not in p1_known_opp_team:
                    p1_known_opp_team[species] = ParsedPokemonState(species)
                if species not in observer_known_p2_team:
                    observer_known_p2_team[species] = ParsedPokemonState(species)
                
                # Set all p2 team to inactive first
                for pokemon in p2_team.values():
                    pokemon.active = False
                # Set the switching-in pokemon as active
                p2_active = species
                if species in p2_bench:
                    p2_bench.remove(species)
                p2_team[species].active = True
                if hp_status:
                    # Helper function to update HP info
                    def update_switch_hp_info_p2(pokemon_dict, species, hp_status):
                        if species not in pokemon_dict:
                            pokemon_dict[species] = ParsedPokemonState(species)
                        
                        if '/' in hp_status:
                            hp, max_hp = hp_status.split('/')[0:2]
                            if ' ' in max_hp:
                                max_hp, status = max_hp.split(' ', 1)
                                pokemon_dict[species].status = status
                            # Handle cases like "0 fnt" for HP
                            hp_parts = hp.split()
                            hp_val = int(hp_parts[0])
                            if len(hp_parts) > 1:
                                pokemon_dict[species].status = hp_parts[1]
                            pokemon_dict[species].hp = hp_val
                            pokemon_dict[species].max_hp = int(max_hp.split()[0])
                        else:
                            # Handle cases like "0 fnt"
                            hp_parts = hp_status.split()
                            hp_val = int(hp_parts[0])
                            if len(hp_parts) > 1:
                                pokemon_dict[species].status = hp_parts[1]
                            pokemon_dict[species].hp = hp_val
                    
                    # Update p2's own team
                    update_switch_hp_info_p2(p2_team, species, hp_status)
                    # Update p1's view of p2's Pokemon (opponent info is visible)
                    update_switch_hp_info_p2(p1_known_opp_team, species, hp_status)
                    # Update observer view
                    update_switch_hp_info_p2(observer_known_p2_team, species, hp_status)
            # Update observer
            if player_id == 'p1':
                observer_known_p1_team[species].active = True
            elif player_id == 'p2':
                observer_known_p2_team[species].active = True

        # --- Turn ---
        elif msg_type == 'turn':
            turn = int(parts[2])
            field_state['turn'] = turn
            p1_just_terastallized = False
            p2_just_terastallized = False
            # Capture decision points for both players at the start of each turn
            # This ensures both players make decisions based on the same state
            if turn > 0:  # Skip turn 0 as it's just the initial state
                # We don't know what move will be used yet, so just capture the state
                # The actual move will be recorded when the move is made
                capture_decision_point('p1', "choose_move")
                capture_decision_point('p2', "choose_move")

        # --- Move (reveal move to opponents) ---
        elif msg_type == 'move':
            player_slot = parts[2].split(':')[0]
            move = parts[3]
            player_id = player_slot[:2]
            
            # Add move to the acting player's own team's known moves
            if player_id == 'p1' and p1_active:
                # Initialize PP if move is new
                if move not in p1_team[p1_active].moves:
                    p1_team[p1_active].pp[move] = get_move_pp(move, field_state.get('gen', 9))
                    logger.debug(f"P1's {p1_active} uses {move} for the first time. PP set to {p1_team[p1_active].pp[move]}.")
                # Decrement PP
                if p1_team[p1_active].pp.get(move, 0) > 0:
                    p1_team[p1_active].pp[move] -= 1
                    logger.debug(f"P1's {p1_active} used {move}. PP is now {p1_team[p1_active].pp[move]}.")
                
                if p1_active not in p1_team:
                    p1_team[p1_active] = ParsedPokemonState(p1_active)
                p1_team[p1_active].moves.add(move)
                # Observer also sees everything
                if p1_active not in observer_known_p1_team:
                    observer_known_p1_team[p1_active] = ParsedPokemonState(p1_active)
                observer_known_p1_team[p1_active].moves.add(move)
                # P2 learns P1's move when it's used
                if p1_active not in p2_known_opp_team:
                    p2_known_opp_team[p1_active] = ParsedPokemonState(p1_active)
                p2_known_opp_team[p1_active].moves.add(move)
                
                # Update the last decision's action instead of creating a new one
                if p1_dataset and p1_dataset[-1][1]["type"] == "choose_move":
                    action_data = {"type": "move", "move": move}
                    if p1_just_terastallized:
                        action_data["terastallize"] = True
                        p1_just_terastallized = False
                    p1_dataset[-1] = (p1_dataset[-1][0], action_data)
                    observer_dataset[-2] = (observer_dataset[-2][0], action_data)
                
            elif player_id == 'p2' and p2_active:
                # Initialize PP if move is new
                if move not in p2_team[p2_active].moves:
                    p2_team[p2_active].pp[move] = get_move_pp(move, field_state.get('gen', 9))
                    logger.debug(f"P2's {p2_active} uses {move} for the first time. PP set to {p2_team[p2_active].pp[move]}.")
                # Decrement PP
                if p2_team[p2_active].pp.get(move, 0) > 0:
                    p2_team[p2_active].pp[move] -= 1
                    logger.debug(f"P2's {p2_active} used {move}. PP is now {p2_team[p2_active].pp[move]}.")

                if p2_active not in p2_team:
                    p2_team[p2_active] = ParsedPokemonState(p2_active)
                p2_team[p2_active].moves.add(move)
                # Observer also sees everything
                if p2_active not in observer_known_p2_team:
                    observer_known_p2_team[p2_active] = ParsedPokemonState(p2_active)
                observer_known_p2_team[p2_active].moves.add(move)
                # P1 learns P2's move when it's used
                if p2_active not in p1_known_opp_team:
                    p1_known_opp_team[p2_active] = ParsedPokemonState(p2_active)
                p1_known_opp_team[p2_active].moves.add(move)
                
                # Update the last decision's action instead of creating a new one
                if p2_dataset and p2_dataset[-1][1]["type"] == "choose_move":
                    action_data = {"type": "move", "move": move}
                    if p2_just_terastallized:
                        action_data["terastallize"] = True
                        p2_just_terastallized = False
                    p2_dataset[-1] = (p2_dataset[-1][0], action_data)
                    observer_dataset[-1] = (observer_dataset[-1][0], action_data)

        # --- Tera ---
        elif msg_type == 'terastallize':
            player_slot = parts[2].split(':')[0]
            tera_type = parts[3]
            player_id = player_slot[:2]
            
            if player_id == 'p1':
                p1_just_terastallized = True
            else: # p2
                p2_just_terastallized = True
            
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
            
            def update_hp_info(pokemon_dict, species, hp_status):
                """Helper function to update HP info for a Pokemon"""
                if species not in pokemon_dict:
                    pokemon_dict[species] = ParsedPokemonState(species)
                
                if '/' in hp_status:
                    hp, max_hp = hp_status.split('/')[0:2]
                    if ' ' in max_hp:
                        max_hp, status = max_hp.split(' ', 1)
                        pokemon_dict[species].status = status
                    # Handle cases like "0 fnt" for HP
                    hp_parts = hp.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        pokemon_dict[species].status = hp_parts[1]
                    pokemon_dict[species].hp = hp_val
                    pokemon_dict[species].max_hp = int(max_hp.split()[0])
                else:
                    # Handle cases like "0 fnt"
                    hp_parts = hp_status.split()
                    hp_val = int(hp_parts[0])
                    if len(hp_parts) > 1:
                        pokemon_dict[species].status = hp_parts[1]
                    pokemon_dict[species].hp = hp_val
            
            if player_id == 'p1' and p1_active:
                # Update p1's own team
                update_hp_info(p1_team, p1_active, hp_status)
                # Update p2's view of p1's Pokemon (opponent info is visible)
                update_hp_info(p2_known_opp_team, p1_active, hp_status)
                # Update observer view
                update_hp_info(observer_known_p1_team, p1_active, hp_status)
            elif player_id == 'p2' and p2_active:
                # Update p2's own team
                update_hp_info(p2_team, p2_active, hp_status)
                # Update p1's view of p2's Pokemon (opponent info is visible)
                update_hp_info(p1_known_opp_team, p2_active, hp_status)
                # Update observer view
                update_hp_info(observer_known_p2_team, p2_active, hp_status)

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

    # === Second Pass: Backfill own-team static info for each perspective ===
    def backfill_static_info(dataset, aggregated_team, side: str):
        """For each state in dataset, ensure own-team Pokemon carry full static info (moves, item, ability, tera_type)."""
        for state_obj, _ in dataset:
            battle_state = state_obj.p1_state if side == 'p1' else state_obj.p2_state
            for species, full_info in aggregated_team.items():
                if species not in battle_state.team:
                    # This Pokemon was part of the initial team but hasn't been revealed
                    # in the state captured at this decision point. Add it with its static
                    # details, assuming it's at full health.
                    new_pokemon = ParsedPokemonState(species)
                    new_pokemon.moves = set(full_info.moves)
                    new_pokemon.item = full_info.item
                    new_pokemon.ability = full_info.ability
                    new_pokemon.tera_type = full_info.tera_type
                    # We have to assume it's at 100% HP, as we have no other information.
                    # This is better than copying final HP which could be 0.
                    new_pokemon.hp = 100
                    new_pokemon.max_hp = 100
                    new_pokemon.side = side
                    battle_state.team[species] = new_pokemon
                else:
                    # The Pokemon is already in the state, so we just backfill its
                    # static info to ensure it's complete, without overwriting
                    # the dynamic state (HP, status) captured at that moment.
                    target = battle_state.team[species]
                    target.moves.update(full_info.moves)
                    if full_info.item and not target.item:
                        target.item = full_info.item
                    if full_info.ability and not target.ability:
                        target.ability = full_info.ability
                    if full_info.tera_type and not target.tera_type:
                        target.tera_type = full_info.tera_type
    
    # Build aggregated full info for each player's team (copy to avoid mutation)
    aggregated_p1_team = {name: copy.deepcopy(pokemon) for name, pokemon in p1_team.items()}
    aggregated_p2_team = {name: copy.deepcopy(pokemon) for name, pokemon in p2_team.items()}
    
    backfill_static_info(p1_dataset, aggregated_p1_team, 'p1')
    backfill_static_info(p2_dataset, aggregated_p2_team, 'p2')

    return {
        'p1_perspective': p1_dataset,
        'p2_perspective': p2_dataset,
        'observer_perspective': observer_dataset
    } 