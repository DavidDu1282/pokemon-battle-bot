# log_parser.py
#
# Description:
# This module provides functions to parse raw Pokémon Showdown replay logs.
# It reconstructs team data, including Pokémon, moves, items, abilities, and
# terastallization information, from the log string.

import re
from collections import defaultdict

def parse_pokemon_species(species_str):
    """
    Cleans up the Pokémon species name, removing gender and other suffixes.
    Example: "Samurott-Hisui, M" -> "Samurott-Hisui"
             "Zamazenta-*" -> "Zamazenta"
    """
    # Remove gender suffixes like ", M", ", F"
    species = species_str.split(',')[0]
    # Remove form indicator '*' for pokemon like Zamazenta, Urshifu
    if species.endswith('-*'):
        species = species[:-2]
    return species

def reconstruct_teams_from_log(log):
    """
    Parses a Pokémon Showdown replay log to reconstruct player teams,
    including their Pokémon, moves, items, and abilities.
    """
    lines = log.split('\n')
    
    players = {
        "p1": {"name": "", "team": defaultdict(lambda: {"moves": set(), "item": None, "ability": None, "tera_type": None})},
        "p2": {"name": "", "team": defaultdict(lambda: {"moves": set(), "item": None, "ability": None, "tera_type": None})}
    }
    
    # Stores the species name of the active pokemon for p1 and p2
    active_pokemon = {"p1a": None, "p2a": None}
    
    for line in lines:
        parts = line.strip().split('|')
        if len(parts) < 2:
            continue
            
        msg_type = parts[1]
        
        if msg_type == 'player':
            # |player|p1|ramyree|benga|1575
            player_id, player_name = parts[2], parts[3]
            if player_id in players:
                players[player_id]["name"] = player_name
        
        elif msg_type == 'poke':
            # |poke|p1|Iron Valiant|
            player_id, species = parts[2], parse_pokemon_species(parts[3])
            if player_id in players:
                # This just reveals the team, we initialize the dict for it.
                players[player_id]["team"][species]
        
        elif msg_type == 'switch':
            # |switch|p1a: Iron Hands|Iron Hands|100/100
            player_slot = parts[2].split(':')[0]
            species = parse_pokemon_species(parts[3])
            active_pokemon[player_slot] = species
            
        elif msg_type == 'move':
            # |move|p2a: Moltres|Will-O-Wisp|p1a: Iron Valiant
            player_slot = parts[2].split(':')[0]
            move = parts[3]
            
            player_id = player_slot[:2] # p1 or p2
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["moves"].add(move)

        elif msg_type == '-heal' and len(parts) > 4 and '[from] item:' in parts[4]:
            # |-heal|p2a: Toedscruel|49/100|[from] item: Leftovers
            player_slot = parts[2].split(':')[0]
            item = parts[4].split('[from] item:')[1].strip()
            
            player_id = player_slot[:2]
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["item"] = item

        elif msg_type == '-enditem' and len(parts) > 3:
            # |-enditem|p2a: Iron Valiant|Booster Energy
            # |-enditem|p1a: Sinistcha|Heavy-Duty Boots|[from] move: Knock Off...
            player_slot_info = parts[2].split(':')
            player_slot = player_slot_info[0]
            item = parts[3]
            
            player_id = player_slot[:2]
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["item"] = item

        elif msg_type == '-ability' and len(parts) > 3:
            # |-ability|p2a: Zamazenta|Dauntless Shield|boost
            player_slot = parts[2].split(':')[0]
            ability = parts[3]
            
            player_id = player_slot[:2]
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["ability"] = ability
                
        elif msg_type == '-activate' and len(parts) > 3 and 'ability:' in parts[3]:
            # |-activate|p2a: Iron Valiant|ability: Quark Drive|[fromitem]
            player_slot = parts[2].split(':')[0]
            ability = parts[3].split('ability:')[1].strip()

            player_id = player_slot[:2]
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["ability"] = ability

        elif msg_type == '-terastallize' and len(parts) > 3:
            # |-terastallize|p2a: Weavile|Ghost
            player_slot = parts[2].split(':')[0]
            tera_type = parts[3]
            
            player_id = player_slot[:2]
            pokemon_species = active_pokemon.get(player_slot)
            if player_id in players and pokemon_species:
                players[player_id]["team"][pokemon_species]["tera_type"] = tera_type

    # Convert sets to lists for JSON serialization
    final_players = {}
    for player_id, player_data in players.items():
        final_players[player_id] = {
            "name": player_data["name"],
            "team": {}
        }
        for pokemon, data in player_data['team'].items():
            final_players[player_id]["team"][pokemon] = {
                "moves": sorted(list(data["moves"])),
                "item": data["item"],
                "ability": data["ability"],
                "tera_type": data["tera_type"],
            }
            
    return final_players 