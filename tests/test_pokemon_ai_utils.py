import unittest
from poke_env.battle import PokemonType, Status
from poke_env.data.normalize import to_id_str

# Attempt to import from the project structure
# If this script is run directly from tests/ and pokemon_ai is a sibling directory:
import sys
import os
# Add the parent directory of \'pokemon_ai\' to the Python path
# Assuming the tests directory is a direct child of the project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from pokemon_ai.utils.utils import (
    map_pokemon_form_to_id,
    map_item_to_id,
    map_ability_to_id,
    map_type_to_id,
    map_status_to_id,
    _POKEMON_DATA_MAPS,
    UNKNOWN_SPECIES_ID,
    UNKNOWN_ITEM_ID,
    UNKNOWN_ABILITY_ID,
    UNKNOWN_TYPE_ID,
    UNKNOWN_STATUS_ID
)

class TestMappingFunctions(unittest.TestCase):

    def test_map_pokemon_form_to_id(self):
        # Expected values from _POKEMON_DATA_MAPS (or pkmn_mapping.json)
        # These are examples, replace with actual values if different
        pikachu_id = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {}).get('pikachu')
        charizard_id = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {}).get('charizard')
        # Assuming a forme like "charizard-megay" or "charizardmegay" exists
        # Check your pkmn_mapping.json for the exact key for Charizard Mega Y
        charizard_megay_key_hyphen = to_id_str("charizard-mega-y") # charizardmegay
        
        charizard_mega_y_id = None
        if charizard_megay_key_hyphen in _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {}):
            charizard_mega_y_id = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {})[charizard_megay_key_hyphen]

        mr_mime_id = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {}).get('mrmime')
        farfetchd_id = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {}).get('farfetchd')

        self.assertEqual(map_pokemon_form_to_id("pikachu"), pikachu_id)
        self.assertEqual(map_pokemon_form_to_id("Pikachu"), pikachu_id) # Case insensitivity
        self.assertEqual(map_pokemon_form_to_id("CHARIZARD"), charizard_id)
        
        if charizard_mega_y_id is not None:
            self.assertEqual(map_pokemon_form_to_id("charizard-mega-y"), charizard_mega_y_id)
        else:
            print("Warning: Charizard Mega Y not found in mappings for testing.")
            # If not found, it should return UNKNOWN_SPECIES_ID
            self.assertEqual(map_pokemon_form_to_id("charizard-mega-y"), UNKNOWN_SPECIES_ID)

        self.assertEqual(map_pokemon_form_to_id("mr-mime"), mr_mime_id) # Normalization
        self.assertEqual(map_pokemon_form_to_id("farfetchd"), farfetchd_id)


        self.assertEqual(map_pokemon_form_to_id(None), UNKNOWN_SPECIES_ID)
        self.assertEqual(map_pokemon_form_to_id("UnknownSpecies"), UNKNOWN_SPECIES_ID)
        self.assertEqual(map_pokemon_form_to_id("Pikachu", "UnknownForme"), pikachu_id) # Should fall back to base species if forme not found

    def test_map_item_to_id(self):
        choice_specs_id = _POKEMON_DATA_MAPS.get('ITEMS', {}).get('NAME_TO_IDX', {}).get('choicespecs')
        life_orb_id = _POKEMON_DATA_MAPS.get('ITEMS', {}).get('NAME_TO_IDX', {}).get('lifeorb')

        self.assertEqual(map_item_to_id("choice-specs"), choice_specs_id)
        self.assertEqual(map_item_to_id("life-orb"), life_orb_id)
        
        # no id for unknown item yet, treat as none for now?
        # self.assertEqual(map_item_to_id(None), UNKNOWN_ITEM_ID)
        # self.assertEqual(map_item_to_id("Unknown Item"), UNKNOWN_ITEM_ID)

    def test_map_ability_to_id(self):
        intimidate_id = _POKEMON_DATA_MAPS.get('ABILITIES', {}).get('NAME_TO_IDX', {}).get('intimidate')
        levitate_id = _POKEMON_DATA_MAPS.get('ABILITIES', {}).get('NAME_TO_IDX', {}).get('levitate')

        self.assertEqual(map_ability_to_id("intimidate"), intimidate_id)
        self.assertEqual(map_ability_to_id("Intimidate"), intimidate_id)
        self.assertEqual(map_ability_to_id("LEVITATE"), levitate_id)

        self.assertEqual(map_ability_to_id(None), UNKNOWN_ABILITY_ID)
        self.assertEqual(map_ability_to_id("Unknown Ability"), UNKNOWN_ABILITY_ID)

    def test_map_type_to_id(self):
        fire_id = _POKEMON_DATA_MAPS.get('TYPES', {}).get('NAME_TO_IDX', {}).get('fire')
        water_id = _POKEMON_DATA_MAPS.get('TYPES', {}).get('NAME_TO_IDX', {}).get('water')

        self.assertEqual(map_type_to_id("fire"), fire_id)
        self.assertEqual(map_type_to_id("Fire"), fire_id)
        self.assertEqual(map_type_to_id("WATER"), water_id)
        
        self.assertEqual(map_type_to_id(PokemonType.FIRE), fire_id)
        self.assertEqual(map_type_to_id(PokemonType.WATER), water_id)

        self.assertEqual(map_type_to_id(None), UNKNOWN_TYPE_ID)
        self.assertEqual(map_type_to_id("Unknown Type"), UNKNOWN_TYPE_ID)
        # Test with a PokemonType that might not be in mapping (if any)
        # Example: PokemonType.STELLAR (Gen 9 type, might not be in old map)
        # This depends on the content of your pkmn_mapping.json and PokemonType enum
        if 'stellar' not in _POKEMON_DATA_MAPS.get('TYPES', {}).get('NAME_TO_IDX', {}):
             self.assertEqual(map_type_to_id(PokemonType.STELLAR), UNKNOWN_TYPE_ID)


    def test_map_status_to_id(self):
        slp_id = _POKEMON_DATA_MAPS.get('STATUSES', {}).get('NAME_TO_IDX', {}).get('slp')
        brn_id = _POKEMON_DATA_MAPS.get('STATUSES', {}).get('NAME_TO_IDX', {}).get('brn')
        # The 'none' status ID is explicitly looked up by map_status_to_id
        none_status_id = _POKEMON_DATA_MAPS.get('STATUSES', {}).get('NAME_TO_IDX', {}).get('none', UNKNOWN_STATUS_ID)


        self.assertEqual(map_status_to_id("slp"), slp_id)
        self.assertEqual(map_status_to_id("SLP"), slp_id)
        self.assertEqual(map_status_to_id("brn"), brn_id)

        self.assertEqual(map_status_to_id(Status.SLP), slp_id)
        self.assertEqual(map_status_to_id(Status.BRN), brn_id)
        
        self.assertEqual(map_status_to_id(None), none_status_id) # None should map to 'none' status ID
        self.assertEqual(map_status_to_id("Unknown Status"), UNKNOWN_STATUS_ID)
        # Test with a Status that might not be in mapping (if any)
        # This depends on the content of your pkmn_mapping.json and Status enum

if __name__ == '__main__':
    unittest.main()
