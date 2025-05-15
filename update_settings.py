import re

def update_settings_file():
    with open('pokemon_ai/config/settings.py', 'r') as f:
        content = f.read()
    
    # Find the _base_numerical_keys definition
    pattern = r'_base_numerical_keys\s*=\s*\[(.*?)\]'
    match = re.search(pattern, content, re.DOTALL)
    
    if match:
        # Extract the existing keys
        existing_keys = match.group(1).strip().split('\n')
        existing_keys = [k.strip().strip(',').strip('"\'') for k in existing_keys if k.strip()]
        
        # Add new damage features
        damage_features = [
            '"damage_to_opponent_0_max",  # Max damage to opponent\'s active Pokémon',
            '"damage_to_opponent_0_avg",  # Average damage to opponent\'s active Pokémon',
            '"damage_to_opponent_1_max",  # Max damage to opponent\'s first bench Pokémon',
            '"damage_to_opponent_1_avg",  # Average damage to opponent\'s first bench Pokémon',
            '"damage_to_opponent_2_max",  # Max damage to opponent\'s second bench Pokémon',
            '"damage_to_opponent_2_avg",  # Average damage to opponent\'s second bench Pokémon',
            '"damage_to_opponent_3_max",  # Max damage to opponent\'s third bench Pokémon',
            '"damage_to_opponent_3_avg",  # Average damage to opponent\'s third bench Pokémon',
            '"damage_to_opponent_4_max",  # Max damage to opponent\'s fourth bench Pokémon',
            '"damage_to_opponent_4_avg",  # Average damage to opponent\'s fourth bench Pokémon',
            '"damage_to_opponent_5_max",  # Max damage to opponent\'s fifth bench Pokémon',
            '"damage_to_opponent_5_avg",  # Average damage to opponent\'s fifth bench Pokémon',
        ]
        
        # Create new content
        new_keys = existing_keys + damage_features
        new_content = '_base_numerical_keys = [\n    ' + ',\n    '.join(new_keys) + '\n]'
        
        # Replace the old definition
        new_content = re.sub(pattern, new_content, content, flags=re.DOTALL)
        
        # Write back to file
        with open('pokemon_ai/config/settings.py', 'w') as f:
            f.write(new_content)
        
        print("Successfully updated settings.py with damage features")
    else:
        print("Could not find _base_numerical_keys definition in settings.py")

if __name__ == '__main__':
    update_settings_file() 