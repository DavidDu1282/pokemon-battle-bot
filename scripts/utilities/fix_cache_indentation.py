#!/usr/bin/env python3
"""Fix indentation issue in train_bc.py"""

# Read the file
with open('data_processing/behavioral_cloning/train_bc.py', 'r') as f:
    content = f.read()

# Fix the indentation issue around line 252
# Replace the incorrectly indented cache section
old_section = '''    # Create action vocabularies
    print("Creating action vocabularies...")
    vocabularies = create_action_vocabularies(parsed_battles, state_converter)
    
            # Save to cache
        if use_cache:
            db_hash = get_database_hash(collection)
            if db_hash:
                save_parsed_data_cache(parsed_battles, vocabularies)
                save_cache_metadata(db_hash, len(parsed_battles), datetime.now().isoformat(), processed_count)'''

new_section = '''    # Create action vocabularies
    print("Creating action vocabularies...")
    vocabularies = create_action_vocabularies(parsed_battles, state_converter)
    
    # Save to cache
    if use_cache:
        db_hash = get_database_hash(collection)
        if db_hash:
            save_parsed_data_cache(parsed_battles, vocabularies)
            save_cache_metadata(db_hash, len(parsed_battles), datetime.now().isoformat(), processed_count)'''

# Replace the content
fixed_content = content.replace(old_section, new_section)

# Write back
with open('data_processing/behavioral_cloning/train_bc.py', 'w') as f:
    f.write(fixed_content)

print("✅ Fixed indentation issue in train_bc.py") 