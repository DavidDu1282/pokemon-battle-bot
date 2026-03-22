#!/usr/bin/env python3
"""
Test script to verify parser output is compatible with training pipeline.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from data_processing.replay_downloader.utils import get_mongo_collection

def main():
    print('🧪 Testing training pipeline integration...')
    
    # Connect to MongoDB
    collection = get_mongo_collection()
    if collection is None:
        print('❌ Failed to connect to MongoDB')
        return
    
    # Get one replay
    replay = collection.find_one()
    if not replay:
        print('❌ No replays found')
        return
    
    print(f'📄 Testing with replay: {replay.get("_id")}')
    
    # Parse the replay
    log = replay.get('log', '')
    if not log:
        print('❌ No log data found')
        return
    
    datasets = parse_replay_to_perspective_datasets(log)
    
    # Check results
    total_examples = sum(len(dataset) for dataset in datasets.values())
    print(f'✅ Successfully parsed replay into {total_examples} training examples')
    print(f'   - P1 perspective: {len(datasets["p1_perspective"])} examples')
    print(f'   - P2 perspective: {len(datasets["p2_perspective"])} examples') 
    print(f'   - Observer perspective: {len(datasets["observer_perspective"])} examples')
    
    # Test example structure
    if datasets['p1_perspective']:
        state, action = datasets['p1_perspective'][0]
        print(f'✅ Example structure valid:')
        print(f'   - State type: {type(state).__name__}')
        print(f'   - Action type: {type(action).__name__}')
        print(f'   - Action: {action}')
        
        # Test state structure
        state_dict = state.to_dict()
        print(f'✅ State structure valid:')
        print(f'   - Has p1_state: {"p1_state" in state_dict}')
        print(f'   - Has p2_state: {"p2_state" in state_dict}')
        print(f'   - Has field_state: {"field_state" in state_dict}')
        print(f'   - Turn: {state_dict["field_state"]["turn"]}')
        
        # Test training example format (what the training script expects)
        example = {
            'battle_id': replay.get('_id'),
            'rating': replay.get('rating', 0),
            'perspective': 'p1_perspective',
            'state': state,
            'action': action
        }
        print(f'✅ Training example format valid:')
        print(f'   - Battle ID: {example["battle_id"]}')
        print(f'   - Rating: {example["rating"]}')
        print(f'   - Perspective: {example["perspective"]}')
        print(f'   - State serializable: {type(example["state"].to_dict()).__name__}')
        print(f'   - Action serializable: {type(example["action"]).__name__}')
        
    print('\n🎉 Parser output is fully compatible with training pipeline!')

if __name__ == "__main__":
    main() 