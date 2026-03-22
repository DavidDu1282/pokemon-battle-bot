"""Quick diagnostic: run _parse_doc_batch directly (no subprocess) to see real error."""
import os
import sys
os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

from pymongo import MongoClient
from config.mongodb_config import mongodb_config

client = MongoClient(mongodb_config.connection_string)
db = client['pokemon_showdown']
collection = db['replays']

docs = list(collection.find({"log": {"$exists": True, "$ne": None}}).limit(5))
logs = [doc['log'] for doc in docs]
print(f"Got {len(logs)} logs, sizes: {[len(l) for l in logs]}")

from autoresearch.pokemon_prepare import _parse_doc_batch
try:
    pairs, skips, examples = _parse_doc_batch(logs)
    print(f"Success: {len(pairs)} pairs, skips={skips}")
    if examples:
        for k, v in examples.items():
            print(f"  [{k}] {v}")
except Exception as e:
    import traceback
    print(f"DIRECT ERROR: {type(e).__name__}: {e}")
    traceback.print_exc()
