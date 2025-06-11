from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"

def get_mongo_collection():
    """Establishes connection to MongoDB and returns the collection."""
    try:
        client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        print("✅ Successfully connected to MongoDB.")
        db = client[MONGO_DB_NAME]
        return db[MONGO_COLLECTION_NAME]
    except ConnectionFailure as e:
        print(f"❌ Could not connect to MongoDB: {e}")
        return None