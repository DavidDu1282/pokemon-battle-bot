from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from config.mongodb_config import mongodb_config
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"

def get_mongo_collection():
    """Establishes connection to MongoDB and returns the collection."""
    try:
        client = MongoClient(mongodb_config.connection_string, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        print("✅ Successfully connected to MongoDB.")
        db = client[mongodb_config.database]
        return db[MONGO_COLLECTION_NAME]
    except ConnectionFailure as e:
        print(f"❌ Could not connect to MongoDB: {e}")
        return None