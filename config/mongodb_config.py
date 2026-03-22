# config/mongodb_config.py
"""MongoDB configuration for Pokemon battle bot."""

import os
from typing import Optional

class MongoDBConfig:
    """Configuration for MongoDB connection."""
    
    def __init__(self):
        # Connect to MongoDB container by hostname (from docker-compose.yml)
        self.host = os.getenv('MONGODB_HOST', 'localhost')  # Changed from 'mongodb' to 'localhost' for local dev
        self.port = int(os.getenv('MONGODB_PORT', '27017'))
        # Use Docker credentials from docker-compose.yml
        self.username = os.getenv('MONGODB_USERNAME', 'admin')
        self.password = os.getenv('MONGODB_PASSWORD', 'password123')
        self.database = os.getenv('MONGODB_DATABASE', 'pokemon_showdown')  # Fixed to match actual database
        
    @property
    def connection_string(self) -> str:
        """Get MongoDB connection string."""
        if self.username and self.password:
            return f"mongodb://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}?authSource=admin"
        else:
            return f"mongodb://{self.host}:{self.port}/{self.database}"
    
    def get_database_url(self, collection: Optional[str] = None) -> str:
        """Get database URL with optional collection."""
        base_url = self.connection_string
        if collection:
            return f"{base_url}#{collection}"
        return base_url

# Global instance
mongodb_config = MongoDBConfig() 