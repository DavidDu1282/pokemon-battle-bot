@echo off
echo Setting up Pokemon Battle Bot Docker environment...

REM Create necessary directories
if not exist logs mkdir logs
if not exist checkpoints mkdir checkpoints
if not exist artifacts mkdir artifacts
if not exist data mkdir data
if not exist mongo-init mkdir mongo-init

REM Build and start the containers
echo Building Docker containers...
docker-compose build

echo Starting MongoDB...
docker-compose up -d mongodb

REM Wait for MongoDB to be ready
echo Waiting for MongoDB to be ready...
timeout /t 10 /nobreak > nul

echo Starting Pokemon Battle Bot container...
docker-compose up -d pokemon-bot

echo Setup complete!
echo.
echo To access the container:
echo   docker-compose exec pokemon-bot bash
echo.
echo To view logs:
echo   docker-compose logs -f pokemon-bot
echo   docker-compose logs -f mongodb
echo.
echo To stop containers:
echo   docker-compose down
echo.
echo MongoDB connection details:
echo   Host: mongodb (from within container) or localhost (from host)
echo   Port: 27017
echo   Username: admin
echo   Password: password123
echo   Database: pokemon_battles 