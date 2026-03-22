# %% test_bot.py
import asyncio
import logging # Import logging
import traceback # Keep for logging exceptions

from poke_env.player.random_player import RandomPlayer
from pokemon_ai.agents.heuristic_bot import HeuristicBot
from pokemon_ai.agents.heuristic_bot_v2 import HeuristicBotV2
from poke_env.battle.abstract_battle import AbstractBattle # For type hinting
from poke_env.ps_client.account_configuration import AccountConfiguration # Optional: If using accounts
from poke_env.ps_client.server_configuration import ServerConfiguration # Optional: If needing specific server config

# --- Configuration ---
N_BATTLES = 10 # Number of battles to run
BATTLE_FORMAT = "gen0randombattle"
# Configure desired logging level here (e.g., logging.DEBUG, logging.INFO, logging.WARNING)
SCRIPT_LOG_LEVEL = logging.INFO
# Set poke-env's internal logging level (can be different, e.g., WARNING to hide its INFO messages)
POKE_ENV_LOG_LEVEL = logging.WARNING # Example: Quieter poke-env logs
# Set to 0 for unlimited concurrent battles, 1 for sequential (default)
MAX_CONCURRENT_BATTLES = 0

# --- Optional: Local Server Configuration ---
# If you are running a local Pokemon Showdown server:
# 1. Make sure the server is running.
# 2. Update the URL if it's not the default.
USE_LOCAL_SERVER = False # Set to True to use a local server
LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
# If using a local server, you might need user accounts if the server requires login
# LOCAL_ACCOUNT_CONFIG = AccountConfiguration("YourLocalUser", "YourPassword")
# LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, LOCAL_ACCOUNT_CONFIG.authentication_endpoint)
# Otherwise, for anonymous local connection:
LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)

# --- Logging Setup ---
# Get the logger for this script
# NOTE: Configuration (basicConfig) is done in the __main__ block to avoid issues
# if this script is imported elsewhere.
logger = logging.getLogger(__name__)

# --- Player Initialization ---
# Configure the players. You can add more options here based on `quickstart.py` examples.
# Pass poke-env's desired log level to the players
player_1_config = {
    "battle_format": BATTLE_FORMAT,
    "log_level": POKE_ENV_LOG_LEVEL, # Use poke-env specific level
    "max_concurrent_battles": MAX_CONCURRENT_BATTLES,
    # "save_replays": "replays/", # Uncomment to save replays
    # "avatar": "lucas",          # Uncomment to set an avatar
    # "start_timer_on_battle_start": True, # Uncomment to use Showdown timer
}

player_2_config = {
    "battle_format": BATTLE_FORMAT,
    "log_level": POKE_ENV_LOG_LEVEL, # Use poke-env specific level
    "max_concurrent_battles": MAX_CONCURRENT_BATTLES, # Fixed typo: battles
}

# Add server configuration if using a local server
if USE_LOCAL_SERVER:
    player_1_config["server_configuration"] = LOCAL_SERVER_CONFIG
    player_2_config["server_configuration"] = LOCAL_SERVER_CONFIG
    # If accounts are needed on local server:
    # player_1_config["account_configuration"] = LOCAL_ACCOUNT_CONFIG
    # player_2_config["account_configuration"] = AccountConfiguration("OpponentUser", "OpponentPass") # Or another random player with account


async def main():
    """Main asynchronous function to run the battles."""
    logger.info("Initializing players...") # Use logger
    try:
        heuristic_player = HeuristicBotV2(**player_1_config)
        opponent_player = RandomPlayer(**player_2_config)
    except Exception as e:
        logger.exception("Failed to initialize players:") # Log initialization errors
        return # Stop execution if players can't be created

    server_info = f"local server ({LOCAL_SERVER_URL})" if USE_LOCAL_SERVER else "official Showdown server"
    logger.info(f"Starting {N_BATTLES} battles in format '{BATTLE_FORMAT}' on {server_info}...") # Use logger
    concurrency_info = f"{MAX_CONCURRENT_BATTLES}" if MAX_CONCURRENT_BATTLES > 0 else "Unlimited"
    logger.info(f"Concurrency Level: {concurrency_info}") # Use logger
    logger.info(f"Script Log Level: {logging.getLevelName(SCRIPT_LOG_LEVEL)}") # Use logger
    logger.info(f"Poke-Env Log Level: {logging.getLevelName(POKE_ENV_LOG_LEVEL)}") # Log poke-env level too

    try:
        # Start the battles
        await heuristic_player.battle_against(opponent_player, n_battles=N_BATTLES)

        # --- Process Results ---
        total_battles = heuristic_player.n_finished_battles
        wins = heuristic_player.n_won_battles

        logger.info("--- Battle Results ---") # Use logger
        if total_battles > 0:
            win_rate = wins / total_battles
            logger.info(f"HeuristicBot vs RandomPlayer") # Use logger
            logger.info(f"Total Battles: {total_battles}") # Use logger
            logger.info(f"Wins: {wins}") # Use logger
            logger.info(f"Losses: {total_battles - wins}") # Use logger
            logger.info(f"Win Rate: {win_rate:.2%}") # Use logger
        elif total_battles == 0 and N_BATTLES > 0:
            logger.error("No battles were completed successfully.") # Use logger.error
            if USE_LOCAL_SERVER:
                 logger.warning(f"Check if your local server is running at {LOCAL_SERVER_URL} and accessible.") # Use logger.warning for advice
            else:
                 logger.warning("Check your internet connection and if the official Showdown server is reachable.") # Use logger.warning
            logger.warning("Also check the logs (especially poke-env logs if set to INFO/DEBUG) for connection errors or timeouts.") # Use logger.warning
        else: # N_BATTLES was 0
            logger.info("No battles were requested to run (N_BATTLES = 0).") # Use logger

    except KeyboardInterrupt:
        logger.warning("Battle execution interrupted by user.") # Use logger.warning
        # Optionally log partial results here if needed
        total_battles = heuristic_player.n_finished_battles
        wins = heuristic_player.n_won_battles
        if total_battles > 0:
             logger.info(f"Partial results after interruption: {wins} wins in {total_battles} completed battles.")
    except Exception as e:
        # Log the exception with traceback
        logger.exception("An error occurred during battle execution:") # logger.exception automatically includes traceback info
    finally:
        # Optional: Close connections if needed, though Player objects usually handle this.
        # await heuristic_player.stop_listening()
        # await opponent_player.stop_listening()
        logger.info("Battle simulation finished.") # Use logger

if __name__ == "__main__":
    # --- Configure Root Logger ---
    # Set the basic configuration for the root logger *once*.
    # This applies to the script's logger and potentially others unless they have specific handlers.
    logging.basicConfig(
        level=SCRIPT_LOG_LEVEL,  # Set level for this script's logs
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", # Example format
        datefmt="%Y-%m-%d %H:%M:%S" # Optional: date format
    )

    # --- Configure Specific Loggers ---
    # Optionally set levels for other libraries' loggers to be less verbose
    # This prevents them from flooding the output if SCRIPT_LOG_LEVEL is DEBUG or INFO
    logging.getLogger("websockets.client").setLevel(logging.WARNING) # Quieten websockets library client
    logging.getLogger("websockets.server").setLevel(logging.WARNING) # Quieten websockets library server
    logging.getLogger("poke_env").setLevel(POKE_ENV_LOG_LEVEL) # Control poke-env verbosity separately

    logger.info("Starting test_bot script...")

    # --- Asyncio Event Loop Handling ---
    # Check if we are in an environment with a running event loop (like Jupyter/Spyder/IPython)
    try:
        loop = asyncio.get_running_loop()
        logger.warning("Detected a running event loop. Attempting to schedule main() on it.")
        # If a loop is running, schedule main() as a task.
        # This is often necessary in Jupyter notebooks or similar environments.
        # You might need to 'await main()' directly in the cell instead if this doesn't work.
        asyncio.ensure_future(main())
        # If using ensure_future, the script might exit before the task completes
        # unless the environment keeps the loop running (like Jupyter).
        # For standalone scripts, run_until_complete is usually preferred.

    except RuntimeError:  # No running event loop
        logger.info("No running event loop detected. Starting a new one.")
        # If no loop is running, use run to start main() and manage the loop.
        # asyncio.run() is the preferred modern way for standalone scripts.
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            logger.warning("Script execution stopped by user (KeyboardInterrupt in asyncio.run).")
        except Exception as e:
            logger.exception("Unhandled exception in main execution:")


    # === Legacy/Alternative Handling (Keep commented unless needed) ===
    # try:
    #     # --- Original Code (for standalone script execution, less robust for environments) ---
    #     logger.debug("Attempting to run main() using asyncio.get_event_loop().run_until_complete()") # DEBUG log
    #     asyncio.get_event_loop().run_until_complete(main())

    # except RuntimeError as e:
    #     if "Cannot run the event loop while another loop is running" in str(e) or \
    #        "This event loop is already running" in str(e):
    #         # Use logger for these messages too, perhaps CRITICAL as it prevents running
    #         logger.critical("Detected running event loop (likely Jupyter/IPython).") # Use logger.critical
    #         logger.critical("Try running 'await main()' directly in the cell,") # Use logger.critical
    #         logger.critical("or install 'nest_asyncio' (pip install nest_asyncio), import it,") # Use logger.critical
    #         logger.critical("call 'nest_asyncio.apply()', then run 'await main()'.") # Use logger.critical
    #     else:
    #         # Log other runtime errors
    #         logger.exception("An unexpected RuntimeError occurred:") # Use logger.exception
    # except KeyboardInterrupt:
    #      logger.warning("Script execution stopped by user (KeyboardInterrupt).")
    # except Exception as e:
    #      logger.exception("An unexpected error occurred at the top level:") # Catch other potential errors

    logger.info("test_bot script finished.")
#%%