from incription import *
from decription import *
from keys_generation import *
import warnings
from cryptography.utils import CryptographyDeprecationWarning
warnings.filterwarnings("ignore", category=CryptographyDeprecationWarning)

import logging



logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler('application.log', mode='a', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


def main():
    logger.info("Application started")
    config = load_config('settings.json')
    if not config:
        return

    while True:
        print("\n--- Hybrid cryptosystem ---")
        print("1. Key generation (frist scenario)")
        print("2. Data encryption (second scenerio)")
        print("3. Data decryption (third scenerio)")
        print("0. Exit")
        
        choice = input("Choose the scenerio: ")
        
        if choice == '1':
            while True:
                try:
                  
                    key_size = int(input("Please, enter key size (64, 128, 192 bits): "))
                    if key_size in [64, 128, 192]:
                        logger.info("User selected Triple DES key size: %d bits", key_size)
                        break
                    print("Error: please enter 64, 128, or 192")
                except ValueError:
                    print("Error: please enter a valid number")
            
        
            triple_des_key_generation(key_size // 8, config)
            
            for username in config['users']:
                print(f"\n--- Generating keys for {username} ---")
            
                rsa_key_generation(config, username)

                logger.info("Encrypting session key for user: %s", username)
                encrypt_session_key_for_user(config, username)
                
            print("\nFirst scenario is completed for all users.")
            logger.info("Scenario 1 completed successfully")

        elif choice == '2':
            username = input("User_name (whose closed key will be used, Bob, for example): ")
            input_file = config['files']['initial']
            encrypted_file = config['files']['incrypted'] 
            
            try:
                logger.info("Decrypting session key")
                decrypted_session_key = session_key_decryption(config, username)

                logger.info("Starting Triple DES file encryption")
                encrypt_file_3des(input_file, encrypted_file, decrypted_session_key)
                print("second scenario is completed.")
                logger.info("Scenario 2 completed successfully")
            except Exception as e:
                print(f"Error during encryption: {e}")
                logger.exception("Scenario 2 failed for user: %s", username)

        elif choice == '3':
            username = input("User_name (whose closed key will be used, Alice, for example): ")
            encrypted_file = config['files']['incrypted']
            decrypted_file = config['files']['decrypted']
            logger.info("Scenario 3 started: file decryption")
            logger.info("Selected user: %s", username)
            
            try:
                logger.info("Decrypting session key")
                decrypted_session_key = session_key_decryption(config, username)
                logger.info("Starting Triple DES file decryption")
                decrypt_file_3des(encrypted_file, decrypted_file, decrypted_session_key)
                print("third scenario is completed.")
                logger.info("Scenario 3 completed successfully")
            except Exception as e:
                print(f"Error during decryption: {e}")
                logger.exception("Scenario 3 failed for user: %s", username)

        elif choice == '0':
            print("Exit...")
            logger.info("Application terminated by user")
            break
        else:
            logger.warning("Unknown scenario selected: %s", choice)
            print("Wrong mode, enter again.")

if __name__ == "__main__":
    main()

