import json
import sys
import os
from omegaconf import OmegaConf

# --- ЗАГРУЗКА ПОСЛОЙНЫХ КОНФИГОВ (OmegaConf) ---
env = sys.argv[1] if len(sys.argv) > 1 else "dev"

config_dir = "configs"
if not os.path.exists(config_dir):
    config_dir = os.path.join("..", "configs")
if not os.path.exists(config_dir):
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")

base_cfg = OmegaConf.load(os.path.join(config_dir, "base.yaml"))
env_cfg = OmegaConf.load(os.path.join(config_dir, f"{env}.yaml"))
cfg = OmegaConf.merge(base_cfg, env_cfg)
# ------------------------------------------------

def load_key(key_file):
    """Загружает ключ из JSON файла."""
    try:
        with open(key_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Ошибка: Файл {key_file} не найден")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Ошибка: Файл {key_file} содержит некорректный JSON")
        sys.exit(1)

def decrypt_text(encrypted_text, key):
    """Дешифрует текст с использованием ключа."""
    decrypted = []

    for char in encrypted_text:
        if char in key:
            decrypted.append(key[char])
        else:
            decrypted.append(char)

    return ''.join(decrypted)

def main():
    """Основная функция программы."""
    print(f"[{cfg.log_level}] Запуск в режиме: {env}")
    print(f"[{cfg.log_level}] Загружаем ключ из {cfg.task2.key_file}.")
    key = load_key(cfg.task2.key_file)
    print(f"[{cfg.log_level}] Загружено {len(key)} замен")

    print(f"[{cfg.log_level}] Читаем зашифрованный текст из {cfg.task2.input_file}.")
    try:
        with open(cfg.task2.input_file, 'r', encoding='utf-8') as f:
            encrypted_text = f.read()
    except FileNotFoundError:
        print(f"Ошибка: Файл {cfg.task2.input_file} не найден")
        sys.exit(1)

    print(f"[{cfg.log_level}] Дешифруем текст.")
    decrypted_text = decrypt_text(encrypted_text, key)

    print(f"[{cfg.log_level}] Сохраняем результат в {cfg.task2.output_file}.")
    with open(cfg.task2.output_file, 'w', encoding='utf-8') as f:
        f.write(decrypted_text)

    if cfg.debug:
        print("\nРасшифрованный текст:")
        print(decrypted_text)
        
    print(f"[{cfg.log_level}] Текст успешно сохранен в {cfg.task2.output_file}")

if __name__ == "__main__":
    main()
