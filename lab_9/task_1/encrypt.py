import json
import os
import sys

from omegaconf import OmegaConf
from config import SIZE

# --- ЗАГРУЗКА ПОСЛОЙНЫХ КОНФИГОВ (OmegaConf) ---
env = sys.argv[1] if len(sys.argv) > 1 else "dev"

# Умное определение пути к папке configs (работает и из корня lab_9, и изнутри task_1)
config_dir = "configs"
if not os.path.exists(config_dir):
    config_dir = os.path.join("..", "configs")
if not os.path.exists(config_dir):
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")

base_cfg = OmegaConf.load(os.path.join(config_dir, "base.yaml"))
env_cfg = OmegaConf.load(os.path.join(config_dir, f"{env}.yaml"))
cfg = OmegaConf.merge(base_cfg, env_cfg)
# ------------------------------------------------

def read_key_txt(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Ошибка: файл {filename} не найден!")
    
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    square = []
    for line in lines[1:]:
        line = line.rstrip('\n')
        if line:
            chars = line[4:].split('   ')
            square.append(chars)
    
    if len(square) != SIZE:
        print(f"Ошибка: в файле {len(square)} строк, ожидалось {SIZE}")
        return None, None
    
    encrypt_map = {}
    alphabet = ""
    
    for i in range(SIZE):
        if len(square[i]) != SIZE:
            print(f"Ошибка: в строке {i+1} {len(square[i])} элементов, ожидалось {SIZE}")
            return None, None
        
        for j in range(SIZE):
            char = square[i][j]
            if char != '*':
                if char == '_':
                    encrypt_map[' '] = f"{i+1:01d}{j+1:01d}"
                    alphabet += ' '
                else:
                    encrypt_map[char] = f"{i+1:01d}{j+1:01d}"
                    alphabet += char
    
    return encrypt_map, alphabet

def read_original_text(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Ошибка: файл {filename} не найден!")
    
    with open(filename, 'r', encoding='utf-8') as f:
        text = f.read()
    
    return text.upper()

def save_key_json(filename, encrypt_map):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(encrypt_map, f, ensure_ascii=False, indent=2)

def encrypt_polybius(text, encrypt_map):
    encrypted_pairs = []
    unknown_chars = set()
    
    for char in text:
        if char in encrypt_map:
            encrypted_pairs.append(encrypt_map[char])
        else:
            unknown_chars.add(char)
            encrypted_pairs.append('??')
    
    if unknown_chars:
        print(f"Предупреждение: следующие символы не найдены в ключе: {sorted(unknown_chars)}")
    
    return ' '.join(encrypted_pairs)

def decrypt_polybius(encrypted_text, encrypt_map):
    decrypt_map = {v: k for k, v in encrypt_map.items()}
    
    pairs = encrypted_text.split(' ')
    decrypted_text = []
    unknown_pairs = set()
    
    for pair in pairs:
        if pair in decrypt_map:
            decrypted_text.append(decrypt_map[pair])
        else:
            unknown_pairs.add(pair)
            decrypted_text.append('?')
    
    if unknown_pairs:
        print(f"Следующие координаты не найдены в ключе: {sorted(unknown_pairs)}")
    
    return ''.join(decrypted_text)

def save_to_file(filename, content):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)

def print_key_preview(filename):
    print("\nИспользуемый ключ шифрования (key.txt):")
    with open(filename, 'r', encoding='utf-8') as f:
        print(f.read())

def main():
    try:
        print(f"\n[{cfg.log_level}] Запуск в режиме: {env}")
        print(f"[{cfg.log_level}] Чтение ключа из {cfg.task1.key_txt}.")
        encrypt_map, alphabet = read_key_txt(cfg.task1.key_txt)
        
        if encrypt_map is None:
            print("Ошибка при чтении key.txt. Проверьте формат файла.")
            sys.exit(1)
        
        print(f"[{cfg.log_level}] Ключ успешно загружен!")
        if cfg.debug:
            print(f"[{cfg.log_level}] Найдено символов в ключе: {len(encrypt_map)}")
            print(f"[{cfg.log_level}] Алфавит из ключа: {alphabet}")
        
        print(f"[{cfg.log_level}] Создание {cfg.task1.key_json} на основе {cfg.task1.key_txt}.")
        save_key_json(cfg.task1.key_json, encrypt_map)
        
        if cfg.debug:
            print_key_preview(cfg.task1.key_txt)
        
        print(f"\n[{cfg.log_level}] Чтение исходного текста из {cfg.task1.input_file}")
        original_text = read_original_text(cfg.task1.input_file)
        
        if cfg.debug:
            print("Исходный текст:")
            print(original_text)
            print(f"Длина исходного текста: {len(original_text)} символов\n")
        
        encrypted_text = encrypt_polybius(original_text, encrypt_map)
        decrypted_text = decrypt_polybius(encrypted_text, encrypt_map)
        
        save_to_file(cfg.task1.output_file, encrypted_text)
        
        print(f"[{cfg.log_level}] Зашифрованный текст сохранен в {cfg.task1.output_file}")
        if cfg.debug:
            print(encrypted_text)
            print(f"\nВсего пар координат: {len(encrypted_text.split())}\n")
            
            print("Расшифрованный текст (проверка):")
            print(decrypted_text)
            print(f"Всего символов: {len(decrypted_text)}\n")
        
        if original_text == decrypted_text:
            print(f"[{cfg.log_level}] Шифрование работает корректно.")
        else:
            print(f"[{cfg.log_level}] Расшифрованный текст не совпадает с оригиналом.")
            
    except FileNotFoundError as e:
        print(f"\nОшибка: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nНепредвиденная ошибка: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
