import argparse
import utils

ALPHABET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ "
ALPHABET_LEN = len(ALPHABET)

def encode_char(char: str, key_char: str) -> str:
    """Зашифровывает один символ."""
    char_upper = char.upper()
    if char_upper not in ALPHABET:
        return ""
    
    char_idx = ALPHABET.index(char_upper)
    key_idx = ALPHABET.index(key_char.upper())
    return ALPHABET[(char_idx + key_idx) % ALPHABET_LEN]


def decode_char(char: str, key_char: str) -> str:
    """Расшифровывает один символ."""
    char_upper = char.upper()
    if char_upper not in ALPHABET:
        return ""
    
    char_idx = ALPHABET.index(char_upper)
    key_idx = ALPHABET.index(key_char.upper())
    return ALPHABET[(char_idx - key_idx) % ALPHABET_LEN]


def process_text(text: str, key: str, mode: str = "encode") -> str:
    """Общая бизнес-логика обхода текста с однократным выбором стратегии."""
    if mode == "encode":
        transform_func = encode_char
    elif mode == "decode":
        transform_func = decode_char
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    result_text = []
    key_counter = 0
    key_len = len(key)

    for char in text:
        current_key_char = key[key_counter % key_len]
        transformed_char = transform_func(char, current_key_char)

        if transformed_char:
            result_text.append(transformed_char)
            key_counter += 1

    return "".join(result_text)


def parse_arguments():
    """
    Получение аргументов командной строки.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("filename_text", type=str, help="Файл с исходным текстом")
    parser.add_argument("filename_key", type=str, help="Файл с ключом")
    parser.add_argument("filename_text_output", type=str, help="Файл для записи результата")
    return parser.parse_args()


def main():
    args = parse_arguments()

    key = utils.read_file(args.filename_key).strip()
    text = utils.read_file(args.filename_text)
    
    encoded_text = process_text(text, key, mode="encode")

    # decrypted_text = process_text(encoded_text, key, mode="decode")
    
    utils.write_file(args.filename_text_output,encoded_text)


if __name__ == "__main__":
    main()
