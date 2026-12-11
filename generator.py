import random

def generate_bits(n=128):
    """Генерирует строку из n битов (0/1)"""
    return "".join(str(random.randint(0, 1)) for _ in range(n))

def write_to_file(filename, content):
    """Записывает контент в файл"""
    with open(filename, "w") as f:
        f.write(content)