import timeit
import cProfile
import pstats
import io
import statistics
from lab_1 import create_key, create_full_alphabet, create_polybius, polybius_cipher, decryption

ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя. ,"
KEY = "секретныйключ"
TEXT = "шифр полибия очень интересный алгоритм. " * 10000

def get_codes():
    key_chars = create_key(KEY)
    full_alpha = create_full_alphabet(ALPHABET, key_chars)
    return create_polybius(full_alpha)

def run_all():
    codes = get_codes()
    encrypted = polybius_cipher(TEXT, codes)
    decrypted = decryption(codes, encrypted)
    return encrypted, decrypted

if __name__ == "__main__":
    codes = get_codes()
    encrypted = polybius_cipher(TEXT, codes)
    
    print("=== C_PROFILE ===")
    pr = cProfile.Profile()
    pr.enable()
    run_all()
    pr.disable()
    
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats(pstats.SortKey.TIME)
    ps.print_stats(10)
    print(s.getvalue())

    print("=== TIMEIT ===")
    enc_times = timeit.repeat(lambda: polybius_cipher(TEXT, codes), number=1, repeat=7)
    dec_times = timeit.repeat(lambda: decryption(codes, encrypted), number=1, repeat=7)
    
    print(f"Медианное время шифрования (7 запусков): {statistics.median(enc_times):.4f} с")
    print(f"Медианное время дешифрования (7 запусков): {statistics.median(dec_times):.4f} с")