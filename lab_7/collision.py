import hashlib
import random
import string
from tqdm import tqdm
import auth
import auth_no_salt

# Отключаем фоновый поток мониторинга tqdm для снижения накладных расходов CPU и RAM
tqdm.monitor_interval = 0

_ALPHABET_BYTES = (string.ascii_lowercase + string.digits).encode("ascii")  # 36 символов
# 36 * 7 = 252: равномерное отображение байтов 0..251 на алфавит без смещения (modulo bias)
_CHAR_TABLE = (_ALPHABET_BYTES * 7).ljust(256, b"\x00")
_CHAR_DELETE = bytes(range(252, 256))

# 3 * 85 = 255: равномерное отображение байтов 0..254 на длины пароля (4, 5, 6)
_LEN_TABLE = (b"\x04\x05\x06" * 85).ljust(256, b"\x00")
_LEN_DELETE = b"\xff"

_SHA256 = hashlib.sha256
_NO_SALT_BATCH_SIZE = 500


def generate_candidate_batch(count: int) -> tuple[bytes, bytes]:
    """
    Пакетно генерирует длины (4..6) и пул случайных ASCII-символов [a-z0-9] на уровне байтов.
    """
    lengths = b""
    while len(lengths) < count:
        raw_len = random.randbytes(count - len(lengths) + 8)
        lengths += raw_len.translate(_LEN_TABLE, _LEN_DELETE)
    lengths = lengths[:count]

    total_chars = count * 6
    pool = b""
    while len(pool) < total_chars:
        raw_chars = random.randbytes(total_chars - len(pool) + 128)
        pool += raw_chars.translate(_CHAR_TABLE, _CHAR_DELETE)

    return lengths, pool


def search_batch_no_salt(count: int, target_digest: bytes | None) -> tuple[str | None, int, str]:
    """
    Проверяет пакет случайных кандидатов по сырому 32-байтному SHA-256 дайджесту.
    Возвращает (найденный_пароль, выполнено_попыток, последний_кандидат).
    """
    lengths, pool = generate_candidate_batch(count)
    sha256 = _SHA256
    pos = 0
    candidate_bytes = b""

    if target_digest is None:
        last_len = lengths[-1]
        last_pos = sum(lengths[:-1])
        return None, count, pool[last_pos:last_pos + last_len].decode("ascii")

    for attempt_idx, length in enumerate(lengths, 1):
        candidate_bytes = pool[pos:pos + length]
        pos += length
        if sha256(candidate_bytes).digest() == target_digest:
            found = candidate_bytes.decode("ascii")
            return found, attempt_idx, found

    return None, count, candidate_bytes.decode("ascii")


def run_collision_brute(username: str, data: dict):
    """
    Функция случайного подбора коллизии с визуализацией через tqdm
    """
    stored_hash = data.get(username)
    if not stored_hash:
        print(f"Пользователь {username} не найден для подбора коллизии.")
        return

    if not isinstance(stored_hash, str):
        print(f"Ошибка: Данные хэша для {username} повреждены или имеют неверный формат.")
        return

    is_no_salt = len(stored_hash) == 64

    if is_no_salt:
        print(f"Запуск случайного подбора коллизии (БЕЗ СОЛИ) для пользователя {username}...")
        max_attempts = 10000
    else:
        print(f"Запуск случайного подбора коллизии (С СОЛЬЮ) для пользователя {username}...")
        max_attempts = 500

    found_password = None

    try:
        with tqdm(total=max_attempts, desc="Подбор коллизии", unit=" попытка", mininterval=0.1) as pbar:
            if is_no_salt:
                target_digest = auth_no_salt.parse_stored_hash_no_salt(stored_hash)
                for start in range(0, max_attempts, _NO_SALT_BATCH_SIZE):
                    step = min(_NO_SALT_BATCH_SIZE, max_attempts - start)
                    found_password, done, last_candidate = search_batch_no_salt(step, target_digest)
                    pbar.set_postfix_str(f"current={last_candidate}", refresh=False)
                    pbar.update(done)
                    if found_password is not None:
                        break
            else:
                lengths, pool = generate_candidate_batch(max_attempts)
                pos = 0
                for length in lengths:
                    candidate = pool[pos:pos + length].decode("ascii")
                    pos += length
                    pbar.set_postfix_str(f"current={candidate}", refresh=False)
                    if auth.check_password(candidate, stored_hash):
                        found_password = candidate
                        pbar.update(1)
                        break
                    pbar.update(1)
    except Exception as e:
        print(f"\nОшибка во время выполнения брутфорса: {e}")
        return

    if found_password:
        print(f"[УСПЕХ] Коллизия найдена случайным перебором: '{found_password}'")
    else:
        print(f"[FAIL] За {max_attempts} случайных генераций совпадений не найдено.")