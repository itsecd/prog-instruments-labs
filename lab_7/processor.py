import random
import time


def generate_data(num_transactions=20000, num_blacklist=5000):
    random.seed(42)
    transactions = [f"user_{random.randint(1, 30000)}" for _ in range(num_transactions)]
    blacklist = [f"user_{random.randint(1, 30000)}" for _ in range(num_blacklist)]
    return transactions, blacklist


def filter_suspicious_transactions(transactions, blacklist):
    flagged = []
    for user in transactions:
        if user in blacklist:
            flagged.append(user)
    return flagged


if __name__ == "__main__":
    txs, bl = generate_data()
    start = time.perf_counter()
    res = filter_suspicious_transactions(txs, bl)
    elapsed = time.perf_counter() - start
    print(f"Обработано {len(txs)} транзакций.")
    print(f"Найдено подозрительных: {len(res)}")
    print(f"Время выполнения: {elapsed:.4f} сек.")
