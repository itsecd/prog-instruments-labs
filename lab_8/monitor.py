import asyncio
import aiohttp
import aiosqlite
import csv
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)

DB_NAME = "uptime.db"

async def init_db():
    """Инициализация базы данных SQLite."""
    async with aiosqlite.connect(DB_NAME) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT,
                status_code INTEGER,
                response_time REAL,
                timestamp TEXT,
                error TEXT
            )
        """)
        await db.commit()
    logging.info("База данных инициализирована.")

async def check_site(session: aiohttp.ClientSession, url: str):
    """Асинхронная проверка одного сайта."""
    start_time = asyncio.get_event_loop().time()
    status_code = None
    error_msg = None

    try:
        async with session.get(url, timeout=5, allow_redirects=True) as response:
            status_code = response.status
            await response.read() 
    except asyncio.TimeoutError:
        error_msg = "Timeout"
    except aiohttp.ClientError as e:
        error_msg = f"Client Error: {type(e).__name__}"
    except Exception as e:
        error_msg = str(e)
    finally:
        elapsed = asyncio.get_event_loop().time() - start_time
        elapsed_ms = round(elapsed * 1000, 2)
        
        if error_msg:
            logging.warning(f"❌ {url} | Ошибка: {error_msg} ({elapsed_ms} ms)")
        else:
            logging.info(f"✅ {url} | Status: {status_code} ({elapsed_ms} ms)")
            
    return {
            "url": url,
            "status_code": status_code,
            "response_time": elapsed_ms,
            "timestamp": datetime.now().isoformat(),
            "error": error_msg
        }

async def save_results(results: list):
    """Асинхронное сохранение результатов в БД."""
    async with aiosqlite.connect(DB_NAME) as db:
        await db.executemany(
            "INSERT INTO checks (url, status_code, response_time, timestamp, error) VALUES (?, ?, ?, ?, ?)",
            [(r["url"], r["status_code"], r["response_time"], r["timestamp"], r["error"]) for r in results]
        )
        await db.commit()
    logging.info(f"💾 Сохранено {len(results)} записей в БД.")

async def run_check_cycle(urls: list):
    """Один цикл проверки всех сайтов."""
    logging.info(f"--- Начинаю проверку {len(urls)} сайтов ---")
    
    connector = aiohttp.TCPConnector(limit=50) 
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [check_site(session, url) for url in urls]
        results = await asyncio.gather(*tasks)
    
    await save_results(results)
    logging.info("--- Цикл проверки завершен ---\n")

async def main_loop(interval_seconds: int = 60):
    """Бесконечный цикл мониторинга."""
    urls = []
    with open("sites.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            urls.append(row["url"].strip())
            
    logging.info(f"Загружено {len(urls)} URL из sites.csv")
    
    await init_db()
    
    while True:
        await run_check_cycle(urls)
        logging.info(f"Сплю {interval_seconds} секунд до следующей проверки...")
        await asyncio.sleep(interval_seconds)