import asyncio
from monitor import main_loop

if __name__ == "__main__":
    try:
        asyncio.run(main_loop(interval_seconds=30))
    except KeyboardInterrupt:
        print("\nМониторинг остановлен пользователем.")