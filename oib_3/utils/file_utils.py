import os
from typing import Dict, Any


class FileManager:
    """Управление файловыми операциями."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Инициализирует менеджер файлов и создает директорию для ключей.
        
        Args:
            config (Dict[str, Any]): конфигурация
        """
        paths = config.get('paths')
        if paths is None:
            raise KeyError("Секция 'paths' не найдена")
        
        self._keys_dir = paths.get('keys_directory')
        if self._keys_dir is None:
            raise KeyError("Параметр 'keys_directory' не найден")
        
        os.makedirs(self._keys_dir, exist_ok=True)
        self._paths = paths
    
    def read_text(self, filepath: str) -> str:
        """
        Читает содержимое файла в текстовом режиме.
        
        Args:
            filepath (str): путь к файлу
        
        Returns:
            str: содержимое файла
        """
        if not filepath:
            raise ValueError("Путь к файлу не может быть пустым")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    
    def read_bytes(self, filepath: str) -> bytes:
        """
        Читает содержимое файла в бинарном режиме.
        
        Args:
            filepath (str): путь к файлу
        
        Returns:
            bytes: содержимое файла
        """
        if not filepath:
            raise ValueError("Путь к файлу не может быть пустым")
        
        with open(filepath, 'rb') as f:
            return f.read()
    
    def write_text(self, filepath: str, data: str) -> None:
        """
        Записывает текстовые данные в файл.
        
        Args:
            filepath (str): путь к файлу
            data (str): данные
        """
        if not filepath:
            raise ValueError("Путь к файлу не может быть пустым")
        
        if data is None:
            raise ValueError("Нет данных для записи")
        
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(data)
    
    def write_bytes(self, filepath: str, data: bytes) -> None:
        """
        Записывает бинарные данные в файл.
        
        Args:
            filepath (str): путь к файлу
            data (bytes): данные
        """
        if not filepath:
            raise ValueError("Путь к файлу не может быть пустым")
        
        if data is None:
            raise ValueError("Нет данных для записи")
        
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            f.write(data)
    
    def file_exists(self, filepath: str) -> bool:
        """
        Проверяет существование файла по указанному пути.
        
        Args:
            filepath (str): путь к файлу
        
        Returns:
            bool: True если существует
        """
        if not filepath:
            return False
        return os.path.exists(filepath)
    
    def get_path(self, key: str) -> str:
        """
        Возвращает полный путь к файлу, объединяя keys_directory с именем файла.
        
        Args:
            key (str): ключ в секции 'paths'
        
        Returns:
            str: полный путь
        """
        filename = self._paths.get(key)
        if filename is None:
            raise KeyError(f"Параметр '{key}' не найден")
        if not filename:
            raise ValueError(f"Путь для ключа '{key}' пуст")
        
        return os.path.join(self._keys_dir, filename)
