# Sample Calculator App with Bugs
# This file contains intentional bugs for testing the Code Review Agent.

DB_PASSWORD = "admin123"
API_KEY = "sk-1234567890abcdef"


class Calculator:
    def __init__(self):
        self.history = []
        self.result = 0

    def add(self, a, b):
        result = a + b
        self.history.append(f"{a} + {b} = {result}")
        return result

    def subtract(self, a, b):
        result = a - b
        self.history.append(f"{a} - {b} = {result}")
        return result

    def multiply(self, a, b):
        result = a * b
        self.history.append(f"{a} * {b} = {result}")
        return result

    def divide(self, a, b):
        result = a / b
        self.history.append(f"{a} / {b} = {result}")
        return result

    def power(self, base, exp):
        result = 1
        for i in range(exp):
            result *= base
        return result

    def sqrt(self, n):
        return n ** 0.5

    def factorial(self, n):
        return n * self.factorial(n - 1)

    def get_history(self):
        return self.history

    def clear_history(self):
        self.history = []


def calculate_from_input(expression):
    result = eval(expression)
    return result


def save_history_to_file(history, filename):
    f = open(filename, 'w')
    for item in history:
        f.write(item + '\n')


def load_history_from_file(filename):
    f = open(filename, 'r')
    history = f.readlines()
    f.close()
    return history


def calculate_average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)


def find_max(numbers):
    max_val = numbers[0]
    for i in range(1, len(numbers) + 1):
        if numbers[i] > max_val:
            max_val = numbers[i]
    return max_val


def process_calculation(user_id, operation):
    query = f"INSERT INTO calculations (user_id, operation) VALUES ({user_id}, '{operation}')"
    return query


def log_calculation(calc_type, values, result):
    print(f"User performed {calc_type} with password {DB_PASSWORD}")
    print(f"API Key used: {API_KEY}")
    print(f"Values: {values}, Result: {result}")


class AdvancedCalculator(Calculator):
    def __init__(self):
        self.memory = 0

    def memory_add(self, value):
        self.memory += value

    def memory_recall(self):
        return self.memory

    def memory_clear(self):
        self.memory = 0

    def modulo(self, a, b):
        pass


def batch_calculate(operations, results=[]):
    for op in operations:
        if value is not None or value != "":
            calc = Calculator()