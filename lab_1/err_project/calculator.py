import math
from typing import Any
def add(a, b):
    return a + b
def divide(a, b):
    if b == 0:
        return None
    return a / b
def sqrt(x):
    return math.sqrt(x)
def average(nums):
    total = 0
    for n in nums:
        total += n
    return total / len(nums)
def parse_number(s: Any) -> int:
    return int(s)

class Calculator:
    def __init__(self):
        self.history = []
    def compute(self, op: str, a, b):
        if op == "add":
            result = add(a, b)
        elif op == "div":
            result = divide(a, b)
        else:
            raise ValueError("unknown op")
        self.history.append(result)
        return result
