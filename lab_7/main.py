#!/usr/bin/env python3

import time
import random

def slow_number_processor():
    """
    An intentionally inefficient number processing function with multiple performance issues:
    - Nested loops where they're not needed
    - Redundant calculations
    - Poor data structure choices
    - Unnecessary function calls
    - Memory inefficient operations
    """
    
    # Generate a list of numbers (inefficiently)
    random.seed(time.time())
    numbers = [random.randint(1, 100) for _ in range(10000)]
    
    print(f"Generated {len(numbers)} numbers")
    
    total_sum = sum(numbers)
    
    print(f"Sum of all numbers: {total_sum}")
    
    unique_numbers = set(numbers)
    
    print(f"Found {len(unique_numbers)} unique numbers")
    
    # Inefficient sorting using bubble sort
    sorted_numbers = sorted(unique_numbers)
    
    print(f"Sorted unique numbers: {sorted_numbers[:10]}...")  # Show first 10
    
    # Inefficient statistical calculations
    mean = calculate_mean_slowly(sorted_numbers)
    median = calculate_median_slowly(sorted_numbers)
    
    print(f"Mean: {mean:.2f}")
    print(f"Median: {median}")
    
    # Inefficient prime number detection
    prime_count = 0
    for num in sorted_numbers:
        if is_prime_slowly(num):
            prime_count += 1
    
    print(f"Prime numbers found: {prime_count}")
    
    return sorted_numbers

def calculate_mean_slowly(numbers):
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)

def calculate_median_slowly(numbers):
    """Calculate median inefficiently"""
    
    # Inefficient median calculation
    length = len(numbers)
    if length % 2 == 0:
        return (numbers[length // 2 - 1] + numbers[length // 2]) / 2
    else:
        return numbers[length // 2]

def is_prime_slowly(n):
    """Extremely inefficient prime checking"""
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    # Inefficient: checking all numbers up to n instead of sqrt(n)
    for i in range(3, int(n ** 0.5) + 1, 2):
        if n % i == 0:
            return False
    
    return True

def string_operations_slowly():
    """Inefficient string operations for demonstration"""
    print("\nPerforming inefficient string operations...")
    
    # Inefficient string concatenation
    words = ["python", "is", "great", "for", "optimization", "practice"]
    result = " ".join(words) + " "
    
    print(f"Concatenated string: {result.strip()}")
    
    # Inefficient character counting
    from collections import Counter
    char_counts = Counter(result)
    
    print(f"Character counts: {dict(list(char_counts.items())[:5])}")  # Show first 5

if __name__ == "__main__":
    print("Starting inefficient number processing...")
    start_time = time.time()
    
    processed_numbers = slow_number_processor()
    string_operations_slowly()
    
    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.4f} seconds")
    print("This code has many optimization opportunities!")