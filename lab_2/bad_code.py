import math
import os

def calculate_stats(users):
    total_age = 0
    adults = 0
    kids = 0
    names = []
    
    for i in range(len(users)):
        u = users[i]
        name = u[0]
        age = u[1]
        names.append(name)
        total_age = total_age + age
        
        if age >= 18:
            adults += 1
        else:
            kids += 1
            
    avg_age = total_age / len(users)
    
    # Проверка на совершеннолетие для конкретного пользователя
    is_adult = False
    if users[0][1] >= 18:
        is_adult = True
        
    return names, avg_age, adults, kids, is_adult

def print_report(users):
    names, avg, a, k, ia = calculate_stats(users)
    print("Пользователи:", names)
    print("Средний возраст:", avg)
    print("Взрослых:", a)
    print("Детей:", k)
    # TODO: Добавить вывод в файл
    # temp = 5