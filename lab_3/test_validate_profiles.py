from validate_profiles import PATTERNS, parse, valid

def test_ten_patterns_exist():
    assert len(PATTERNS) == 10

def test_parse_and_reject_invalid():
    records = parse(["Фамилия: Иванов","Имя: Алексей","Пол: Мужской",
        "Дата рождения: 15.03.1985","Номер телефона или email: +7 927 345 67 89",
        "Город: Москва",""])
    assert valid(records[0])
    records[0]["name"] = "alex"
    assert not valid(records[0])
