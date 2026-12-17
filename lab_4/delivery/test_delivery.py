import pytest
from delivery import analyze


@pytest.mark.parametrize(
    "zone,grams,express,total",
    [("city", 1000, 0, 130), ("region", 1001, 1, 520), ("city", 1, 1, 280)],
)
def test_tariff(zone, grams, express, total):
    assert (
        analyze([dict(zone=zone, grams=grams, express=express)])[0]["rubles"] == total
    )
