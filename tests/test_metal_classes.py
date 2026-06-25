import pytest
from src.core.metal_classes import Gold, Platinum, Palladium

class TestMetalClasses:
    def test_gold_creation(self):
        gold = Gold(0.5, 0.999, 19.3, 10, 5, 0.5, 2)
        assert gold.get_metal_type() == "Gold"
        assert gold.weight == 0.5
        assert gold.purity == 0.999
        # نام صحیح متد to_feature_list (در کلاس پایه تعریف شده است)
        assert len(gold.to_feature_list()) == 7   # ← باید با نام صحیح باشد

    def test_platinum_creation(self):
        plat = Platinum(0.7, 0.995, 21.4, 9, 4, 0.6, 3)
        assert plat.get_metal_type() == "Platinum"
        assert plat.density == 21.4

    def test_palladium_creation(self):
        pall = Palladium(0.4, 0.999, 12.0, 8, 3, 0.4, 4)
        assert pall.get_metal_type() == "Palladium"
        assert pall.surface_defects == 4

    def test_inheritance(self):
        gold = Gold(0.5, 0.999, 19.3, 10, 5, 0.5, 2)
        assert isinstance(gold, Gold)
        from src.core.metal_classes import PreciousMetal
        assert isinstance(gold, PreciousMetal)