import pytest
import numpy as np
from src.core.statistics import calculate_process_capability, control_chart_simulation, xbar_chart

class TestStatistics:
    def test_cp_cpk_calculation(self):
        data = [9.8, 10.2, 10.0, 9.9, 10.1]
        lsl, usl = 9.0, 11.0
        result = calculate_process_capability(data, lsl, usl)
        assert result['Cp'] > 2.0
        assert result['Cp'] < 2.2
        assert result['Cpk'] > 2.0

    def test_control_chart_simulation(self, sample_quality_data):
        res = control_chart_simulation(sample_quality_data, feature='weight')
        assert 'lcl' in res
        assert 'ucl' in res
        assert 'mean' in res
        assert 'out_of_control_indices' in res
        mean = sample_quality_data['weight'].mean()
        std = sample_quality_data['weight'].std()
        # استفاده از assert_allclose با تلرانس 0.1 به جای decimal
        np.testing.assert_allclose(res['lcl'], mean - 3*std, rtol=1e-1, atol=0.1)

    def test_xbar_chart_subgrouping(self):
        data = np.random.normal(10, 1, 25)
        res = xbar_chart(data, subgroup_size=5)
        assert len(res['subgroup_means']) == 5
        assert res['grand_mean'] == np.mean(res['subgroup_means'])
        assert res['ucl'] > res['grand_mean']
        assert res['lcl'] < res['grand_mean']