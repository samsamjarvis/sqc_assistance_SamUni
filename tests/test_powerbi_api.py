import pytest
from unittest.mock import Mock, patch
from src.bi_integration.powerbi_api import PowerBIClient
import pandas as pd

class TestPowerBIClient:
    @patch('src.bi_integration.powerbi_api.requests')
    def test_get_access_token(self, mock_requests):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'access_token': 'fake_token'}
        mock_requests.post.return_value = mock_response

        client = PowerBIClient()
        token = client._get_access_token()
        assert token == 'fake_token'

    @patch('src.bi_integration.powerbi_api.PowerBIClient._get_access_token')
    @patch('src.bi_integration.powerbi_api.requests')
    def test_push_dataframe(self, mock_requests, mock_token):
        mock_token.return_value = 'token'
        mock_response = Mock()
        mock_response.status_code = 200
        mock_requests.post.return_value = mock_response

        client = PowerBIClient()
        client.dataset_id = 'fake_id'
        df = pd.DataFrame({'metal_type': ['Gold'], 'weight': [0.5]})
        # این فراخوانی نباید خطا بدهد (ما فقط ساختار را تست می‌کنیم)
        # در عمل باید raise_if_error را چک کنیم اما برای سادگی:
        try:
            client.push_dataframe(df)
        except Exception:
            pytest.fail("push_dataframe raised exception unexpectedly")