import requests
import pandas as pd
import numpy as np
from msal import ConfidentialClientApplication
from src.config import POWERBI_TENANT_ID, POWERBI_CLIENT_ID, POWERBI_CLIENT_SECRET, POWERBI_WORKSPACE_ID, POWERBI_DATASET_NAME, POWERBI_TABLE_NAME
from src.utils.helpers import setup_logger

logger = setup_logger("PowerBI_API")

class PowerBIClient:
    def __init__(self):
        self.tenant_id = POWERBI_TENANT_ID
        self.client_id = POWERBI_CLIENT_ID
        self.client_secret = POWERBI_CLIENT_SECRET
        self.workspace_id = POWERBI_WORKSPACE_ID
        self.dataset_name = POWERBI_DATASET_NAME
        self.table_name = POWERBI_TABLE_NAME
        self.access_token = None
        self.dataset_id = None
        self._setup_auth()

    def _setup_auth(self):
        authority = f"https://login.microsoftonline.com/{self.tenant_id}"
        app = ConfidentialClientApplication(
            client_id=self.client_id,
            authority=authority,
            client_credential=self.client_secret
        )
        scope = ["https://analysis.windows.net/powerbi/api/.default"]
        result = app.acquire_token_for_client(scopes=scope)
        if "access_token" in result:
            self.access_token = result["access_token"]
            logger.info("Power BI access token obtained")
        else:
            raise Exception(f"Failed to get token: {result.get('error_description')}")

    def _get_headers(self):
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json"
        }

    def create_or_get_dataset(self):
        headers = self._get_headers()
        url = f"https://api.powerbi.com/v1.0/myorg/groups/{self.workspace_id}/datasets"
        # Check if dataset exists
        resp = requests.get(url, headers=headers)
        if resp.status_code == 200:
            datasets = resp.json().get("value", [])
            for ds in datasets:
                if ds["name"] == self.dataset_name:
                    self.dataset_id = ds["id"]
                    logger.info(f"Dataset '{self.dataset_name}' already exists with id {self.dataset_id}")
                    return self.dataset_id

        # Create dataset if not exists
        columns = [
            {"name": "metal_type", "dataType": "String"},
            {"name": "weight", "dataType": "Double"},
            {"name": "purity", "dataType": "Double"},
            {"name": "density", "dataType": "Double"},
            {"name": "length", "dataType": "Double"},
            {"name": "width", "dataType": "Double"},
            {"name": "thickness", "dataType": "Double"},
            {"name": "surface_defects", "dataType": "Int64"}
        ]
        payload = {
            "name": self.dataset_name,
            "tables": [{"name": self.table_name, "columns": columns}],
            "defaultMode": "Push"
        }
        resp = requests.post(url, headers=headers, json=payload)
        if resp.status_code in (200, 201):
            ds_info = resp.json()
            self.dataset_id = ds_info["id"]
            logger.info(f"Dataset '{self.dataset_name}' created with id {self.dataset_id}")
            return self.dataset_id
        else:
            raise Exception(f"Failed to create dataset: {resp.status_code} - {resp.text}")

    def push_dataframe(self, df: pd.DataFrame):
        if df.empty:
            logger.warning("DataFrame is empty, nothing to push")
            return
        if not self.dataset_id:
            self.create_or_get_dataset()
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if pd.isna(v):
                    rec[k] = None
                elif isinstance(v, (np.int64, np.int32)):
                    rec[k] = int(v)
                elif isinstance(v, (np.float64, np.float32)):
                    rec[k] = float(v)
        payload = {"rows": records}
        url = f"https://api.powerbi.com/v1.0/myorg/groups/{self.workspace_id}/datasets/{self.dataset_id}/tables/{self.table_name}/rows"
        headers = self._get_headers()
        resp = requests.post(url, headers=headers, json=payload)
        if resp.status_code == 200:
            logger.info(f"Successfully pushed {len(records)} rows to Power BI")
        else:
            raise Exception(f"Failed to push data: {resp.status_code} - {resp.text}")