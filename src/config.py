import os

'''
this file is main config for make structure of this app and conf_ it 

'''
#strocturs

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR,"data","raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR,"data","processed")
DATA_OUTPUT_DIR = os.path.join(BASE_DIR,"data","output")
MODEL_DIR = os.path.join(BASE_DIR,"ai","model")

#power bi,s api

POWERBI_TENANT_ID = ...
POWERBI_CLIENT_ID = ...
POWERBI_CLIENT_SECRET =...
POWERBI_WORKSPACE_ID = ...
POWERBI_DATASET_NAME = ...
POWERBI_TABLE_NAME = ...

#QC parameters 

CONTROL_CHART_SIGMA = 3
LCL_UCL_ALPHA = 0.05

#clustering parameters

KMEANS_N_CLUSTERS = 3

#this parameters for transform

TRANSFORMER_CONFIG = {
    "vocab_size":100,
    "d_model":128,
    "nhead":4,
    "num_layers":2,
    "max_seq_len":50,
    "learning_rate":1e-3,
    "weight_decay":0.01,
    "epochs":100
}


