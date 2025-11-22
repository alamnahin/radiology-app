from yacs.config import CfgNode as CN

_C = CN()

# Data settings
_C.DATA = CN()
_C.DATA.PAD_IDX = 0
_C.DATA.SOS_IDX = 2
_C.DATA.EOS_IDX = 3

# Model settings
_C.MODEL = CN()
_C.MODEL.NAME = "resnet_lstm_generation"
_C.MODEL.ENCODER_DIM = 2048
_C.MODEL.EMBED_DIM = 300
_C.MODEL.LSTM_HIDDEN_DIM = 512
_C.MODEL.ATTENTION_DIM = 256
_C.MODEL.DROPOUT = 0.1

# System settings
_C.DEVICE = "cpu"

def get_cfg_defaults():
  return _C.clone()