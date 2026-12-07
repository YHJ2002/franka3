from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast
import os
from pathlib import Path

# bert-base-uncased 本地缓存路径（相对于本文件所在仓库根目录）
_REPO_ROOT = Path(__file__).resolve().parents[3]
_LOCAL_BERT = _REPO_ROOT / "bert-base-uncased"

def get_tokenlizer(text_encoder_type):
    if not isinstance(text_encoder_type, str):
        # print("text_encoder_type is not a str")
        if hasattr(text_encoder_type, "text_encoder_type"):
            text_encoder_type = text_encoder_type.text_encoder_type
        elif text_encoder_type.get("text_encoder_type", False):
            text_encoder_type = text_encoder_type.get("text_encoder_type")
        elif os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type):
            pass
        else:
            raise ValueError(
                "Unknown type of text_encoder_type: {}".format(type(text_encoder_type))
            )
    # 若请求 bert-base-uncased 且本地有缓存，优先使用本地路径
    if text_encoder_type == "bert-base-uncased" and _LOCAL_BERT.is_dir():
        text_encoder_type = str(_LOCAL_BERT)

    print("final text_encoder_type: {}".format(text_encoder_type))

    tokenizer = AutoTokenizer.from_pretrained(text_encoder_type)
    return tokenizer


def get_pretrained_language_model(text_encoder_type):
    if text_encoder_type == "bert-base-uncased":
        local = str(_LOCAL_BERT) if _LOCAL_BERT.is_dir() else text_encoder_type
        return BertModel.from_pretrained(local)
    if (os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type)):
        return BertModel.from_pretrained(text_encoder_type)
    if text_encoder_type == "roberta-base":
        return RobertaModel.from_pretrained(text_encoder_type)

    raise ValueError("Unknown text_encoder_type {}".format(text_encoder_type))
