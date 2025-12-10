import os

import numpy as np
import pandas
import pandas as pd
import torch
import random
from sklearn.model_selection import train_test_split

def get_attention_mask(nWords, token_num):
    attention_mask = []
    for text_len in nWords:
        sent = []
        for sent_len in text_len:
            sent.append([1] * sent_len + [0] * (token_num - sent_len))
        attention_mask.append(sent)
    return torch.tensor(attention_mask)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save(args, model, info):
    save_path = "./save_model/checkpoint_HHNNRM"
    # save model
    os.makedirs(save_path, exist_ok=True)
    save_dir = os.path.join(save_path, f'{args.corpus_name}.{args.model_name}')
    os.makedirs(save_dir, exist_ok=True)
    # save model
    torch.save(model.state_dict(), os.path.join(save_dir, 'pytorch_model_best.pt'))
    with open(os.path.join(save_dir, 'info.txt'), 'w') as f:
        f.write(' '.join(map(str, info)))

# 分层抽样
def split_data():
    open_path = "./data/CTRDG/CTRDG_data.csv"
    save_path = "./data/CTRDG/"
    data_set = pandas.read_csv(open_path, header=0, encoding='utf-8')
    train_df, test_df = train_test_split(data_set, test_size=0.2, random_state=0, stratify=data_set['label'])
    train_df.to_csv(save_path + "train.csv", index=False)
    test_df.to_csv(save_path + "test.csv", index=False)

def get_split_data():
    split_data()
    test_df = pd.read_csv("./data/CTRDG/test.csv")
    train_df = pd.read_csv("./data/CTRDG/train.csv")
    test_labels = test_df['label'].value_counts()
    train_labels = train_df['label'].value_counts()
    print("train: ", train_labels)
    print("test: ", test_labels)
    print("1: ", train_labels / len(train_df))
    print("2: ", test_labels / len(test_df))

def clean_data(text_data):
    pun_mask = ['，', '。', '：', '“', '！', '”', '、', '？', '—', '…', '?', '"', ';', '-', '；', ':', '）', '（', '『', '』',
                '《', '》', '‘', '’', "'", '．', '」', '【', '】', '－', '∶', '―', '〈', '〉']
    text_list = text_data.split(' ')
    text_list = [word.strip() for word in text_list if word not in pun_mask]
    text = " ".join(text_list)
    return text