import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils import data
from tqdm import tqdm
from transformers import AutoTokenizer


def tokenize(lines, token='word'):
    """将文本行拆分为单词或字符词元"""
    if token == 'word':
        lines_list = []
        for line in lines:
            word_list = line.split()
            lines_list.append(word_list)
        return lines_list
    elif token == 'char':
        lines_list = []
        for line in lines:
            char_list = list(''.join(line.split()))
            lines_list.append(char_list)
        return lines_list
    else:
        print('错误：未知词元类型：' + token)

def split_sentences(text_data, separator):
    """将文本行拆分为句子"""
    text_list = []
    for text in text_data:
        sent_list = text.split(separator)
        text_list.append(sent_list)
    return text_list

def sent_truncate_pad(text, sent_num, token_num):
    """截断或填充文本句子"""
    valid_len = len(text)
    if valid_len > sent_num:
        return text[:sent_num], sent_num
    return text + [[0] * token_num] * (sent_num - len(text)), valid_len

def get_all_feats(df):
    return df.iloc[:, 3:].values.tolist()

def torchtext(texts_split, sent_num, token_num):
    model_path = "./pretrained_models/bert-base-chinese"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    input_ids = []
    attention_mask = []
    token_type_ids = []
    textsSent_valid_len = []
    for text in texts_split:
        ids = []
        mask = []
        type_ids = []
        for sent in text:
            input_encoded = tokenizer(
                sent, padding='max_length',
                truncation=True, max_length=token_num,
                is_split_into_words=True,
                add_special_tokens=True,
            )
            ids.append(input_encoded['input_ids'])
            mask.append(input_encoded['attention_mask'])
            type_ids.append(input_encoded['token_type_ids'])
        if len(ids) < sent_num:
            ids += [[0] * token_num] * (sent_num - len(ids))
            mask += [[0] * token_num] * (sent_num - len(mask))
            type_ids += [[0] * token_num] * (sent_num - len(type_ids))
        else:
            ids = ids[:sent_num]
            mask = mask[:sent_num]
            type_ids = type_ids[:sent_num]
        input_ids.append(ids)
        attention_mask.append(mask)
        token_type_ids.append(type_ids)
        textsSent_valid_len.append(len(text))
    return input_ids, attention_mask, token_type_ids, textsSent_valid_len

def load_array(data_arrays, batch_size, is_train=True):
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)

def load_data(data_path, batch_size, sent_num, token_num):
    train_data = pd.read_csv(data_path + 'train.csv')
    test_data = pd.read_csv(data_path + 'test.csv')

    train_texts_split = []
    for text in split_sentences(train_data['del_pun'], ' <_sentence_separator_> '):
        train_texts_split.append(tokenize(text, token='char'))

    test_texts_split = []
    for text in split_sentences(test_data['del_pun'], ' <_sentence_separator_> '):
        test_texts_split.append(tokenize(text, token='char'))

    train_input_ids, train_attention_mask, train_token_type_ids, train_textsToken_valid_len = (
        torchtext(train_texts_split, sent_num, token_num))

    train_all_features = get_all_feats(train_data)
    train_sent_feats = np.load(data_path + "train.npy")

    test_input_ids, test_attention_mask, test_token_type_ids, test_textsToken_valid_len = (
        torchtext(test_texts_split, sent_num, token_num))

    test_all_features = get_all_feats(test_data)
    test_sent_feats = np.load(data_path + "test.npy")

    train_iter = load_array((torch.tensor(train_input_ids),
                             torch.tensor(train_attention_mask),
                             torch.tensor(train_token_type_ids),
                             torch.tensor(train_textsToken_valid_len),
                             torch.tensor(train_all_features, dtype=torch.float32),
                             torch.tensor(train_sent_feats, dtype=torch.float32),
                             torch.tensor(train_data['label'].to_numpy())), batch_size, is_train=True)
    test_iter = load_array((torch.tensor(test_input_ids),
                            torch.tensor(test_attention_mask),
                            torch.tensor(test_token_type_ids),
                            torch.tensor(test_textsToken_valid_len),
                            torch.tensor(test_all_features, dtype=torch.float32),
                            torch.tensor(test_sent_feats, dtype=torch.float32),
                            torch.tensor(test_data['label'].to_numpy())), batch_size, is_train=False)
    return train_iter, test_iter