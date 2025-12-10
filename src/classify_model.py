import torch
from torch import nn
from torch.nn import LayerNorm

from sent_layer import SentLayer
from model.model_layers import FeatureFusion, TIFVector


class ClassifyModel(nn.Module):
    def __init__(self, base_model, num_classes, sent_num, token_num):
        super(ClassifyModel, self).__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.sent_num = sent_num
        self.token_num = token_num

        self.sentLayer = SentLayer(input_size=128, feats_dim=41, hidden_dim=768, sent_num=sent_num)  # CLT, CMER: 50, CTRDG: 15
        self.feat_fusion = FeatureFusion(feat_dim=128)
        self.norm = LayerNorm(128)

        self.af_dim_transform = nn.Linear(277, 128)
        self.nnf_dim_transform = nn.Linear(128, 128)
        self.dual_feature_transform = nn.Linear(128, 128)

        self.linear = nn.Linear(768 * sent_num, 128)
        self.tif = TIFVector(dim=128)

        self.classifier = nn.Linear(in_features=128, out_features=num_classes)
        self.score_head = nn.Linear(128, 1)
        self.softmax = nn.Softmax(dim=1)
        self.set_params()

    def set_params(self):
        encoder_layers = self.base_model.encoder.layer
        for i in range(len(encoder_layers) - 2):
            for param in encoder_layers[i].parameters():
                param.requires_grad = False

    def extract_features(self, input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats):
        text_num, sent_num, token_num = input_ids.size()

        input_ids = input_ids.view(-1, input_ids.size(2))
        attention_mask = attention_mask.view(-1, attention_mask.size(2))
        token_type_ids = token_type_ids.view(-1, token_type_ids.size(2))

        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        cls_tokens = outputs.last_hidden_state[:, 0, :]
        last_tokens = cls_tokens.reshape(text_num, sent_num, -1)
        pro_feats = self.linear(last_tokens.reshape(text_num, -1))

        sents_feats, text_vec = self.sentLayer(last_tokens, text_len, sent_feats)

        sents_feats = self.nnf_dim_transform(sents_feats)
        text_feats = self.af_dim_transform(text_feats)
        text_feats = self.norm(text_feats)
        sents_feats = self.dual_feature_transform(sents_feats)
        text_feats = self.dual_feature_transform(text_feats)
        mix_feats = self.feat_fusion(sents_feats, text_feats) + text_vec

        fused_vec = self.feat_fusion(pro_feats, mix_feats) + mix_feats
        fused_vec = self.classifier(fused_vec)
        predicts = self.softmax(fused_vec)
        return fused_vec, mix_feats, text_vec, predicts

    def forward(self, input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats):
        text_num, sent_num, token_num = input_ids.size()

        input_ids = input_ids.view(-1, input_ids.size(2))
        attention_mask = attention_mask.view(-1, attention_mask.size(2))
        token_type_ids = token_type_ids.view(-1, token_type_ids.size(2))

        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        cls_tokens = outputs.last_hidden_state[:, 0, :]
        last_tokens = cls_tokens.reshape(text_num, sent_num, -1)
        pro_feats = self.linear(last_tokens.reshape(text_num, -1))

        sents_feats, text_vec = self.sentLayer(last_tokens, text_len, sent_feats)

        sents_feats = self.nnf_dim_transform(sents_feats)
        text_feats = self.af_dim_transform(text_feats)
        text_feats = self.norm(text_feats)
        sents_feats = self.dual_feature_transform(sents_feats)
        text_feats = self.dual_feature_transform(text_feats)
        mix_feats = self.feat_fusion(sents_feats, text_feats) + text_vec
        fused_vec = self.feat_fusion(pro_feats, mix_feats) + mix_feats
        predicts = self.classifier(fused_vec)
        scores = self.score_head(fused_vec).squeeze(-1)
        return predicts, scores