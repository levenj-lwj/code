import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from transformers import logging, AutoTokenizer, AutoModel

from config import get_config
from data_helper import load_data
from classify_model import ClassifyModel
from model.model_layers import combined_cross_entropy_and_ordinal_loss
from util import set_seed, save


class SetUpper:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.logger.info('> creating model {}'.format(args.model_name))

        model_path = "./pretrained_models/bert-base-chinese"

        if args.model_name == 'bert':
            base_model = AutoModel.from_pretrained(model_path)
        elif args.model_name == 'roberta':
            self.tokenizer = AutoTokenizer.from_pretrained('roberta-base', add_prefix_space=True)
            base_model = AutoModel.from_pretrained('roberta-base')
        else:
            raise ValueError('unknown model')

        self.classify_model = ClassifyModel(
            base_model, args.num_classes,
            args.sent_num, args.token_num
        ).to(args.device)

        if args.device.type == 'cuda':
            self.logger.info('> cuda memory allocated: {}'.format(torch.cuda.memory_allocated(args.device.index)))
        self._print_args()

    def _print_args(self):
        self.logger.info('> training arguments:')
        for arg in vars(self.args):
            self.logger.info(f">>> {arg}: {getattr(self.args, arg)}")

    def _train(self, dataloader, criterion, sent_criterion, optimizer, scheduler):
        self.classify_model.train()
        train_loss, n_train, adjacent_corrects = 0, 0, 0
        train_ord_loss = 0
        true_label = torch.tensor([]); pre_label = torch.tensor([])
        for input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats, label in tqdm(dataloader, disable=self.args.backend, ascii='>='):
            input_ids = input_ids.to(self.args.device)
            attention_mask = attention_mask.to(self.args.device)
            token_type_ids = token_type_ids.to(self.args.device)
            text_len = text_len.to(self.args.device)
            text_feats = text_feats.to(self.args.device)
            sent_feats = sent_feats.to(self.args.device)
            label = label.to(self.args.device)
            predicts, scores = self.classify_model(input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats)
            total_loss, ord_loss = combined_cross_entropy_and_ordinal_loss(predicts, label)
            loss = criterion(predicts, label)
            loss += total_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            pre_lab = torch.argmax(predicts, dim=1)
            true_label = torch.cat([true_label, label.to('cpu')])
            pre_label = torch.cat([pre_label, pre_lab.to('cpu')])
            for i in range(len(pre_lab)):
                if pre_lab[i] == label[i] or pre_lab[i] == label[i] + 1 or pre_lab[i] == label[i] - 1:
                    adjacent_corrects += 1
            train_loss += loss.item() * label.size(0)
            train_ord_loss += ord_loss * label.size(0)
            n_train += label.size(0)

        accuracy = accuracy_score(true_label, pre_label)
        adj_acc = float(adjacent_corrects) / n_train
        weighted_f1 = f1_score(true_label, pre_label, average='weighted', zero_division=0)
        precision = precision_score(true_label, pre_label, average='weighted', zero_division=0)
        recall = recall_score(true_label, pre_label, average='weighted', zero_division=0)
        qwk = cohen_kappa_score(true_label, pre_label, weights='quadratic')
        return train_loss / n_train, train_ord_loss / n_train, accuracy, adj_acc, weighted_f1, precision, recall, qwk

    def _test(self, dataloader, criterion):
        test_loss, n_test, adjacent_corrects = 0, 0, 0
        test_ord_loss = 0
        self.classify_model.eval()
        with torch.no_grad():
            true_label = torch.tensor([]); pre_label = torch.tensor([])
            for input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats, label in tqdm(dataloader, disable=self.args.backend, ascii='>='):
                input_ids = input_ids.to(self.args.device)
                attention_mask = attention_mask.to(self.args.device)
                token_type_ids = token_type_ids.to(self.args.device)
                text_len = text_len.to(self.args.device)
                text_feats = text_feats.to(self.args.device)
                sent_feats = sent_feats.to(self.args.device)
                label = label.to(self.args.device)
                predicts, scores = self.classify_model(input_ids, attention_mask, token_type_ids, text_len, text_feats, sent_feats)
                total_loss, ord_loss = combined_cross_entropy_and_ordinal_loss(predicts, label)
                loss = criterion(predicts, label)
                loss += total_loss

                pre_lab = torch.argmax(predicts, dim=1)
                true_label = torch.cat([true_label, label.to('cpu')])
                pre_label = torch.cat([pre_label, pre_lab.to('cpu')])

                for i in range(len(pre_lab)):
                    if pre_lab[i] == label[i] or pre_lab[i] == label[i] + 1 or pre_lab[i] == label[i] - 1:
                        adjacent_corrects += 1

                # metrics
                test_loss += loss.item() * label.size(0)
                test_ord_loss += ord_loss * label.size(0)
                n_test += label.size(0)
            accuracy = accuracy_score(true_label, pre_label)
            adj_acc = float(adjacent_corrects) / n_test
            weighted_f1 = f1_score(true_label, pre_label, average='weighted', zero_division=0)
            precision = precision_score(true_label, pre_label, average='weighted', zero_division=0)
            recall = recall_score(true_label, pre_label, average='weighted', zero_division=0)
            qwk = cohen_kappa_score(true_label, pre_label, weights='quadratic')
        return test_loss / n_test, test_ord_loss / n_test, accuracy, adj_acc, weighted_f1, precision, recall, qwk

    def run(self):
        train_dataloader, test_dataloader = load_data(self.args.data_path, self.args.batch_size,
                                                      self.args.sent_num, self.args.token_num)
        _params = filter(lambda x: x.requires_grad, self.classify_model.parameters())
        criterion = nn.CrossEntropyLoss()
        sent_criterion = nn.KLDivLoss(reduction='batchmean')

        optimizer = torch.optim.AdamW(_params, lr=self.args.lr * 3, weight_decay=self.args.weight_decay)
        # 余弦退火调整学习率
        scheduler = CosineAnnealingLR(optimizer, T_max=self.args.num_epoch, eta_min=self.args.lr / 10.0, last_epoch=-1)

        l_acc, l_trloss, l_teloss, l_epo = [], [], [], []
        best_loss, best_acc = 0, 0

        for epoch in range(self.args.num_epoch):
            train_loss, train_ord_loss, train_acc, train_adj_acc, train_f1, train_p, train_r, train_qwk = self._train(train_dataloader, criterion, sent_criterion, optimizer, scheduler)
            test_loss, test_ord_loss, test_acc, test_adj_acc, test_f1, test_p, test_r, test_qwk = self._test(test_dataloader, criterion)
            l_epo.append(epoch), l_acc.append(test_acc), l_trloss.append(train_loss), l_teloss.append(test_loss)

            if test_acc > best_acc or (test_acc == best_acc and test_loss < best_loss):
                best_acc, best_loss = test_acc, test_loss
                info = [epoch + 1, test_loss, test_acc * 100, test_adj_acc * 100, test_f1 * 100,
                        test_p * 100, test_r * 100, test_qwk * 100]
                save(self.args, self.classify_model, info)

            self.logger.info(
                '{}/{} - {:.2f}%'.format(epoch + 1, self.args.num_epoch, 100 * (epoch + 1) / self.args.num_epoch))
            self.logger.info('train_set | Epoch: {:d} | Loss: {:.5f} | train_ord_loss: {:.5f} | Accuracy: {:.2f} | '
                'Adj_Acc: {:.2f} | F1: {:.2f} | Precision: {:.2f} | Recall: {:.2f} | QWK: {:.2f}'.format(
                epoch + 1, train_loss, train_ord_loss, train_acc * 100, train_adj_acc * 100,
                train_f1 * 100, train_p * 100, train_r * 100, train_qwk * 100
            ))
            self.logger.info('test_set | Epoch: {:d} | Loss: {:.5f} | test_ord_loss: {:.5f} | Accuracy: {:.2f} | '
                 'Adj_Acc: {:.2f} | F1: {:.2f} | Precision: {:.2f} | Recall: {:.2f} | QWK: {:.2f}'.format(
                epoch + 1, test_loss, test_ord_loss, test_acc * 100, test_adj_acc * 100,
                test_f1 * 100, test_p * 100, test_r * 100, test_qwk * 100
            ))
        self.logger.info('best loss: {:.4f}, best acc: {:.2f}'.format(best_loss, best_acc * 100))
        self.logger.info('log saved: {}'.format(self.args.log_name))


if __name__ == '__main__':
    logging.set_verbosity_error()
    args, logger = get_config()
    set_seed(42)
    nb = SetUpper(args, logger)
    nb.run()
