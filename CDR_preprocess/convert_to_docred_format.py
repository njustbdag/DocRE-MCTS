from tqdm import tqdm
import ujson as json
import os
import pickle
import random
import numpy as np
import argparse
from transformers import AutoConfig, AutoModel, AutoTokenizer
import copy

cdr_rel2id = {'1:NR:2': 0, '1:CID:2': 1}
gda_rel2id = {'1:NR:2': 0, '1:GDA:2': 1}


def chunks(l, n):
    res = []
    for i in range(0, len(l), n):
        assert len(l[i:i + n]) == n
        res += [l[i:i + n]]
    return res


def read_cdr(file_in, save_file, tokenizer, max_seq_length=1024):
    pmids = set()
    features = []
    samples = []
    maxlen = 0
    with open(file_in, 'r') as infile:
        lines = infile.readlines()
        for i_l, line in enumerate(tqdm(lines)):
            line = line.rstrip().split('\t')
            pmid = line[0]

            if pmid not in pmids:
                pmids.add(pmid)
                text = line[1]
                prs = chunks(line[2:], 17)

                ent2idx = {}
                train_triples = {}

                entity_pos = set()
                # 记录实体位置
                for p in prs:
                    es = list(map(int, p[8].split(':')))
                    ed = list(map(int, p[9].split(':')))
                    tpy = p[7]

                    for start, end in zip(es, ed):
                        entity_pos.add((start, end, tpy))

                    es = list(map(int, p[14].split(':')))
                    ed = list(map(int, p[15].split(':')))
                    tpy = p[13]
                    for start, end in zip(es, ed):
                        entity_pos.add((start, end, tpy))

                sents = [t.split(' ') for t in text.split('|')]


                sents_text = list(map(lambda words: " ".join(map(str, words)), sents))
                paragraph = " ".join(map(str, sents_text))
                sents_ = copy.deepcopy(sents)

                entity_pos = []
                for p in prs:

                    if p[0] == "not_include":
                        continue
                    if p[1] == "L2R":
                        h_id, t_id = p[5], p[11]
                        h_start, t_start = p[8], p[14]
                        h_end, t_end = p[9], p[15]
                        h_type = p[7]
                        t_type = p[13]
                        h_name = p[6]
                        t_name = p[12]
                        h_sent_id = p[10]
                        t_sent_id = p[16]
                    else:
                        t_id, h_id = p[5], p[11]
                        t_start, h_start = p[8], p[14]
                        t_end, h_end = p[9], p[15]
                        h_type = p[13]
                        t_type = p[7]
                        h_name = p[12]
                        t_name = p[6]
                        h_sent_id = p[16]
                        t_sent_id = p[10]
                    h_name = h_name.split('|')
                    t_name = t_name.split('|')
                    h_sent_id = h_sent_id.split(':')
                    t_sent_id = t_sent_id.split(':')
                    h_start = list(map(int, h_start.split(':')))
                    h_end = list(map(int, h_end.split(':')))
                    t_start = list(map(int, t_start.split(':')))
                    t_end = list(map(int, t_end.split(':')))

                    if h_id not in ent2idx:
                        ent2idx[h_id] = len(ent2idx)
                        entity_pos.append([(*pair, h_type, h_sent_id[i], h_name[i]) for i, pair in enumerate(zip(h_start, h_end))])
                    if t_id not in ent2idx:
                        ent2idx[t_id] = len(ent2idx)
                        entity_pos.append([(*pair, t_type, t_sent_id[i], t_name[i]) for i, pair in enumerate(zip(t_start, t_end))])
                    h_id, t_id = ent2idx[h_id], ent2idx[t_id]

                    r = cdr_rel2id[p[0]]
                    if (h_id, t_id) not in train_triples:
                        train_triples[(h_id, t_id)] = [{'relation': r}]
                    else:
                        train_triples[(h_id, t_id)].append({'relation': r})

                relations, hts = [], []
                for h, t in train_triples.keys():
                    relation = [0] * len(cdr_rel2id)
                    for mention in train_triples[h, t]:
                        relation[mention["relation"]] = 1
                    relations.append(relation)
                    hts.append([h, t])

            maxlen = max(maxlen, len(sents))
            sents = sents[:max_seq_length - 2]

            labels = []
            vertexSet = []
            for ent_pos in entity_pos:
                each_entity = []
                for ent in ent_pos:
                    print(ent)
                    each_mention = {}
                    each_mention['pos'] = ent[:2]
                    each_mention['type'] = ent[2]
                    each_mention['sent_id'] = ent[3]
                    each_mention['name'] = ent[4]
                    each_entity.append(each_mention)
                vertexSet.append(each_entity)
            for label, ht in zip(relations, hts):
                rel_tri = {}
                rel_tri['h'] = ht[0]
                rel_tri['t'] = ht[1]
                rel_tri['evidence'] = []
                if label == [0, 1]:
                    rel_tri['r'] = 1
                else:
                    rel_tri['r'] = 0
                labels.append(rel_tri)
            if len(hts) > 0:
                feature = {
                           'entity_pos': entity_pos,
                           'labels': relations,
                           'hts': hts,
                           'title': pmid,
                           }
                sample = {"vertexSet": vertexSet,
                          "title": pmid,
                          "labels": labels,
                          "sents": sents_,
                          "sents_text": sents_text,
                          "paragraph": paragraph}
                features.append(feature)
                samples.append(sample)
    print("Number of documents: {}.".format(len(features)))
    print("Max document length: {}.".format(maxlen))

    with open(save_file, 'w', encoding='utf-8') as fw:
        json.dump(samples, fw)
    print('finish reading {} and save preprocessed data to {}.'.format(file_in, save_file))

    return features

def main(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
    )
    train_features = read_cdr(args.train_file,'./train_cache.json', tokenizer, max_seq_length=args.max_seq_length)
    dev_features = read_cdr(args.dev_file,'./dev_cache.json', tokenizer, max_seq_length=args.max_seq_length)
    test_features = read_cdr(args.test_file,'./test_cache.json', tokenizer, max_seq_length=args.max_seq_length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--max_seq_length", default=1024, type=int)
    parser.add_argument("--model_name_or_path", default="../scibert_scivocab_cased", type=str)
    parser.add_argument('--train_file', type=str, default="../CDR/processed/train_filter.data")
    parser.add_argument('--dev_file', type=str, default="../CDR/processed/dev_filter.data")
    parser.add_argument('--test_file', type=str, default="../CDR/processed/test_filter.data")

    args = parser.parse_args()

    main(args)