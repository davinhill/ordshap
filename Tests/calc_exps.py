import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns

os.chdir(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append('./')
from shared_utils import utils
from Tests.test_models import *


############################
# ARGS

from argparse import ArgumentParser
parser = ArgumentParser(description='AUC Experiment')

parser.add_argument('--explainer', type=str, default = 'ordshapsampling')
parser.add_argument('--pretrained_model', type=str, default = 'bert_mimiciii')
parser.add_argument('--task', type=str, default = 'mortality')
parser.add_argument('--n_perm_samples', type=int, default = 100)
parser.add_argument('--n_samples', type=int, default = 25)
parser.add_argument('--start_idx', type=int, default = 175)
parser.add_argument('--save_path', type=str, default = './Files/results/saved_explanations')
parser.add_argument('--random_seed', type=int, default = 0)
args = parser.parse_args()

utils.print_args(args)



if args.pretrained_model == 'bert_sa':
    task = 'sentiment'
else:
    task = args.task

# flag to load modified model that works with captum layerwise attributions
if args.explainer in ['ig', 'deeplift']:
    captum_layer_grad = True
else:
    captum_layer_grad = False
############################
# Models / Datasets


if args.pretrained_model == 'bert_eicu' or args.pretrained_model == 'bert_mimiciii':
    from Tests.test_models.medical.train import load_bert_medical
    from datasets import load_from_disk

    model_path = './Files/models/'
    exclude_list = [0,1,2,3,4]
    mask_value = 2
    value_mode = 'NV'
    dataset = args.pretrained_model.split('_')[1]

    model = load_bert_medical(dataset = dataset, task = args.task, model_path = model_path, value_mode=value_mode)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    bb_model = model_list.bert_medical_wrapper(model = model)

    dataset = load_from_disk(os.path.join(model_path, 'tkndataset_test_%s_%s_%s' % (dataset, args.task, value_mode)))
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False)



elif args.pretrained_model == 'bert_sa':
    import transformers
    import datasets
    from torch.utils.data import DataLoader
    import nltk
    nltk.download('punkt_tab')

    model = transformers.pipeline('sentiment-analysis', model = 'distilbert-base-uncased-finetuned-sst-2-english')
    dataset = datasets.load_dataset("imdb", name="plain_text", split="test")
    bb_model = model_list.sentiment_transformer_wrapper(model = model)
    test_loader = DataLoader(dataset, batch_size = 1, shuffle = True)
    tokenizer = transformers.BertTokenizerFast.from_pretrained('bert-base-cased')
    exclude_list = []
    mask_value = -1

elif args.pretrained_model == 'synthetic':

    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    bb_model = model = model_list.synthetic_dataset(sigmoid = True)
    test_loader = bb_model.generate_data(n = 10000)
    exclude_list = []
    mask_value = -1
    model = bb_model





############################
# Explainers
if args.explainer == 'ordshap':
    explainer = explainer_list.ordshap_wrapper

elif args.explainer == 'kernelshap':
    explainer = explainer_list.kernelshap_wrapper

elif args.explainer == 'lime':
    explainer = explainer_list.lime_wrapper

elif args.explainer == 'loco':
    explainer = explainer_list.loco_wrapper

elif args.explainer == 'random':
    explainer = explainer_list.random_attr_wrapper

elif args.explainer == 'ig':
    explainer = explainer_list.ig_wrapper(model_name = args.pretrained_model, model = model)

elif args.explainer == 'deeplift':
    explainer = explainer_list.deeplift_wrapper(model_name = args.pretrained_model, model = model)

elif args.explainer == 'ordshapsampling':
    explainer = explainer_list.ordshap_sampling_wrapper



############################
# Calculate Explanations

np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)

exp_list = []
exp2_list = []
exp3_list = []
elapsed_time = 0
x_list = []
sample_list = []
sample_idx_list = []
time_list = []
for i,batch in enumerate(test_loader):
    if i < args.start_idx: continue
    if i >= args.start_idx + args.n_samples: break

    if args.pretrained_model == 'bert_sa':

        # check that sample length < 512 tkns for Bert model
        sample_full = batch['text'][0]
        while len(tokenizer.encode(sample_full)) > 512:
            sample = nltk.tokenize.sent_tokenize(sample_full)[:-1] # remove last sentence
            sample_full = ' '.join(sample)
        sample = nltk.tokenize.sent_tokenize(sample_full)
        x = np.arange(len(sample)).reshape(1,-1)

    elif args.pretrained_model == 'rnn_eicu' or args.pretrained_model == 'rnn_mimiciii':
        sample = batch['net_input']
        x = utils.tensor2numpy(sample['input_ids'])

    elif args.pretrained_model == 'bert_eicu' or args.pretrained_model == 'bert_mimiciii':
        sample = batch
        del sample['tokens']
        for key in sample.keys():
            sample[key] = torch.tensor(sample[key]).reshape(1,-1)
        x = utils.tensor2numpy(sample['input_ids']).reshape(1,-1)

    elif args.pretrained_model == 'synthetic':
        sample = batch.reshape(1,-1)
        x = batch.reshape(1,-1)

    starttime = datetime.now()
    exp = explainer(x = x, sample = sample, wrapped_model = bb_model, mask_value = mask_value, exclude_list = exclude_list, n_perm_samples = args.n_perm_samples, l1_reg = False)
    time_list.append((datetime.now() - starttime).total_seconds())
    x_list.append(x)
    sample_list.append(sample)
    sample_idx_list.append(i)
    
    if args.explainer == 'ordshap':
        exp_list.append(exp[1])
        exp2_list.append(exp[0])
    elif args.explainer == 'ordshapsampling':
        exp_list.append(exp[1]) # ordshap-VI
        exp2_list.append(exp[0]) # ordshap-PI
        exp3_list.append(exp[2]) # gamma matrix
    else:
        exp_list.append(exp)
    print('Sample %s: %s sec' % (str(i), str(datetime.now() - starttime)))



#################################################
# Save output

output_dict = {}
output_dict['explainer'] = args.explainer
output_dict['x'] = x_list
output_dict['sample'] = sample_list
output_dict['exp'] = exp_list
output_dict['exp2'] = exp2_list
output_dict['exp3'] = exp3_list
output_dict['sample_idx'] = sample_idx_list
output_dict['time_per_sample'] = time_list # in seconds
output_dict['date'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
output_dict['seed'] = args.random_seed


filename = [
    'model%s' % args.pretrained_model,
    'task%s' % task,
    'exp%s' % args.explainer,
    'startidx%s' % str(args.start_idx),
    'nsamples%s' % str(args.n_samples),
    'seed%s' % str(args.random_seed),
    '.pkl',
]
filepath = os.path.join(args.save_path, '_'.join(filename))
utils.make_dir_fromfile(filepath)
utils.save_dict(output_dict, filepath)
print(filepath)