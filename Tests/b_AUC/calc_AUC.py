import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import itertools
from math import comb, factorial
from torch.utils.data import DataLoader

from sklearn.metrics import roc_auc_score

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append('./')
from shared_utils import utils
from Tests.test_models import *

def incAUC_randorder(x_list, sample_list, attribution_list, mask_value, model, pct_include = np.linspace(0,1,11).tolist(), seed = 0, n_permutations = 10, abs = False, x_idx_list = None, sort_ascending = True, align_attributions_with_prediction = False, exclude_list = []):
    '''
    Select a subset of features based on attribution value, then apply a random permutations.
    '''

    np.random.seed(seed)
    torch.manual_seed(seed)

    output = pd.DataFrame()
    for l, (x, sample, attribution) in tqdm(enumerate(zip(x_list, sample_list, attribution_list)), total = len(x_list)):
        
        # exclude tokens from calculation if specified
        if len(exclude_list)>0:
            include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0]
            x = x[:,include_idx]
            attribution = attribution[:,include_idx]

        # get labels, i.e. model prediction with all features
        model.init_sample(sample, exclude_list = exclude_list)
        label = model.predict(x)

        if align_attributions_with_prediction and label.item() == 0: attribution *= -1
        if abs: attribution = np.abs(attribution)

        ref_x = np.zeros_like(x) + mask_value

        accy_results = {} # save results for each sample
        if x_idx_list is not None:
            accy_results['idx'] = x_idx_list[l]
        else:
            accy_results['idx'] = l

        # get ranking of features based on attributions
        ranking = np.argsort(attribution).reshape(-1)
        if sort_ascending == False: ranking = ranking[::-1]

        # iterate over percentage included
        ref_x_list = []
        pct_list = []
        for i, pct in enumerate(pct_include):
            num_feats = attribution.shape[1]
            n_include = min(int(num_feats * pct), num_feats) # number of features to mask

            if n_include == 0:
                ref_x_list.append(ref_x)
                pct_list.append(pct)
            else:
                #get subset based on attributions
                subset = ranking[:n_include]
                subset = np.sort(subset)
                x_subset = x[:, subset].reshape(-1) # features

                # get permutations
                perm_list = utils.sample_permutation(n = n_permutations, d = num_feats, reduce_perm_samples = True)

                # iterate over permutations
                for j, perm in enumerate(perm_list):
                    ref_x_tmp = ref_x.copy()

                    ref_x_tmp[:, subset] = x_subset # replace features in reference sample with x values
                    ref_x_tmp = ref_x_tmp[:,perm]
                    ref_x_list.append(ref_x_tmp)
                    pct_list.append(pct)
        ref_x_list = np.concatenate(ref_x_list, axis = 0)
        pct_list = np.array(pct_list)
        prob_pred = utils.sigmoid(model(ref_x_list))
        pred = (prob_pred>=0.5)*1
        if label.item() == 0:
            prob_pred = 1-prob_pred # take probability of predicted class
        
        # get permuted prediction labels
        perm_x_list = []
        for j, perm in enumerate(perm_list):
            perm_x_list.append(x[:,perm])
        perm_x_list = np.concatenate(perm_x_list, axis = 0)
        perm_labels = (utils.sigmoid(model(perm_x_list)) >= 0.5)*1
        
        # sort and save results

        # posthoc accuracy
        auc_calc = [] #posthoc accuracy
        for pct in pct_include:
            pct_idx = np.where(pct_list == pct)[0]
            if pct == 0: # no features include; no permutation
                accy_results[pct] = (pred[pct_idx] == label).mean().item()
            else: # match prediction with permuted, masked sample and the permuted, unmasked sample
                accy_results[pct] = (pred[pct_idx].reshape(-1) == perm_labels.reshape(-1)).mean().item()
            auc_calc.append(accy_results[pct])
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(accy_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_include, y = auc_calc) #posthoc accuracy
        output_tmp['calc'] = 'posthoc_accuracy'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])

        # model probability
        auc_calc_prob = [] #model probability
        prob_results = accy_results.copy()
        for pct in pct_include:
            pct_idx = np.where(pct_list == pct)[0]
            prob_results[pct] = prob_pred[pct_idx].mean().item()
            auc_calc_prob.append(prob_pred[pct_idx].mean())
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(prob_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_include, y = auc_calc_prob)  #model probability
        output_tmp['calc'] = 'probability_of_predicted_class'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])
    output = output.reset_index(drop = True)
    return output

def excAUC_randorder(x_list, sample_list, attribution_list, mask_value, model, pct_exclude = np.linspace(0,1,11).tolist(), seed = 0, n_permutations = 10, abs = False, x_idx_list = None, sort_ascending = True, align_attributions_with_prediction = False, exclude_list = []):
    '''
    Select a subset of features based on attribution value, then apply a random permutations.
    '''

    np.random.seed(seed)
    torch.manual_seed(seed)

    output = pd.DataFrame()
    for l, (x, sample, attribution) in tqdm(enumerate(zip(x_list, sample_list, attribution_list)), total = len(x_list)):
        
        # exclude tokens from calculation if specified
        if len(exclude_list)>0:
            include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0]
            x = x[:,include_idx]
            attribution = attribution[:,include_idx]

        # get labels, i.e. model prediction with all features
        model.init_sample(sample, exclude_list = exclude_list)
        label = model.predict(x)

        if align_attributions_with_prediction and label.item() == 0: attribution *= -1
        if abs: attribution = np.abs(attribution)

        ref_x = np.zeros_like(x) + mask_value

        accy_results = {} # save results for each sample
        if x_idx_list is not None:
            accy_results['idx'] = x_idx_list[l]
        else:
            accy_results['idx'] = l

        # get ranking of features based on attributions
        ranking = np.argsort(attribution).reshape(-1)
        if sort_ascending == False: ranking = ranking[::-1]

        # iterate over percentage masked
        ref_x_list = []
        pct_list = []
        for i, pct in enumerate(pct_exclude):
            num_feats = attribution.shape[1]
            n_exclude = min(int(num_feats * pct), num_feats) # number of features to mask

            if n_exclude == num_feats:
                ref_x_list.append(ref_x) # original sample
                pct_list.append(pct)

            else:
                x_tmp = x.copy()
                if n_exclude != 0: # if excluding features
                    subset = ranking[:n_exclude] #get subset based on attributions
                    subset = np.sort(subset)
                    x_tmp[:,subset] = ref_x[0, subset] # replace excluded features with reference value

                # get permutations
                perm_list = utils.sample_permutation(n = n_permutations, d = num_feats, reduce_perm_samples = True)

                # iterate over permutations
                for j, perm in enumerate(perm_list):
                    x_tmp = x_tmp[:,perm]
                    ref_x_list.append(x_tmp)
                    pct_list.append(pct)
        ref_x_list = np.concatenate(ref_x_list, axis = 0)
        pct_list = np.array(pct_list)
        prob_pred = utils.sigmoid(model(ref_x_list))
        pred = (prob_pred>=0.5)*1
        if label.item() == 0:
            prob_pred = 1-prob_pred # take probability of predicted class
        
        # get permuted prediction labels
        perm_x_list = []
        for j, perm in enumerate(perm_list):
            perm_x_list.append(x[:,perm])
        perm_x_list = np.concatenate(perm_x_list, axis = 0)
        perm_labels = (utils.sigmoid(model(perm_x_list)) >= 0.5)*1
        
        # sort and save results

        # posthoc accuracy
        auc_calc = [] #posthoc accuracy
        for pct in pct_exclude:
            pct_idx = np.where(pct_list == pct)[0]
            if pct == 1: # no features included; no permutation
                accy_results[pct] = (pred[pct_idx] == label).mean().item()
            else: # match prediction with permuted, masked sample and the permuted, unmasked sample
                accy_results[pct] = (pred[pct_idx].reshape(-1) == perm_labels.reshape(-1)).mean().item()
            auc_calc.append(accy_results[pct])
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(accy_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_exclude, y = auc_calc) #posthoc accuracy
        output_tmp['calc'] = 'posthoc_accuracy'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])

        # model probability
        auc_calc_prob = [] #model probability
        prob_results = accy_results.copy()
        for pct in pct_exclude:
            pct_idx = np.where(pct_list == pct)[0]
            prob_results[pct] = prob_pred[pct_idx].mean().item()
            auc_calc_prob.append(prob_pred[pct_idx].mean())
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(prob_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_exclude, y = auc_calc_prob)  #model probability
        output_tmp['calc'] = 'probability_of_predicted_class'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])
    output = output.reset_index(drop = True)
    return output



def incAUC_ordertest(x_list, sample_list, attribution_list, mask_value, model, pct_include = np.linspace(0,1,11).tolist(), seed = 0, n_subsets = 100, abs = False, x_idx_list = None, sort_ascending = True, align_attributions_with_prediction = False, exclude_list = [], identity_baseline = False):
    '''
    All features are always present, however we iteratively increase the number of features permuted using the attribution_list.
    '''

    np.random.seed(seed)
    torch.manual_seed(seed)

    output = pd.DataFrame()
    for l, (x, sample, attribution) in tqdm(enumerate(zip(x_list, sample_list, attribution_list)), total = len(x_list)):
        
        # exclude tokens from calculation if specified
        if len(exclude_list)>0:
            include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0]
            x = x[:,include_idx]
            attribution = attribution[:,include_idx]

        # get labels, i.e. model prediction with all features
        model.init_sample(sample, exclude_list = exclude_list)
        label = model.predict(x)

        if align_attributions_with_prediction and label.item() == 0: attribution *= -1

        ref_x = np.zeros_like(x) + mask_value

        accy_results = {} # save results for each sample
        if x_idx_list is not None:
            accy_results['idx'] = x_idx_list[l]
        else:
            accy_results['idx'] = l

        # iterate of percentage masked
        ref_x_list = []
        pct_list = []
        num_feats = attribution.shape[1]
        for i, pct in enumerate(pct_include):
            n_include = min(int(num_feats * pct), num_feats) # number of features to permute
            if identity_baseline: n_include = 0 # calculate baseline with no permutations


            ###
            if n_include == 0:
                x_tmp = x.copy()

            # elif n_include == num_feats:


            #     ranking = np.argsort(np.abs(attribution))
            #     ranking = ranking[::-1] # largest to smallest
            #     x_tmp = x_tmp[:, ranking]

            else:
                x_tmp = x.copy()

                attribution = attribution.reshape(-1)
                ranking = np.argsort(np.abs(attribution))
                ranking = ranking[::-1]

                top_idx = ranking[:n_include]
                binary_selector = np.ones_like(attribution).astype('bool') # 1 indicates no reordering
                binary_selector[top_idx] = 0
                
                new_order = np.zeros_like(attribution)
                new_order[binary_selector] = np.arange(binary_selector.sum()) * 1e-3 # multiply by constant to ensure correct ordering
                if abs: attribution = np.abs(attribution)
                new_order[top_idx] = attribution[top_idx] * 1e8 # multiply by constant to ensure correct ranking

                perm = np.argsort(new_order)
                x_tmp = x_tmp[:, perm]

            ref_x_list.append(x_tmp)
            pct_list.append(pct)
        ref_x_list = np.concatenate(ref_x_list, axis = 0)
        pct_list = np.array(pct_list)
        prob_pred = utils.sigmoid(model(ref_x_list))
        pred = (prob_pred>=0.5)*1
        if label.item() == 0:
            prob_pred = 1-prob_pred # take probability of predicted class

        # sort and save results

        # posthoc accuracy
        auc_calc = [] #posthoc accuracy
        for pct in pct_include:
            pct_idx = np.where(pct_list == pct)[0]
            accy_results[pct] = (pred[pct_idx] == label).mean().item()
            auc_calc.append(accy_results[pct])
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(accy_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_include, y = auc_calc) #posthoc accuracy
        output_tmp['calc'] = 'posthoc_accuracy'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])

        # model probability
        auc_calc_prob = [] #model probability
        prob_results = accy_results.copy()
        for pct in pct_include:
            pct_idx = np.where(pct_list == pct)[0]
            prob_results[pct] = prob_pred[pct_idx].mean().item()
            auc_calc_prob.append(prob_pred[pct_idx].mean())
        # auc = sklearn.metrics.auc(x = pct_include, y = auc_calc)
        output_tmp = pd.DataFrame(prob_results, index = [l])
        output_tmp['auc'] = sklearn.metrics.auc(x = pct_include, y = auc_calc_prob)  #model probability
        output_tmp['calc'] = 'probability_of_predicted_class'
        output_tmp['pred'] = label.item()
        output = pd.concat([output, output_tmp])
    output = output.reset_index(drop = True)
    return output



def get_subsets(arr, k):
    """
    Generate all subsets of size k

    args:
        arr (np.ndarray): Input array of size d.
        k (int): Size of each subset.
        
    Returns:
        list: List of NumPy arrays, each containing a subset of size k.
    """
    if k > len(arr) or k < 0:
        raise ValueError("k must be between 0 and the length of the array.")

    return [np.array(subset) for subset in itertools.combinations(arr, k)]


def draw_subsets(arr, k, n_samples):
    """
    Randomly selects subsets of size k from a NumPy array.
    
    Parameters:
        arr (np.ndarray): Input array of size d.
        k (int): Size of each subset.
        n_samples (int): Number of random subsets to generate.
        
    Returns:
        list: List of NumPy arrays, each containing a randomly selected subset of size k.
    """
    if k > len(arr) or k < 0:
        raise ValueError("k must be between 0 and the length of the array.")
    
    subsets = [np.random.choice(arr, k, replace=False) for _ in range(n_samples)]
    return subsets

def load_saved_explanations(folder_path, model, task, explainer, seed = 0):
    fnames = os.listdir(folder_path)

    fnames_filtered = []
    for file in fnames:
        if task == 'los_3day':
            if (file.split('_')[0] + '_' + file.split('_')[1] == 'model%s' % model) and (file.split('_')[2] == 'task%s' % 'los') and (file.split('_')[3] == '3day') and (file.split('_')[4] == 'exp%s' % explainer) and (file.split('_')[7] == 'seed%s' % seed): fnames_filtered.append(file)
        elif model == 'synthetic':
            if (file.split('_')[0] == 'model%s' % model) and (file.split('_')[1] == 'task%s' % task) and (file.split('_')[2] == 'exp%s' % explainer) and (file.split('_')[5] == 'seed%s' % seed): fnames_filtered.append(file)

        else:
            if (file.split('_')[0] + '_' + file.split('_')[1] == 'model%s' % model) and (file.split('_')[2] == 'task%s' % task) and (file.split('_')[3] == 'exp%s' % explainer) and (file.split('_')[6] == 'seed%s' % seed): fnames_filtered.append(file)
    result_files = [utils.load_dict(os.path.join(folder_path, file)) for file in fnames_filtered]

    results = {} # combined results
    if len(result_files) == 0:
        print('No files found for model %s, task %s, explainer %s, seed %s' % (model, task, explainer, seed))
        return None
    for key in result_files[0].keys():
        results[key] = [dict[key] for dict in result_files]
    results['n_samples_in_batch']  = [len(list) for list in results['sample_idx']]

    # reduce one level of lists
    for key in ['x', 'sample', 'exp', 'exp2', 'sample_idx']:
        results[key] = list(itertools.chain.from_iterable(results[key]))

    return results


if __name__ == '__main__':
    ############################
    # ARGS

    from argparse import ArgumentParser
    parser = ArgumentParser(description='AUC Experiment')

    parser.add_argument('--experiment', type=str, default = 'ordertest')
    parser.add_argument('--explainer', type=str, default = 'ordshap')
    parser.add_argument('--pretrained_model', type=str, default = 'synthetic')
    parser.add_argument('--task', type=str, default = 'synthetic')
    parser.add_argument('--align_attributions_with_prediction', type=int, default = 1)
    parser.add_argument('--input_path', type=str, default = './Files/results/saved_explanations')
    parser.add_argument('--save_path', type=str, default = './Files/results/AUC')
    parser.add_argument('--random_seed', type=int, default = 0)
    parser.add_argument('--n_permutations', type=int, default = 10)
    args = parser.parse_args()

    utils.print_args(args)


    if args.pretrained_model == 'bert_sa':
        task = 'sentiment'
    else:
        task = args.task


    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    ###########################################3
    # Models / Datasets


    if args.pretrained_model == 'bert_sa':
        import transformers
        import datasets
        from torch.utils.data import DataLoader
        # import nltk
        # nltk.download('punkt_tab')

        model = transformers.pipeline('sentiment-analysis', model = 'distilbert-base-uncased-finetuned-sst-2-english')
        dataset = datasets.load_dataset("imdb", name="plain_text", split="test")
        bb_model = model_list.sentiment_transformer_wrapper(model = model)
        test_loader = DataLoader(dataset, batch_size = 1, shuffle = True)
        tokenizer = transformers.BertTokenizerFast.from_pretrained('bert-base-cased')
        exclude_list = []
        mask_value = -1

    elif args.pretrained_model == 'bert_eicu' or args.pretrained_model == 'bert_mimiciii':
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

    ###########################################3
    # Saved Explanations


    # load precalculated samples
    results = load_saved_explanations(folder_path = args.input_path, model = args.pretrained_model, task = task, explainer = args.explainer, seed = args.random_seed)
    attributions = results['exp']
    sort_ascending = False

    ###########################################3
    # Experiments

    if args.experiment == 'randorder':
        attributions = results['exp']
        sort_ascending = False
        abs = True

        output = incAUC_randorder(
            x_list = results['x'],
            sample_list = results['sample'],
            attribution_list = attributions,
            x_idx_list = results['sample_idx'],
            mask_value = mask_value,
            model = bb_model,
            sort_ascending = sort_ascending,
            align_attributions_with_prediction = args.align_attributions_with_prediction,
            abs = abs,
            exclude_list = exclude_list,
            n_permutations = args.n_permutations,
            )

    if args.experiment == 'randorder_excAUC':
        attributions = results['exp']
        sort_ascending = False
        abs = True

        output = excAUC_randorder(
            x_list = results['x'],
            sample_list = results['sample'],
            attribution_list = attributions,
            x_idx_list = results['sample_idx'],
            mask_value = mask_value,
            model = bb_model,
            sort_ascending = sort_ascending,
            align_attributions_with_prediction = args.align_attributions_with_prediction,
            abs = abs,
            exclude_list = exclude_list,
            n_permutations = args.n_permutations,
            )

    elif args.experiment == 'ordertest':
        if args.explainer == 'ordshap':
            attributions = results['exp2'] # exp2 are os-coef
            abs = False
            identity_baseline = False
            sort_ascending = True
        elif args.explainer == 'identity':
            identity_baseline = True
            sort_ascending = True
        else:
            attributions = results['exp']
            abs = True
            identity_baseline = False
            sort_ascending = True
        output = incAUC_ordertest(
            x_list = results['x'],
            sample_list = results['sample'],
            attribution_list = attributions,
            x_idx_list = results['sample_idx'],
            mask_value = mask_value,
            model = bb_model,
            sort_ascending = sort_ascending,
            align_attributions_with_prediction = args.align_attributions_with_prediction,
            abs = abs,
            exclude_list=exclude_list,
            identity_baseline=identity_baseline,
            )


    ###########################################3
    # append identifying information
    output['experiment'] = args.experiment
    output['model'] = args.pretrained_model
    output['task'] = task
    output['explainer'] = args.explainer
    output['seed'] = args.random_seed
    output['date'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

    filename = [
        'model%s' % args.pretrained_model,
        'task%s' % task,
        'exp%s' % args.explainer,
        'seed%s' % str(args.random_seed),
        'experiment%s' % args.experiment,
        '.pkl',
    ]
    filepath = os.path.join(args.save_path, '_'.join(filename))
    utils.make_dir_fromfile(filepath)
    output.to_pickle(filepath)
    print(filepath)