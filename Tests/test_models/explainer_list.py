
import os
import sys
import argparse


import torch
import numpy as np
from torch.utils.data import DataLoader

import transformers
# import nltk
# nltk.download('punkt_tab')

from shared_utils import utils
from Tests.test_models.model_list import LogitsOnlyModel

import shap
from ordshap.ordshap_v2 import ordshap
from ordshap.ordshap_sampling import ordshap_sampling
from captum.attr import Lime, FeatureAblation, LayerIntegratedGradients, LayerDeepLift, TokenReferenceBase
from captum._utils.models.linear_model import SkLearnLinearRegression


def ordshap_wrapper(x, sample, wrapped_model, mask_value = 0, exclude_list = [], n_perm_samples = 1000, **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    x_excluded = utils.tensor2numpy(x_excluded)
    baseline = np.zeros_like(x_excluded) + mask_value

    #initialize model to the sample
    wrapped_model.init_sample(sample, exclude_list = exclude_list)

    explainer = ordshap(model = wrapped_model, data = baseline)
    os, sb = explainer.explain(x_excluded, n_perm_samples = n_perm_samples, **kwargs)

    #TODO: investigate output dimensions for multiple samples
    os = os.reshape(x_excluded.shape[0], -1)
    sb = sb.reshape(x_excluded.shape[0], -1)

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            os = np.insert(os, i, 0, axis = 1)
            sb = np.insert(sb, i, 0, axis = 1)
    return os, sb

def vbar(x_tkn, sample, wrapped_model,exclude_list = [], n_perm_samples = 1000, return_samples = False):

    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        # exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0]
        x_excluded = x_tkn[:,include_idx]
    else:
        x_excluded = x_tkn

    # x_excluded = utils.tensor2numpy(x_excluded)

    # permute samples
    perm_samples = utils.sample_permutation(n = n_perm_samples, d = x_excluded.shape[1], reduce_perm_samples = True) # sample permutations
    tmp = torch.tensor(x_excluded).expand(perm_samples.shape[0], -1)
    tmp = torch.gather(tmp, dim = 1, index = torch.tensor(perm_samples)) # apply permutations to sample

    wrapped_model.init_sample(sample, exclude_list = exclude_list)
    outputs = wrapped_model(utils.tensor2numpy(tmp))

    if return_samples:
        return outputs.mean().item(), outputs
    else:
        return outputs.mean().item()


def kernelshap_wrapper(x, sample, wrapped_model, mask_value = 0, exclude_list = [], nsamples = 1000, **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    x_excluded = utils.tensor2numpy(x_excluded)
    baseline = np.zeros_like(x_excluded) + mask_value

    #initialize model to the sample
    wrapped_model.init_sample(sample, exclude_list = exclude_list)

    explainer = shap.KernelExplainer(wrapped_model, baseline, link="identity")
    attribution = explainer.shap_values(x_excluded, nsamples=nsamples, **kwargs).reshape(x_excluded.shape[0], -1)

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            attribution = np.insert(attribution, i, 0, axis = 1)
    return attribution

def lime_wrapper(x, sample, wrapped_model, mask_value = 0, exclude_list = [], **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    x_excluded = utils.numpy2cuda(x_excluded)
    baseline = utils.tensor2cuda(torch.zeros_like(x_excluded) + mask_value)

    #initialize model to the sample
    wrapped_model.tensor_out = True
    wrapped_model.init_sample(sample, exclude_list = exclude_list)

    explainer = Lime(wrapped_model, interpretable_model=SkLearnLinearRegression())
    attribution = utils.auto2numpy(explainer.attribute(x_excluded, baselines = baseline))

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            attribution = np.insert(attribution, i, 0, axis = 1)
    return attribution

def loco_wrapper(x, sample, wrapped_model, mask_value = 0, exclude_list = [], **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    x_excluded = utils.numpy2cuda(x_excluded)
    baseline = utils.tensor2cuda(torch.zeros_like(x_excluded) + mask_value)

    #initialize model to the sample
    wrapped_model.tensor_out = True
    wrapped_model.init_sample(sample, exclude_list = exclude_list)

    explainer = FeatureAblation(wrapped_model)
    attribution = utils.auto2numpy(explainer.attribute(x_excluded, baselines = baseline))

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            attribution = np.insert(attribution, i, 0, axis = 1)
    return attribution

def random_attr_wrapper(x, sample, exclude_list = [], **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len

    returns a random attribution ~N(0,1)
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list, device = x.device)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    attribution = np.random.normal(size = x_excluded.shape)

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            attribution = np.insert(attribution, i, 0, axis = 1)

    return attribution

def identity_wrapper(x, **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len

    returns the original order, i.e. (0,1,...,d). For use with RandSubset test.
    '''
    

    return np.arange(x.shape[1]).reshape(1,-1)

class ig_wrapper():
    def __init__(self, model_name, model):
        self.model = model
        self.model_name = model_name
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    def __call__(self, sample, mask_value = 0, exclude_list = [], **kwargs):

        if self.model_name == 'bert_sa':
            sample_full = ' '.join(sample)
            tokenizer = transformers.BertTokenizerFast.from_pretrained('bert-base-cased')
            tokenized_sample = torch.tensor(tokenizer(sample_full)['input_ids'], device = self.device).unsqueeze(0)

            token_reference = TokenReferenceBase(reference_token_idx=103)
            baseline = token_reference.generate_reference(tokenized_sample.shape[1], device=self.device).unsqueeze(0)
            wrapped_model = LogitsOnlyModel(self.model.model)

            explainer = LayerIntegratedGradients(wrapped_model, self.model.model.distilbert.embeddings.word_embeddings)
            attribution_full = utils.auto2numpy(explainer.attribute(tokenized_sample, baseline, target = 1))

            attribution_full = attribution_full.mean(axis = -1) # average attribution for each token

            # get sentence attribution by averaging over all tokens in each sentence
            attribution = np.zeros((1, len(sample)))
            for i, sent in enumerate(tokenizer(sample)['input_ids']):
                attribution[0, i] = (attribution_full[:, i:i+len(sent)].mean(axis = 1))

        elif self.model_name == 'bert_eicu' or self.model_name == 'bert_mimiciii':
            wrapped_model = LogitsOnlyModel(self.model)
            tokenized_sample = sample['input_ids'].to(self.device)

            token_reference = TokenReferenceBase(reference_token_idx=2)
            baseline = token_reference.generate_reference(tokenized_sample.shape[1], device=self.device).unsqueeze(0)

            explainer = LayerIntegratedGradients(wrapped_model, self.model.bert.embeddings.word_embeddings)
            attribution = utils.auto2numpy(explainer.attribute(tokenized_sample, baseline, target = 1))
            attribution = attribution.mean(axis = -1) # average attribution for each token



        else:

            baseline = utils.tensor2cuda(torch.zeros_like(sample['input_ids']) + mask_value)
            explainer = LayerIntegratedGradients(self.model, self.model.embed_model.embedding)
            attribution = utils.auto2numpy(explainer.attribute(sample['input_ids'], baseline, additional_forward_args = sample['seq_len']))
            attribution = attribution.mean(axis = -1) # average attribution for each token

        # exclude specified tokens from exclude_list
        if len(exclude_list)>0:
            exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0].tolist()
            attribution[:,exclude_idx] = 0

        return attribution



class deeplift_wrapper():
    def __init__(self, model_name, model):
        self.model = model
        self.model_name = model_name
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    def __call__(self, sample, mask_value = 0, exclude_list = [], **kwargs):

        if self.model_name == 'bert_sa':
            sample_full = ' '.join(sample)
            tokenizer = transformers.BertTokenizerFast.from_pretrained('bert-base-cased')
            tokenized_sample = torch.tensor(tokenizer(sample_full)['input_ids'], device = self.device).unsqueeze(0)

            token_reference = TokenReferenceBase(reference_token_idx=103)
            baseline = token_reference.generate_reference(tokenized_sample.shape[1], device=self.device).unsqueeze(0)
            wrapped_model = LogitsOnlyModel(self.model.model)

            explainer = LayerDeepLift(wrapped_model, self.model.model.distilbert.embeddings.word_embeddings)
            attribution_full = utils.auto2numpy(explainer.attribute(tokenized_sample, baseline, target = 1))

            attribution_full = attribution_full.mean(axis = -1) # average attribution for each token

            # get sentence attribution by averaging over all tokens in each sentence
            attribution = np.zeros((1, len(sample)))
            for i, sent in enumerate(tokenizer(sample)['input_ids']):
                attribution[0, i] = (attribution_full[:, i:i+len(sent)].mean(axis = 1))

        elif self.model_name == 'bert_eicu' or self.model_name == 'bert_mimiciii':
            wrapped_model = LogitsOnlyModel(self.model)
            tokenized_sample = sample['input_ids'].to(self.device)

            token_reference = TokenReferenceBase(reference_token_idx=2)
            baseline = token_reference.generate_reference(tokenized_sample.shape[1], device=self.device).unsqueeze(0)

            explainer = LayerDeepLift(wrapped_model, self.model.bert.embeddings.word_embeddings)
            attribution = utils.auto2numpy(explainer.attribute(tokenized_sample, baseline, target = 1))
            attribution = attribution.mean(axis = -1) # average attribution for each token

        elif self.model_name == 'synthetic':
            _, attribution = self.model(sample, return_gradient = True)


        else:

            baseline = utils.tensor2cuda(torch.zeros_like(sample['input_ids']) + mask_value)
            explainer = LayerDeepLift(self.model, self.model.embed_model.embedding)
            attribution = utils.auto2numpy(explainer.attribute(sample['input_ids'], baseline, additional_forward_args = sample['seq_len']))
            attribution = attribution.mean(axis = -1) # average attribution for each token

        # exclude specified tokens from exclude_list
        if len(exclude_list)>0:
            exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0].tolist()
            attribution[:,exclude_idx] = 0

        return attribution


class attention_rollout_wrapper():
    def __init__(self, model_name, model):
        self.model = model
        self.model_name = model_name
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    def __call__(self, sample, mask_value = 0, exclude_list = [], **kwargs):

        if self.model_name == 'bert_sa':
            sample_full = ' '.join(sample)
            tokenizer = transformers.BertTokenizerFast.from_pretrained('bert-base-cased')
            tokenized_sample = torch.tensor(tokenizer(sample_full)['input_ids'], device = self.device).unsqueeze(0)

            output = self.model.model(tokenized_sample, output_attentions=True)
            attention = output.attentions
            attention = [attn.mean(dim = 1).squeeze(0) for attn in attention]


            joint_attention = attention[0]
            for i in range(1, len(attention)):
                joint_attention = attention[i].matmul(joint_attention)

            attribution = utils.tensor2numpy(joint_attention[0:1,:]) # attention for [CLS] token

        elif self.model_name == 'bert_eicu' or self.model_name == 'bert_mimiciii':
            tokenized_sample = sample['input_ids'].to(self.device)

            output = self.model(tokenized_sample, output_attentions=True)
            attention = output.attentions
            attention = [attn.mean(dim = 1).squeeze(0) for attn in attention]

            joint_attention = attention[0]
            for i in range(1, len(attention)):
                joint_attention = attention[i].matmul(joint_attention)

            attribution = utils.tensor2numpy(joint_attention[0:1,:]) # attention for [CLS] token

        elif self.model_name == 'synthetic':
            raise ValueError('Attention Rollout not implemented for synthetic model')


        else:

            output = self.model.model(sample, output_attentions=True)
            attention = output.attentions
            attention = [attn.mean(dim = 1).squeeze(0) for attn in attention]

            joint_attention = attention[0]
            for i in range(1, len(attention)):
                joint_attention = attention[i].matmul(joint_attention)

            attribution = utils.tensor2numpy(joint_attention[0:1,:]) # attention for [CLS] token

        # exclude specified tokens from exclude_list
        if len(exclude_list)>0:
            exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0].tolist()
            attribution[:,exclude_idx] = 0

        return attribution


def ordshap_sampling_wrapper(x, sample, wrapped_model, mask_value = 0, exclude_list = [], n_perm_samples = 1000, **kwargs):
    '''
    x_dict should only contain one sample. i.e. x_dict['input_ids'] should have shape 1 x seq_len
    '''
    
    # exclude specified tokens from exclude_list
    if len(exclude_list)>0:
        exclude_idx = torch.where(torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0].tolist()
        include_idx = torch.where(~torch.isin(sample['input_ids'][0], torch.tensor(exclude_list)))[0]
        x_excluded = x[:,include_idx]
    else:
        x_excluded = x

    x_excluded = utils.tensor2numpy(x_excluded)
    # baseline = np.zeros_like(x_excluded) + mask_value

    #initialize model to the sample
    wrapped_model.init_sample(sample, exclude_list = exclude_list)

    explainer = ordshap_sampling(value_function = wrapped_model, baseline = mask_value, m = 1000, n_perm_samples = n_perm_samples, batch_size = 10000) # batch size to limit cpu memory
    gamma, os, sb = explainer.explain(x_excluded, **kwargs)

    os = os.reshape(x_excluded.shape[0], -1)
    sb = sb.reshape(x_excluded.shape[0], -1)

    # recombine excluded tokens
    if len(exclude_list)>0:
        for i in exclude_idx:
            os = np.insert(os, i, 0, axis = 1)
            sb = np.insert(sb, i, 0, axis = 1)
            gamma = np.insert(gamma, i, 0, axis = 0)
    return os, sb, gamma