
import os
import sys
import argparse


import torch
import torch.nn as nn
import numpy as np
from scipy.special import softmax
from torch.utils.data import DataLoader
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from shared_utils.utils import numpy2cuda, tensor2cuda, tensor2numpy, auto2numpy, sigmoid

# ===================================================
# import transformers
# from transformers import BertTokenizerFast
# import nltk
# nltk.download('punkt_tab')


class sentiment_transformer_wrapper():
    def __init__(self, model, batch_size = 128, tensor_out = False):
        self.init = False
        self.batch_size = batch_size
        self.tensor_out = tensor_out

        self.model = model

    def init_sample(self, sentence_list, **kwargs):
        '''
        args:
            sentence_list: list of sentences, which make up a single sample.
        '''
        self.init = True
        self.mask_tkn = '[MASK] [MASK] [MASK] [MASK] [MASK] [MASK].'
        self.sentence_list = np.array([self.mask_tkn] + sentence_list) # add masking token to sentence list

    def __call__(self, x):
        '''
        args:
            x: numpy array of ids, corresponding to the sentence list passed in init_sample. Should be dimension n_samples x seq_length.
        '''

        assert self.init, 'Need to first call init() to save sample information.'
        n_samples = x.shape[0]
        batches = torch.split(torch.arange(n_samples), self.batch_size)
        output = []
        for i, batch in enumerate(batches):
            
            x_tmp = auto2numpy(x[batch,:].reshape(len(batch),-1))

            # recombine sentences
            input = []
            for j in range(len(batch)):
                input.append(' '.join(self.sentence_list[x_tmp[j,:] + 1].tolist())) # add 1 to token input to account for mask token

            # pass inputs to model
            with torch.no_grad():
                output.extend(self.model(input))

        # convert output to score
        label = np.array([sample['label'] for sample in output])
        score = np.array([sample['score'] for sample in output])

        label = (label == 'POSITIVE')
        score = score * label + (1-score) * (1-label) # reverse score for negative labels
        score = np.clip(score, 0.20001, 0.99999) # limit score range for numerical stability
        score = np.log(score / (1-score)).reshape(-1,1) # convert output to logits
        
        if self.tensor_out:
            return numpy2cuda(score)
        else:
            return score

    def predict(self, x):
        '''
        return binary prediction

        args:
            x: numpy array of token ids
        '''

        return (self.__call__(x) > 0) * 1


class LogitsOnlyModel(nn.Module):
    '''
    wrapper for using huggingface models with captum
    '''
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        return output.logits  # Ensure only logits are returned


# ===================================================

class bert_medical_wrapper():
    def __init__(self, model, batch_size = 128, tensor_out = False):
        self.init = False
        self.batch_size = batch_size
        self.tensor_out = tensor_out
        self.model = model

    def init_sample(self, x_dict, exclude_list = []):
        '''
        args:
            sentence_list: list of sentences, which make up a single sample.
        '''
        self.init = True
        self.sample_attributes = [key for key in x_dict.keys() if key != 'input_ids']
        self.saved_attributes = [x_dict[key] for key in x_dict.keys() if key != 'input_ids']

        self.exclude_list = exclude_list
        device = x_dict['input_ids'].device
        self.exclude_idx = torch.where(torch.isin(x_dict['input_ids'][0], torch.tensor(exclude_list, device = device)))[0].tolist()
        self.exclude_tkn = [x_dict['input_ids'][0][i].item() for i in self.exclude_idx]

    def __call__(self, x):
        '''
        args:
            x: numpy array of token ids
        '''

        assert self.init, 'Need to first call init() to save sample information.'
        n_samples = x.shape[0]
        batches = torch.split(torch.arange(n_samples), self.batch_size)
        output = []
        for i, batch in enumerate(batches):

            x_tmp = auto2numpy(x[batch,:].reshape(len(batch),-1))

            x_tmp = self._recombine_excluded(x_tmp) # concatenate with prepended/appended codes
            torch_sample = {}
            torch_sample['input_ids'] = numpy2cuda(x_tmp).long()

            for k in range(len(self.sample_attributes)):
                torch_sample[self.sample_attributes[k]] = tensor2cuda(self.saved_attributes[k].expand(x_tmp.shape[0], -1))
            with torch.no_grad():
                output.append(tensor2numpy(self.model(**torch_sample)['logits']))

        output = np.concatenate(output, axis = 0)
        output = softmax(output, axis = 1)[:,1] # get predicted probability of class 1
        score = np.clip(output, 0.20001, 0.99999) # limit score range for numerical stability
        score = np.log(score / (1-score)).reshape(-1,1) # convert output to logits

        if self.tensor_out:
            return numpy2cuda(score)
        else:
            return score

    def predict(self, x):
        '''
        return binary prediction

        args:
            x: numpy array of token ids
        '''

        return (self.__call__(x) > 0) * 1

    def _recombine_excluded(self, x):
        '''
        concatenate sample with excluded codes
        '''
        x = auto2numpy(x)

        if len(self.exclude_idx)>0:
            for i, idx in enumerate(self.exclude_idx):
                x = np.insert(x, idx, self.exclude_tkn[i], axis = 1)
        return x


class synthetic_dataset():
    def __init__(self, sigmoid = False, **kwargs):
        self.init = True
        self.sigmoid = sigmoid

    def init_sample(self, x_dict, exclude_list = []):
        '''
        not needed - only implemented for compatability
        '''
        pass

    def __call__(self, x, return_gradient = False):
        '''
        args:
            x: numpy array of token ids
        '''

        output = []
        gradient_list = []
        for sample in x:
            sample_output = 0
            gradient = np.zeros_like(sample)
            
            # Token 1
            idx = np.where(sample == 1)[0]+1
            # val = (10 + 0.21 * np.exp(idx-2)).sum()
            val = (2 + (1/10) * idx**2)
            gradient[idx-1]= val
            sample_output += val.sum()

            # Token 2
            idx = np.where(sample == 2)[0]+1
            val = ((1/10) * idx**2)
            gradient[idx-1]= val
            sample_output += val.sum()

            # Token 3
            idx = np.where(sample == 3)[0]+1
            val = 2*len(idx)
            gradient[idx-1]= val
            sample_output += val

            ############### REVERSE
            # Token 4
            idx = np.where(sample == 4)[0]+1
            val = (2 + (1/10) * idx**2)
            gradient[idx-1]= -val
            sample_output -= val.sum()

            # Token 5
            idx = np.where(sample == 5)[0]+1
            val = ((1/10) * idx**2)
            gradient[idx-1]= -val
            sample_output -= val.sum()

            # Token 6
            idx = np.where(sample == 6)[0]+1
            val = 2*len(idx)
            gradient[idx-1]= -val
            sample_output -= val

            ############### Unimportant
            # Token 7
            idx = np.where(sample == 7)[0]+1
            val = 0 * len(idx)
            gradient[idx-1]= val
            sample_output += val

            # output.append((sample_output).item())
            if self.sigmoid:
                output.append(sigmoid(sample_output).item())
                gradient_list.append((sigmoid(gradient) * (1-sigmoid(gradient))).reshape(1,-1))
            else:
                output.append((sample_output).item())
                gradient_list.append(gradient.reshape(1,-1))

        score = torch.tensor(output).reshape(-1,1)
        gradient_list = np.vstack(gradient_list)
        if return_gradient:
            return score,gradient_list
        else:
            return score

    def predict(self, x):
        '''
        return binary prediction

        args:
            x: numpy array of token ids
        '''

        return (self.__call__(x) > 0) * 1

    def generate_data(self, n):
        sample_list = []
        # token_dist = np.array([0.9/6, 0.9/6, 0.9/6, 0.9/6, 0.9/6, 0.9/6, 0.1])
        # token_dist = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4])
        token_dist = np.ones(7)/7
        for i in range(n):

            seq_length = 10
            # seq_length = np.random.poisson(lam = 10) # random sequence length
            sample = np.random.multinomial(n = 1, pvals = token_dist, size = seq_length)

            sample = sample @ (np.arange(len(token_dist))+1)
            sample_list.append(sample.reshape(1,-1))
        return np.vstack(sample_list)
    
    def gradient(self, x):
        gradient_map = {
            1: (2 + (1/10) * idx**2),

        }

            

            
