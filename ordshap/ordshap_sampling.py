import numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd
import torch
from itertools import permutations
import math
import time

from shared_utils.utils import *

class ordshap_sampling():
    def __init__(self, value_function, dataset=None, m = 1000, baseline = 'zero', batch_size = 128, exclude_list = [], n_perm_samples = 100, reduce_duplicate_permutations = True):
        '''
        args:
            dataset: torchvision dataset object (if using baseline == 'mean', otherwise optional)
            value_function: function to be evaluated
            m: number of sampling iterations
            baseline: either 'mean' to sample w from dataset, or 'zero' to set w to zero.
            batch_size: number of permuted samples to pass through the value_function for one forward pass
            exclude_list: list of feature values to exclude when calculating shapley
            n_perm_samples: number of permutation samples to draw per m
            reduce_duplicate_permutations: if True, combine duplicate permutations and apply weighting. Note: This assumes that permuting the baseline value to different positions has no effect on model output.
        '''

        self.dataset = dataset
        if type(self.dataset) == pd.DataFrame:
            self.pandas_dataset = True
        else:
            self.pandas_dataset = False

        self.value_function = value_function
        self.m = m
        self.baseline = baseline
        self.batch_size = batch_size
        self.exclude_list = exclude_list
        self.n_perm_samples = n_perm_samples
        self.reduce_duplicate_permutations = reduce_duplicate_permutations
    
    def _calc_gamma_i(self, x, feat_i = 0, time_index = None):
        '''
        calculates gamma values (Definition 1) for feature i

        args:
            x: data sample to explain (numpy 1d vector)
            feat_i: index of feature to calculate gamma for (int)

        return:
            2 values:
                SB value (average of gamma values for feature i) (float)
                Gamma values for each position l (numpy 1d vector)
        '''

        # intialize input
        x = tensor2numpy(x)
        n_features = x.shape[1]
        gamma_i = np.zeros((1, n_features)) # pairwise shapley vector

        # intialize dataloader
        if self.baseline == 'mean' and self.pandas_dataset == False:
            if self.dataset is None: raise ValueError('Missing a dataset to calculate Mean Baseline')
            self.dataloader = DataLoader(self.dataset, batch_size = x.shape[0], shuffle = True, num_workers = 0)
            self.dataiterator = iter(self.dataloader)

        #===========================================
        # each sample in the batch is a different subset of the original x
        # initialize variables
        O_n = np.zeros((self.m, n_features), dtype = 'int')
        x_ = np.zeros((self.m, n_features))
        b = np.zeros((self.m, n_features), dtype = 'int')
        O_inv_cons = []
        loc_i_cons = []

        # batch different subsets of x
        for j in range(self.m):

            # Create feature permutation
            O_n[j, :] = np.random.permutation(n_features)  

            # Invert Permutation Mapping
            O_inv = []
            for k in range(n_features):
                O_inv.append(np.where(O_n[j, :] == k)[0][0])
            O_inv_cons.append(O_inv)

            loc_i = np.where(O_n[j, :] == feat_i)[0][0] # permuted location for feature i
            loc_i_cons.append(loc_i)
            x_[j, :] = x[:,O_n[j, :]] # rearrange input x to match permutation

            # create binary mask of selected features
            b[j, :] = np.concatenate((np.ones_like(x)[:,0:loc_i],np.zeros_like(x)[:,loc_i:]), axis = 1)[:,O_inv] # binary mask of selected subset, 1 indicates presence
        
        ###################################
        # Sample from Baseline
        ###################################
        w = self._sample_baseline(np.repeat(x, self.m, axis = 0))

        # initialize variables
        w_ = np.zeros((self.m, n_features))
        b_1 = np.zeros((self.m, n_features))
        b_2 = np.zeros((self.m, n_features))
        # subset_mask = np.zeros((self.batch_size, n_features)).astype('int')
        masked_feats = []

        # for each subset/permutation of x, rearrange baseline to match
        for j in range(self.m):
            O_inv = O_inv_cons[j]
            loc_i = loc_i_cons[j]
            w_[j, :] = w[j,O_n[j, :]] # rearrange data sample w to match permutation
            
            b_1[j, :] = np.concatenate((x_[j,0:loc_i+1],w_[j,loc_i+1:])) # v(Si)
            b_2[j, :] = np.concatenate((x_[j,0:loc_i],w_[j,loc_i:]))  # v(S)

            masked_feats.append(O_n[j,loc_i+1:]) # record the features masked in each subset

            # revert permutation
            b_1[j, :], b_2[j, :] = b_1[j,O_inv], b_2[j,O_inv]

        ###################################
        # Calculate contribution
        ###################################

        #=============== Order Shapley =================
        # for k in tqdm(range(b_1.shape[0])): # for each selected subset in the batch
        for k in range(b_1.shape[0]): # for each selected subset in the batch
            loc_i_perm_counter = np.zeros((n_features)) # counter for number of permutations where feat i is at l
            contribution_i_perm = np.zeros((n_features)) # contributions for each subset when averaged over permtuations

            perm_list = sample_permutation(self.n_perm_samples, n_features, reduce_perm_samples=True) # if self.n_perm_samples > d!, take all possible pemutations rather than sampling.

            ########
            # Combine duplicate permutations
            if self.reduce_duplicate_permutations:
                # combine duplicate permutations AFTER subset masking
                perm_list_masked = np.array(perm_list)
                for z in masked_feats[k]: # for each masked feature
                    perm_list_masked[perm_list_masked == z] = -1 # set all N\S features to -1

            else:
                # combine duplicate permutations without subset masking
                perm_list_masked = perm_list

            # reduce duplicate permutations and calculate weighting
            _, perm_index, perm_counts = np.unique(perm_list_masked, axis=0, return_index = True, return_counts=True)
            perm_list = perm_list[perm_index,:] # recover original permutations without subset masking
            n_perm = perm_list.shape[0]
            ########
            

            # limit batch size for permutation sampling
            iter = torch.split(torch.arange(n_perm), self.batch_size)
            for perm_batch in iter:
                _batch_size = perm_batch.shape[0]

                perm = perm_list[perm_batch,:]
                perm_multiplier = perm_counts[perm_batch]
                
                # draw permutations
                b1_perm_tmp = np.zeros((_batch_size,n_features), dtype = x.dtype)
                b2_perm_tmp = np.zeros((_batch_size, n_features), dtype = x.dtype)
                for l in range(_batch_size): # for each permutation
                    b1_perm_tmp[l, :] = b_1[k, perm[l,:]]
                    b2_perm_tmp[l, :] = b_2[k, perm[l,:]]
                
                loc_i_perm = np.where(perm == feat_i)[1] # permuted location for feature i (\sigma^{-1}(i) in the manuscript)

                contribution_i = (self.value_function(b1_perm_tmp) - self.value_function(b2_perm_tmp)).reshape(-1)
                
                for z in range(n_features):
                    mask = (loc_i_perm == z) # binary vector to indicate where feature i is located in the permutation
                    mask = np.multiply(mask, perm_multiplier) # apply weighting due to duplicates
                    contribution_i_perm[z] += (np.multiply(mask, contribution_i)).sum(axis = 0)
                    loc_i_perm_counter[z] += mask.sum()
            
            gamma_i[0,:] += np.nan_to_num(contribution_i_perm/loc_i_perm_counter)

        gamma_i = gamma_i/self.m
        
        # Ordshap-VI value
        sb = gamma_i.mean(axis = 1).item()

        # Ordshap-PI value
        if time_index is None:
            time_index = np.arange(n_features) + 1

        if len(time_index.shape) == 1:
            time_index = time_index.reshape(1, -1) # d x n

        os = (np.linalg.inv(time_index @ time_index.T) @ time_index @ (gamma_i - sb).T).item()
        
        return gamma_i, os, sb


    def _sample_baseline(self, x):
        '''
        sample baseline given x conditioned on binary mask

        args:
            x: full data sample  n x d

        return:
            baseline sample w
        '''

        if type(self.baseline) == str:
            if self.baseline == 'mean':
                if self.pandas_dataset:
                    # pandas dataset
                    w = self.dataset.sample(n=x.shape[0]).to_numpy().reshape(x.shape[0], -1)
                else:
                    # pytorch dataloader
                    w = []
                    for i in range(x.shape[0]):
                        try:
                            tmp, _ = next(self.dataiterator)
                        except StopIteration:
                            dataiterator = iter(self.dataloader)
                            tmp, _ = next(dataiterator)

                        w.append(torch.flatten(tmp, 1))

                    w = torch.cat(w, dim = 0)
                    w = w[:x.shape[0], ...] # ensure number of baseline samples = number of x samples
                    w = tensor2numpy(w) # convert w to numpy array

        elif isinstance(self.baseline, (int, float)):
            w = np.zeros_like(x)
            w = w + self.baseline
        
        elif type(self.baseline) == np.ndarray:
            # w is a 1xd numpy array
            w = np.repeat(self.baseline, x.shape[0], axis = 0)

        else:
            raise ValueError('Invalid Baseline Type')

        return w



    def explain(self, x, verbose = True, time_index = None, **kwargs):
        '''
        iterates the _calc_gama_i function for all features in observation x

        args:
            x: data sample to explain (numpy 1d vector)

        return:
            1. numpy vector of SB values
            2. numpy matrix of order-shap values. Each element $\gamma_{i,l} represents the importance of feature $i$ when permuted to position $l$.
        '''

        # initialize variables
        n_features = x.reshape(x.shape[0], -1).shape[1]
        gamma_matrix = np.zeros((n_features, n_features))
        sb_values = np.zeros((n_features))
        os_values = np.zeros((n_features))

        # verbosity
        if verbose:
            batch_iterator = tqdm(range(n_features))
        else:
            batch_iterator = range(n_features)

        # iterate over all features
        if len(self.exclude_list) == 0:
            for i in batch_iterator:
                gamma_matrix[i, :], os_values[i], sb_values[i] = self._calc_gamma_i(x, feat_i = i, time_index = time_index)

        # if there are features to be excluded
        else:
            for i in batch_iterator:
                if x[0, i] in self.exclude_list:  # if there are special tokens to exclude for shapley calculation
                    gamma_matrix[i, :], os_values[i], sb_values[i] = np.zeros((n_features)), 0, 0
                else:
                    gamma_matrix[i, :], os_values[i], sb_values[i] = self._calc_gamma_i(x, feat_i = i, time_index = time_index)

        return gamma_matrix, os_values, sb_values