import torch
import numpy as np
import pandas as pd
import logging
import copy
import itertools
import warnings
import os
import sys

import shap
from shap.utils._legacy import convert_to_instance, convert_to_model, match_instance_to_data, match_model_to_data
from scipy.special import binom
from sklearn.linear_model import LassoLarsIC, Lasso, lars_path
from scipy.special import binom


import math
from shared_utils import utils


log = logging.getLogger('shap')

# adapted from https://github.com/shap/shap
class ordshap(shap.KernelExplainer):
    def __init__(self, model, data, reduce_duplicate_permutations = True, **kwargs):
        super().__init__(model, data, **kwargs)
        '''
        args:
            model: function that takes samples (Numpy matrix of dimension n x #features) and returns a numpy matrix (dimension n x 1).
            data: np array of dimension 1 x #features representing the null feature values.
            nsamples (int): (optional) number of samples for calculation Shapley Values (excluding permutations). If not specified, will be determined using KernelSHAP algorithm.
            reduce_duplicate_permutations: if True, combine duplicate permutations and apply weighting. Note: This assumes that permuting the baseline value to different positions has no effect on model output.

        '''
        assert data.shape[0] == 1, 'background samples must be dimension 1 x #features (multiple background samples not currently supported.)'
        self.reduce_duplicate_permutations = reduce_duplicate_permutations

    def explain(self, incoming_instance, permutation_weighting = None, n_perm_samples = 1000, **kwargs):
        '''
        calculate ord-shap values for a given sample

        args:
            incoming instance (NP array): Dimension 1 x #features. The sample to explain.
            j (int): Optional. If using bivariate explanation, the feature index to condition on. If j = None, the algorithm calculates interactions for all features, resulting i a matrix of dimension #features x #features.
            
            permutation_weighting [NOT YET IMPLEMENTED] (str): None, 'likelihood'. Weighting method for permuted samples.
                None: uses uniform weighting.
                likelihood: uses model likelihood. model.likelihood must output likelihood values
            n_perm_samples (int): number of permutations to sample. Total number of samples = n_perm_samples * nsamples

        return:
            Either univariate or bivariate explanations.
            
        '''
        self.permutation_weighting = permutation_weighting

        # convert incoming input to a standardized iml object
        instance = convert_to_instance(incoming_instance)
        match_instance_to_data(instance, self.data)

        self.varyingInds = self.varying_groups(instance.x)
        if self.data.groups is None:
            self.varyingFeatureGroups = np.array([i for i in self.varyingInds])
            self.M = self.varyingFeatureGroups.shape[0]
        else:
            self.varyingFeatureGroups = [self.data.groups[i] for i in self.varyingInds]
            self.M = len(self.varyingFeatureGroups)
            groups = self.data.groups
            # convert to numpy array as it is much faster if not jagged array (all groups of same length)
            if self.varyingFeatureGroups and all(len(groups[i]) == len(groups[0]) for i in self.varyingInds):
                self.varyingFeatureGroups = np.array(self.varyingFeatureGroups)
                # further performance optimization in case each group has a single value
                if self.varyingFeatureGroups.shape[1] == 1:
                    self.varyingFeatureGroups = self.varyingFeatureGroups.flatten()
    
        # check if total number of permutations is less than n_perm_samples
        if math.factorial(self.M) < n_perm_samples:
            self.n_perm_samples = math.factorial(self.M)
        else:
            self.n_perm_samples = n_perm_samples

        # find f(x)
        if self.keep_index:
            model_out = self.model.f(instance.convert_to_df())
        else:
            model_out = self.model.f(instance.x)
        if isinstance(model_out, (pd.DataFrame, pd.Series)):
            model_out = model_out.values
        self.fx = model_out[0]

        if not self.vector_out:
            self.fx = np.array([self.fx])

        # calculate \bar v(\sigma_N)
        perm_samples = utils.sample_permutation(n = self.n_perm_samples*10, d = instance.x.shape[1], reduce_perm_samples = True) # sample permutations
        x = torch.tensor(instance.x).expand(perm_samples.shape[0], -1)
        x = torch.gather(x, dim = 1, index = torch.tensor(perm_samples)) # apply permutations to sample
        x = utils.tensor2numpy(x)
        model_out = self.model.f(x)
        self.fvbar = model_out.mean(axis = 0)

        self.l1_reg = kwargs.get("l1_reg", "auto")

        # pick a reasonable number of samples if the user didn't specify how many they wanted
        self.nsamples = kwargs.get("nsamples", "auto")
        if self.nsamples == "auto":
            self.nsamples = (2 * self.M + 2**11)*2

        # if we have enough samples to enumerate all subsets then ignore the unneeded samples
        self.max_samples = 2 ** 30
        if self.M <= 30:
            self.max_samples = 2 ** self.M - 2
            if self.nsamples > self.max_samples:
                self.nsamples = self.max_samples

        # reserve space for some of our computations
        self.allocate()

        # weight the different subset sizes
        num_subset_sizes = int(np.ceil((self.M - 1) / 2.0))
        num_paired_subset_sizes = int(np.floor((self.M - 1) / 2.0))
        weight_vector = np.array([(self.M - 1.0) / (i * (self.M - i)) for i in range(1, num_subset_sizes + 1)])
        weight_vector[:num_paired_subset_sizes] *= 2
        weight_vector /= np.sum(weight_vector)
        log.debug("weight_vector = {0}".format(weight_vector))
        log.debug("num_subset_sizes = {0}".format(num_subset_sizes))
        log.debug("num_paired_subset_sizes = {0}".format(num_paired_subset_sizes))
        log.debug("M = {0}".format(self.M))

        # fill out all the subset sizes we can completely enumerate
        # given nsamples*remaining_weight_vector[subset_size]
        num_full_subsets = 0
        num_samples_left = self.nsamples
        group_inds = np.arange(self.M, dtype='int64')
        mask = np.zeros(self.M)
        remaining_weight_vector = copy.copy(weight_vector)
        for subset_size in range(1, num_subset_sizes + 1):

            # determine how many subsets (and their complements) are of the current size
            nsubsets = binom(self.M, subset_size)
            if subset_size <= num_paired_subset_sizes: nsubsets *= 2
            log.debug("subset_size = {0}".format(subset_size))
            log.debug("nsubsets = {0}".format(nsubsets))
            log.debug("self.nsamples*weight_vector[subset_size-1] = {0}".format(
                num_samples_left * remaining_weight_vector[subset_size - 1]))
            log.debug("self.nsamples*weight_vector[subset_size-1]/nsubsets = {0}".format(
                num_samples_left * remaining_weight_vector[subset_size - 1] / nsubsets))

            # see if we have enough samples to enumerate all subsets of this size
            if num_samples_left * remaining_weight_vector[subset_size - 1] / nsubsets >= 1.0 - 1e-8:
                num_full_subsets += 1
                num_samples_left -= nsubsets

                # rescale what's left of the remaining weight vector to sum to 1
                if remaining_weight_vector[subset_size - 1] < 1.0:
                    remaining_weight_vector /= (1 - remaining_weight_vector[subset_size - 1])

                # add all the samples of the current subset size
                w = weight_vector[subset_size - 1] / binom(self.M, subset_size)
                if subset_size <= num_paired_subset_sizes: w /= 2.0
                for inds in itertools.combinations(group_inds, subset_size):
                    mask[:] = 0.0
                    mask[np.array(inds, dtype='int64')] = 1.0
                    self.addsample(instance.x, mask, w)
                    if subset_size <= num_paired_subset_sizes:
                        mask[:] = np.abs(mask - 1)
                        self.addsample(instance.x, mask, w)
            else:
                break
        log.info("num_full_subsets = {0}".format(num_full_subsets))

        # add random samples from what is left of the subset space
        nfixed_samples = self.nsamplesAdded
        samples_left = self.nsamples - self.nsamplesAdded
        log.debug("samples_left = {0}".format(samples_left))
        if num_full_subsets != num_subset_sizes:
            remaining_weight_vector = copy.copy(weight_vector)
            remaining_weight_vector[:num_paired_subset_sizes] /= 2 # because we draw two samples each below
            remaining_weight_vector = remaining_weight_vector[num_full_subsets:]
            remaining_weight_vector /= np.sum(remaining_weight_vector)
            log.info("remaining_weight_vector = {0}".format(remaining_weight_vector))
            log.info("num_paired_subset_sizes = {0}".format(num_paired_subset_sizes))
            ind_set = np.random.choice(len(remaining_weight_vector), 4 * samples_left, p=remaining_weight_vector)
            ind_set_pos = 0
            used_masks = {}
            while samples_left > 0 and ind_set_pos < len(ind_set):
                mask.fill(0.0)
                ind = ind_set[ind_set_pos] # we call np.random.choice once to save time and then just read it here
                ind_set_pos += 1
                subset_size = ind + num_full_subsets + 1
                mask[np.random.permutation(self.M)[:subset_size]] = 1.0

                # only add the sample if we have not seen it before, otherwise just
                # increment a previous sample's weight
                mask_tuple = tuple(mask)
                new_sample = False
                if mask_tuple not in used_masks:
                    new_sample = True
                    used_masks[mask_tuple] = self.nsamplesAdded
                    samples_left -= 1
                    self.addsample(instance.x, mask, 1.0)
                else:
                    self.kernelWeights[used_masks[mask_tuple]] += 1.0

                # add the compliment sample
                if samples_left > 0 and subset_size <= num_paired_subset_sizes:
                    mask[:] = np.abs(mask - 1)

                    # only add the sample if we have not seen it before, otherwise just
                    # increment a previous sample's weight
                    if new_sample:
                        samples_left -= 1
                        self.addsample(instance.x, mask, 1.0)
                    else:
                        # we know the compliment sample is the next one after the original sample, so + 1
                        self.kernelWeights[used_masks[mask_tuple] + 1] += 1.0

            # normalize the kernel weights for the random samples to equal the weight left after
            # the fixed enumerated samples have been already counted
            weight_left = np.sum(weight_vector[num_full_subsets:])
            log.info("weight_left = {0}".format(weight_left))
            self.kernelWeights[nfixed_samples:] *= weight_left / self.kernelWeights[nfixed_samples:].sum()

        # execute the model on the synthetic samples we have created
        self.run()

        # solve then expand the feature importance (Shapley value) vector to contain the non-varying features
        sb = np.zeros((self.data.groups_size, self.D))
        os = np.zeros((self.data.groups_size, self.D))

        for d in range(self.D):
            sb_tmp = self.solve1(self.nsamples / self.max_samples, d) # order-shap mean
            os_tmp = self.solve2(sb_tmp, d) # order-shap coefficient
            sb[self.varyingInds, d] = sb_tmp
            os[self.varyingInds, d] = os_tmp

        if not self.vector_out:
            sb = np.squeeze(sb, axis=1)
            os = np.squeeze(os, axis=1)
        return os, sb


    #===========================================================================

    def reduce_duplicates(self, maskMatrix, perm_samples):
        '''
        return indices of unique permutations for filtering
        '''
        n_samples = perm_samples.shape[-1]
        
        unique_idx = []
        perm_weights = []
        for i, mask in enumerate(maskMatrix):
            perm_samples_masked = np.array(perm_samples[i,...].transpose(0,1)) # n_permutations x n_features
            masked_feats = np.where(mask == 0)[0]
            perm_samples_masked[np.isin(perm_samples_masked, masked_feats)] = -1 # mask out features in N\S
            _, perm_index, perm_counts = np.unique(perm_samples_masked, axis = 0, return_index = True, return_counts = True)
            unique_idx.append(perm_index + n_samples * i) # save indices of unique permutations, adjusted for reshaped data
            perm_weights.append((np.zeros(len(perm_index)) + len(perm_index))**-1)

        return np.concatenate(unique_idx), np.concatenate(perm_weights)

    def run(self):
        '''
        get model output for permuted samples
        '''
        data = self.synth_data[self.nsamplesRun*self.N:self.nsamplesAdded*self.N,:]
        
        # draw permutation samples
        perm_samples = torch.tensor(utils.sample_permutation_3d(data.shape[0], data.shape[1], self.n_perm_samples, reduce_perm_samples = True)) # sample permutations

        # apply permutations to data
        data = torch.tensor(data).unsqueeze(-1).expand(-1,-1,perm_samples.shape[-1]) # n_samples x n_features x n_permutations
        data = torch.gather(data, dim = 1, index = perm_samples) # apply permutations to sample. n_ssamples x n_features x n_permutations
        
        # reshape data, perm_samples, and maskMatrix, kernelWeights to (n_samples * n_permutations) x n_features
        data = data.transpose(1,2)  # n_samples  x n_permutations x n_features
        data = data.reshape(-1,data.shape[-1]) # (n_samples * n_permutations) x n_features
        data = utils.tensor2numpy(data)
        perm_samples = perm_samples.transpose(1,2)
        K, P, d = perm_samples.shape # number of subset samples, permutations, features
        perm_samples = perm_samples.reshape(-1,perm_samples.shape[-1])  # (n_samples  * n_permutations) x n_features
        self.maskMatrix_perm = np.expand_dims(self.maskMatrix, 1).repeat(self.n_perm_samples,axis = 1).reshape(-1, self.M).astype('int') # expand mask matrix to match permutations
        self.kernelWeights_perm = np.expand_dims(self.kernelWeights, 1).repeat(self.n_perm_samples,axis = 1).reshape(-1)

        # Calculate Permutation Inverse
        self.PermInverseMatrix = utils.invert_permutation_matrix(perm_samples)
        # self.PermInverseMatrix = self.PermInverseMatrix.reshape(perm_samples.shape)
        self.PermInverseMatrix +=1 # increment inverse matrix by 1 (first position = 1 rather than 0)
        self.PermInverseMatrix = utils.tensor2numpy(self.PermInverseMatrix)
        self.PermInverseMatrix = self.PermInverseMatrix - self.PermInverseMatrix.mean(axis = 1, keepdims = True) # center around 0

        self.PermInverseMatrix *= self.maskMatrix_perm# zero out position idx for 'unselected' features

        # Model output
        modelOut = self.model.f(data)
        if isinstance(modelOut, (pd.DataFrame, pd.Series)):
            modelOut = modelOut.values

        self.ey_perm = modelOut # model output for each permutation

        if len(modelOut.shape)==1:
            modelOut = modelOut.reshape(K, P)
        else:
            modelOut = modelOut.reshape([K, P] + list(modelOut.shape[1:]))
        modelOut = modelOut.mean(axis = 1)
        self.ey = modelOut # model output, averaged over permutations
        
    def feature_selection(self, fraction_evaluated, dim):

        #===========================================================================
        # Enforce constraint for phi_0

        eyAdj = self.linkfv(self.ey[:,dim]) - self.link.f(self.fnull[dim])

        #===========================================================================
        # Feature Selection

        nonzero_inds = np.arange(self.M)
        log.debug("fraction_evaluated = {0}".format(fraction_evaluated))
        if (self.l1_reg not in ["auto", False, 0]) or (fraction_evaluated < 0.2 and self.l1_reg == "auto"):
            w_sqrt_aug = np.sqrt(self.kernelWeights)
            eyAdj_aug = eyAdj.copy()
            eyAdj_aug *= w_sqrt_aug
            mask_aug = np.transpose(w_sqrt_aug * np.transpose(self.PermInverseMatrix))

            # select a fixed number of top features
            if isinstance(self.l1_reg, str) and self.l1_reg.startswith("num_features("):
                r = int(self.l1_reg[len("num_features("):-1])
                nonzero_inds = lars_path(mask_aug, eyAdj_aug, max_iter=r)[1]

            # use an adaptive regularization method
            elif self.l1_reg == "auto" or self.l1_reg == "bic" or self.l1_reg == "aic":
                c = "aic" if self.l1_reg == "auto" else self.l1_reg
                nonzero_inds = np.nonzero(LassoLarsIC(criterion=c).fit(mask_aug, eyAdj_aug).coef_)[0]

            # use a fixed regularization coeffcient
            else:
                nonzero_inds = np.nonzero(Lasso(alpha=self.l1_reg).fit(mask_aug, eyAdj_aug).coef_)[0]

        if len(nonzero_inds) == 0: warnings.warn('Feature Selection returned 0 features.')
            # return np.zeros(self.M), np.ones(self.M)
        self.nonzero_inds = nonzero_inds

    def solve1(self, fraction_evaluated, dim):
        eyAdj = self.linkfv(self.ey[:, dim]) - self.link.f(self.fnull[dim])
        s = np.sum(self.maskMatrix, 1)

        # do feature selection if we have not well enumerated the space
        nonzero_inds = np.arange(self.M)

        # eliminate one variable with the constraint that all features sum to the output
        eyAdj2 = eyAdj - self.maskMatrix[:, nonzero_inds[-1]] * (
            self.link.f(self.fvbar[dim]) - self.link.f(self.fnull[dim])
        )
        etmp = np.transpose(np.transpose(self.maskMatrix[:, nonzero_inds[:-1]]) - self.maskMatrix[:, nonzero_inds[-1]])
        log.debug(f"{etmp[:4, :] = }")

        # solve a weighted least squares equation to estimate phi
        # least squares:
        #     phi = min_w ||W^(1/2) (y - X w)||^2
        # the corresponding normal equation:
        #     (X' W X) phi = X' W y
        # with
        #     X = etmp
        #     W = np.diag(self.kernelWeights)
        #     y = eyAdj2
        #
        # We could just rely on sciki-learn
        #     from sklearn.linear_model import LinearRegression
        #     lm = LinearRegression(fit_intercept=False).fit(etmp, eyAdj2, sample_weight=self.kernelWeights)
        # Under the hood, as of scikit-learn version 1.3, LinearRegression still uses np.linalg.lstsq and
        # there are more performant options. See https://github.com/scikit-learn/scikit-learn/issues/22855.
        y = np.asarray(eyAdj2)
        X = etmp
        WX = self.kernelWeights[:, None] * X
        try:
            w = np.linalg.solve(X.T @ WX, WX.T @ y)
        except np.linalg.LinAlgError:
            warnings.warn(
                "Linear regression equation is singular, a least squares solutions is used instead.\n"
                "To avoid this situation and get a regular matrix do one of the following:\n"
                "1) turn up the number of samples,\n"
                "2) turn up the L1 regularization with num_features(N) where N is less than the number of samples,\n"
                "3) group features together to reduce the number of inputs that need to be explained."
            )
            # XWX = np.linalg.pinv(X.T @ WX)
            # w = np.dot(XWX, np.dot(np.transpose(WX), y))
            sqrt_W = np.sqrt(self.kernelWeights)
            w = np.linalg.lstsq(sqrt_W[:, None] * X, sqrt_W * y, rcond=None)[0]
        log.debug(f"{np.sum(w) = }")
        log.debug(
            f"self.link(self.fvbar) - self.link(self.fnull) = {self.link.f(self.fvbar[dim]) - self.link.f(self.fnull[dim])}"
        )
        log.debug(f"self.fvbar = {self.fvbar[dim]}")
        log.debug(f"self.link(self.fvbar) = {self.link.f(self.fvbar[dim])}")
        log.debug(f"self.fnull = {self.fnull[dim]}")
        log.debug(f"self.link(self.fnull) = {self.link.f(self.fnull[dim])}")
        
        ####################3 <---------------------
        # calculate shapley value for removed feature
        phi = np.zeros(self.M)
        phi[nonzero_inds[:-1]] = w
        phi[nonzero_inds[-1]] = (self.link.f(self.fvbar[dim]) - self.link.f(self.fnull[dim])) - sum(w)
        log.info(f"{phi = }")

        # clean up any rounding errors
        for i in range(self.M):
            if np.abs(phi[i]) < 1e-10:
                phi[i] = 0

        return phi

    def solve2(self, sb, dim):
        '''
        solve least squares minimization to calculate attributions
        '''
        #===========================================================================
        eyAdj = self.linkfv(self.ey_perm[:,dim]) - self.link.f(self.fnull[dim])
        fnull = self.fnull[dim]
        etmp = self.PermInverseMatrix

        #===========================================================================
        # Apply precalculated SB values
        eyAdj2 = eyAdj - self.maskMatrix_perm @ sb

        #===========================================================================
        # Least Squares Calculation

        y = np.asarray(eyAdj2)
        X = etmp
        WX = self.kernelWeights_perm[:, None] * X
        try:
            w = np.linalg.solve(X.T @ WX, WX.T @ y)
        except np.linalg.LinAlgError:
            sqrt_W = np.sqrt(self.kernelWeights_perm)
            w = np.linalg.lstsq(sqrt_W[:, None] * X, sqrt_W * y, rcond=None)[0]

        #===========================================================================
        # Format Output

        # clean up any rounding errors
        w[np.abs(w) < 1e-10] = 0

        return w

