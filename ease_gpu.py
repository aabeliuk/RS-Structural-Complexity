"""
GPU computation for RecBole's EASE (2026-12-09). RecBole's EASE computes the item x item inverse with
numpy and the full-ranking scores with scipy/numpy on the CPU whatever the configured device. This patch
computes, for catalogs of at most MAX_ITEMS items, the same quantities on the GPU in float32 (as RecBole,
which builds G in float32):
  G = X^T X + reg I;  P = G^{-1} (Cholesky);  B = P / -diag(P);  diag(B) = 0;   scores(user) = X[user] @ B
Larger catalogs keep the CPU path. Enabled with RS_EASE_GPU=1 in the run process (see patch()).
"""
import os

import numpy as np
import scipy.sparse as sp
import torch

MAX_ITEMS = 25000


def patch():
    from recbole.model.general_recommender import ease as M
    orig_init, orig_full = M.EASE.__init__, M.EASE.full_sort_predict

    def __init__(self, config, dataset):
        n_items = dataset.item_num
        if n_items > MAX_ITEMS or not torch.cuda.is_available():
            self._ease_gpu = False
            return orig_init(self, config, dataset)
        super(M.EASE, self).__init__(config, dataset)
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        X = dataset.inter_matrix(form='csr').astype(np.float32)
        dev = torch.device('cuda')
        G = torch.tensor((X.T @ X).toarray(), dtype=torch.float32, device=dev)
        G += config['reg_weight'] * torch.eye(G.shape[0], dtype=torch.float32, device=dev)
        L = torch.linalg.cholesky(G)               # G is symmetric positive definite (X^T X + reg I)
        del G
        P = torch.cholesky_inverse(L)              # P = G^{-1}; at most two n x n matrices in memory
        del L
        P.div_(-torch.diagonal(P).clone())         # B = P / -diag(P) (column-wise, as in RecBole)
        P.fill_diagonal_(0.0)
        self.item_similarity_gpu = P
        self.item_similarity = None
        self.interaction_matrix = X
        self.other_parameter_name = ['interaction_matrix']
        self.device = config.device
        self._ease_gpu = True

    def full_sort_predict(self, interaction):
        if not getattr(self, '_ease_gpu', False):
            return orig_full(self, interaction)
        user = interaction[self.USER_ID].cpu().numpy()
        x = torch.tensor(self.interaction_matrix[user, :].toarray(), dtype=torch.float32, device=self.item_similarity_gpu.device)
        return (x @ self.item_similarity_gpu).flatten().cpu()

    M.EASE.__init__ = __init__
    M.EASE.full_sort_predict = full_sort_predict


if os.environ.get('RS_EASE_GPU') == '1':
    patch()
