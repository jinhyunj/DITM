import torch
import torch.nn as nn
from torch.autograd import Variable
import numpy as np


def get_sim(images, captions):
    similarities = images.mm(captions.t())
    return similarities


class AdaTripLoss(nn.Module):

    def __init__(self, max_violation=False, tau=5.5, w_order=0.07):
        super(AdaTripLoss, self).__init__()
        self.max_violation = max_violation
        self.tau = tau
        self.w_order = w_order

    def max_violation_on(self):
        self.max_violation = True
        print('With max violation.')

    def max_violation_off(self):
        self.max_violation = False
        print('Without max violation.')

    def forward(self, im, s, tfidf, **kwargs):
        if isinstance(im, dict):
            im = im['mean']
            s = s['mean']
        
        tfidf = tfidf.unsqueeze(1)

        if self.training and self.w_order:
            s = s[0::2, :]
            tfidf = tfidf[0::2, :]

        # compute image-sentence score matrix
        scores = get_sim(im, s)
        diagonal = scores.diag().view(im.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        tfidf_d1 = tfidf.expand_as(scores)
        tfidf_d2 = tfidf_d1.t()

        margin_s = (tfidf_d2+tfidf_d1)/self.tau
        margin_im = 2*tfidf_d2/self.tau

        # caption retrieval
        cost_s = (margin_s + scores - d1).clamp(min=0)
        # image retrieval
        cost_im = (margin_im + scores - d2).clamp(min=0)

        # clear diagonals
        mask = torch.eye(scores.size(0)) > .5
        _I = Variable(mask)
        if torch.cuda.is_available():
            _I = _I.cuda()
        cost_s = cost_s.masked_fill_(_I, 0)
        cost_im = cost_im.masked_fill_(_I, 0)

        # keep the maximum violating negative for each query
        if self.max_violation:
            cost_s = cost_s.max(1)[0]
            cost_im = cost_im.max(0)[0]

        loss = cost_s.sum() + cost_im.sum()
            
        loss_dict = {
            'loss': loss.data
        }
        return loss, loss_dict
