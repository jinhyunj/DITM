import torch
import torch.nn as nn


def batchwise_cdist(samples1, samples2, eps=1e-6):
    batch_size = samples1.size(0)
    return torch.sqrt(((samples1 - samples2) ** 2).sum(-1) + eps).view(batch_size, -1)


class OrderLoss(nn.Module):

    def __init__(self, ):
        super(OrderLoss, self).__init__()

    def forward(self, im, s, tfidf, **kwargs):
        if isinstance(im, dict):
            im = im['mean']
            s = s['mean']
        
        tfidf = tfidf.unsqueeze(1)

        s_extra = s[1::2, :]
        s = s[0::2, :]

        tfidf_extra = tfidf[1::2, :]
        tfidf = tfidf[0::2, :]

        dist = batchwise_cdist(im, s)
        dist_extra = batchwise_cdist(im, s_extra)

        tfidf = tfidf.clamp(min=1e-4)
        tfidf_extra = tfidf_extra.clamp(min=1e-4)

        loss = (torch.log(dist_extra/dist) - torch.log(tfidf/tfidf_extra)).pow(2)
            
        return loss.sum()
