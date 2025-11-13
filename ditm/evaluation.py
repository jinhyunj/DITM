import os
import warnings

import numpy as np
import torch

from eccv_caption import Metrics


def compute_matmul_sims(images, captions, to_double=False):
    if to_double:
        images = images.astype(np.float64)
        captions = captions.astype(np.float64)
    similarities = np.matmul(images, np.matrix.transpose(captions))
    return similarities


def eval_all(sims, data_path, target_metrics=None, Ks=None):
    metric = Metrics()

    if not torch.is_tensor(sims):
        sims = torch.from_numpy(sims)

    cxc_annot_base = os.path.join(data_path, 'cxc_annots')
    img_id_path = os.path.join(cxc_annot_base, 'testall_ids.txt')
    cap_id_path = os.path.join(cxc_annot_base, 'testall_capids.txt')

    with open(img_id_path) as f:
        all_iids = f.readlines()
        all_iids = all_iids[::5]
    with open(cap_id_path) as f:
        all_cids = f.readlines()

    all_cids = np.array([int(_id) for _id in all_cids])
    all_iids = np.array([int(_id) for _id in all_iids])
    if sims.shape[0] != 5000:
        warnings.warn(
            f'[warning] Unexpected sims shape: {sims.shape=} {len(all_cids)=} {len(all_iids)=}'
        )

    K = 500
    i2t_ret = {}
    t2i_ret = {}

    for idx, iid in enumerate(all_iids):
        values, indices = sims[idx, :].topk(K)
        indices = indices.detach().cpu().numpy()
        i2t_ret[int(iid)] = [int(cid) for cid in all_cids[indices]]

    for idx, cid in enumerate(all_cids):
        values, indices = sims[:, idx].topk(K)
        indices = indices.detach().cpu().numpy()
        t2i_ret[int(cid)] = [int(iid) for iid in all_iids[indices]]

    if not target_metrics:
        target_metrics = ('eccv_r1', 'eccv_map_at_r', 'eccv_rprecision',
                          'coco_1k_recalls',
                          'coco_5k_recalls', 'cxc_recalls')
    if not Ks:
        Ks = (1, 5, 10)
    scores = metric.compute_all_metrics(
        i2t_ret, t2i_ret,
        target_metrics=target_metrics,
        Ks=Ks,
        verbose=False
    )
    return scores


def eval_mod(sims, query_ids, gallery_ids, mod, K=500):
    metric = Metrics()

    if not torch.is_tensor(sims):
        sims = torch.from_numpy(sims)

    ret = {}

    for idx, qid in enumerate(query_ids):
        values, indices = sims[idx, :].topk(K)
        indices = indices.detach().cpu().numpy()
        ret[int(qid)] = [int(gid) for gid in gallery_ids[indices]]

    if mod == 'img':
        modality = 'i2t'
    elif mod == 'cap':
        modality = 't2i'

    retrieved_items = {modality: ret}
    metric.coco_gts = {modality: {k: v for k, v in metric.coco_gts[modality].items(
    ) if int(k) in retrieved_items[modality].keys()}}
    metric.cxc_gts = {modality: {k: v for k, v in metric.cxc_gts[modality].items(
    ) if int(k) in retrieved_items[modality].keys()}}
    metric.eccv_gts = {modality: {k: v for k, v in metric.eccv_gts[modality].items(
    ) if int(k) in retrieved_items[modality].keys()}}
    coco_5k_r1 = metric.coco_5k_recalls(retrieved_items, modality, 1)
    cxc_r1 = metric.cxc_recalls(retrieved_items, modality, 1)
    eccv_metrics = metric.eccv_metrics(retrieved_items, modality)
    scores = {
        'coco_5k_r1': coco_5k_r1,
        'cxc_r1': cxc_r1,
        'eccv_map_at_r': eccv_metrics['eccv_map_at_r'],
        'eccv_r1': eccv_metrics['eccv_r1'],
    }
    return scores


def eval_i2t_val(npts, sims, return_ranks=False, mode='coco'):
    """
    Images->Text (Image Annotation)
    Images: (N, n_region, d) matrix of images
    Captions: (5N, max_n_word, d) matrix of captions
    CapLens: (5N) array of caption lengths
    sims: (N, 5N) matrix of similarity im-cap
    """
    ranks = np.zeros(npts)
    top1 = np.zeros(npts)
    for index in range(npts):
        inds = np.argsort(sims[index])[::-1]
        if mode == 'coco':
            rank = 1e20
            for i in range(5 * index, 5 * index + 5, 1):
                tmp = np.where(inds == i)[0][0]
                if tmp < rank:
                    rank = tmp
            ranks[index] = rank
            top1[index] = inds[0]
        else:
            rank = np.where(inds == index)[0][0]
            ranks[index] = rank
            top1[index] = inds[0]

    # Compute metrics
    r1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    medr = np.floor(np.median(ranks)) + 1
    meanr = ranks.mean() + 1

    if return_ranks:
        return (r1, r5, r10, medr, meanr), (ranks, top1)
    else:
        return (r1, r5, r10, medr, meanr)


def eval_t2i_val(npts, sims, return_ranks=False, mode='coco'):
    """
    Text->Images (Image Search)
    Images: (N, n_region, d) matrix of images
    Captions: (5N, max_n_word, d) matrix of captions
    CapLens: (5N) array of caption lengths
    sims: (N, 5N) matrix of similarity im-cap
    """
    # npts = images.shape[0]

    if mode == 'coco':
        ranks = np.zeros(5 * npts)
        top1 = np.zeros(5 * npts)
    else:
        ranks = np.zeros(npts)
        top1 = np.zeros(npts)

    # --> (5N(caption), N(image))
    sims = sims.T

    for index in range(npts):
        if mode == 'coco':
            for i in range(5):
                inds = np.argsort(sims[5 * index + i])[::-1]
                ranks[5 * index + i] = np.where(inds == index)[0][0]
                top1[5 * index + i] = inds[0]
        else:
            inds = np.argsort(sims[index])[::-1]
            ranks[index] = np.where(inds == index)[0][0]
            top1[index] = inds[0]

    # Compute metrics
    r1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    medr = np.floor(np.median(ranks)) + 1
    meanr = ranks.mean() + 1
    if return_ranks:
        return (r1, r5, r10, medr, meanr), (ranks, top1)
    else:
        return (r1, r5, r10, medr, meanr)


def eval_coco_test_loader(sims, data_path):
    target_metrics = (
        'eccv_r1', 'eccv_map_at_r', 'eccv_rprecision',
        'coco_1k_recalls', 'coco_5k_recalls', 'cxc_recalls')
    Ks = (1, 5, 10)
    scores = eval_all(sims, data_path, target_metrics=target_metrics, Ks=Ks)

    scores['coco_1k'] = {'rsum': 0}
    for modality in ('i2t', 't2i'):
        for K in (1, 5, 10):
            scores['coco_1k']['rsum'] += scores[f'coco_1k_r{K}'][modality]

    report_dict = {}
    for metric_name, metric_dict in scores.items():
        avg_value = 0
        for modality, value in metric_dict.items():
            report_dict[f'eval_{modality}/{metric_name}'] = value * 100
            avg_value += (value * 100)
        avg_value /= len(metric_dict)
        report_dict[f'eval_avg/{metric_name}'] = avg_value
    return report_dict


def eval_cxc(images, captions, data_path):
    import json
    cxc_annot_base = os.path.join(data_path, 'cxc_annots')
    img_id_path = os.path.join(cxc_annot_base, 'testall_ids.txt')
    cap_id_path = os.path.join(cxc_annot_base, 'testall_capids.txt')

    images = images[::5, :]

    with open(img_id_path) as f:
        img_ids = f.readlines()
    with open(cap_id_path) as f:
        cap_ids = f.readlines()

    img_ids = [img_id.strip() for i, img_id in enumerate(img_ids) if i % 5 == 0]
    cap_ids = [cap_id.strip() for cap_id in cap_ids]

    with open(os.path.join(cxc_annot_base, 'cxc_it.json')) as f_it:
        cxc_it = json.load(f_it)
    with open(os.path.join(cxc_annot_base, 'cxc_i2i.json')) as f_i2i:
        cxc_i2i = json.load(f_i2i)
    with open(os.path.join(cxc_annot_base, 'cxc_t2t.json')) as f_t2t:
        cxc_t2t = json.load(f_t2t)

    sims = compute_matmul_sims(images.cpu().numpy().copy(), captions.cpu().numpy().copy())
    t2i_recalls = cxc_inter(sims.T, img_ids, cap_ids, cxc_it['t2i'])
    i2t_recalls = cxc_inter(sims, cap_ids, img_ids, cxc_it['i2t'])

    i2i_recalls = cxc_intra(images.cpu().numpy().copy(), img_ids, cxc_i2i)
    t2t_recalls = cxc_intra(captions.cpu().numpy().copy(), cap_ids, cxc_t2t, text=True)

    return t2i_recalls, i2t_recalls, i2i_recalls, t2t_recalls


def cxc_inter(sims, data_ids, query_ids, annot):
    ranks = list()
    for idx, query_id in enumerate(query_ids):
        if query_id not in annot:
            raise ValueError('unexpected query id {}'.format(query_id))
        pos_data_ids = annot[query_id]
        pos_data_ids = [pos_data_id for pos_data_id in pos_data_ids if str(pos_data_id[0]) in data_ids]
        pos_data_indices = [data_ids.index(str(pos_data_id[0])) for pos_data_id in pos_data_ids]
        rank = 1e20
        inds = np.argsort(sims[idx])[::-1]
        for pos_data_idx in pos_data_indices:
            tmp = np.where(inds == pos_data_idx)[0][0]
            if tmp < rank:
                rank = tmp
        ranks.append(rank)
    ranks = np.array(ranks)
    r1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    
    return [r1, r5, r10]


def cxc_intra(embs, data_ids, annot, text=False):
    pos_thresh = 3.0 if text else 2.5 # threshold for positive pairs according to the CxC paper

    sims = compute_matmul_sims(embs, embs)
    np.fill_diagonal(sims, 0)

    ranks = list()
    for idx, data_id in enumerate(data_ids):
        sim_items = annot[data_id]
        pos_items = [item for item in sim_items if item[1] >= pos_thresh]
        rank = 1e20
        inds = np.argsort(sims[idx])[::-1]
        if text:
            coco_pos = list(range(idx // 5 * 5, (idx // 5 + 1) * 5))
            coco_pos.remove(idx)
            pos_indices = coco_pos
            pos_indices.extend([data_ids.index(str(pos_item[0])) for pos_item in pos_items])
        else:
            pos_indices = [data_ids.index(str(pos_item[0])) for pos_item in pos_items]
            if len(pos_indices) == 0:  # skip it since there is positive example in the annotation
                continue
        for pos_idx in pos_indices:
            tmp = np.where(inds == pos_idx)[0][0]
            if tmp < rank:
                rank = tmp
        ranks.append(rank)

    ranks = np.array(ranks)
    r1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    
    return [r1, r5, r10]

