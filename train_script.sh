CUDA_VISIBLE_DEVICES=0 python3 train.py ./configs/ditm.yaml \
--dataloader__data_name coco \
--dataloader__data_path data/coco \
--train__expname ditm
