CUDA_VISIBLE_DEVICES=0 python3 train.py ./configs/ditm.yaml \
--train__eval \
--load_from_checkpoint results/ditm.ckpt