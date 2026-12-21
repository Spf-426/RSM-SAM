# RSM-SAM: SAM2-Based Region–Scale Modeling Network for Salient Object Detection in Optical Remote Sensing Images

## Requirements

- Python 3.10+, PyTorch, torchvision
- [SAM2](https://github.com/facebookresearch/sam2) with SAM2.1 Hiera-Large weights for inference

```bash
pip install -r requirements.txt
```

## Results reported in the paper

| Dataset | $S_\alpha$ ↑ | $F_\beta^{\max}$ ↑ | $F_\beta^{\mathrm{mean}}$ ↑ | $E_\xi^{\max}$ ↑ | $E_\xi^{\mathrm{mean}}$ ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EORSSD | 0.9435 | 0.8993 | 0.8828 | 0.9828 | 0.9788 | 0.0046 |
| ORSSD | 0.9539 | 0.9336 | 0.9184 | 0.9889 | 0.9870 | 0.0054 |
| ORSI-4199 | 0.8923 | 0.8902 | 0.8791 | 0.9542 | 0.9492 | 0.0253 |

## Saliency Maps

EORSSD, ORSSD and ORSI-4199 · Baidu Pan link pending
<!-- Replace the line above with: EORSSD, ORSSD and ORSI-4199 · [Baidu Pan](MAPS_URL) (Code: MAPS_CODE) -->

## Evaluation

```bash
python eval.py --pred-path predictions/EORSSD --gt-path data/EORSSD/test/GT
```

`test.py` requires an RSM-SAM checkpoint (not included). `train.py` displays pseudocode only.
