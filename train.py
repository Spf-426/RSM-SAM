"""Training outline only. This release does not implement training."""
import argparse

OUTLINE = """
Illustrative pseudocode only. No model will be trained.
    pair images and masks from {dataset}
    resize pairs to 384 x 384 and apply synchronized flips
    for each epoch:
        for each batch:
            extract features with the frozen SAM2 encoder
            adapt features and estimate regional priors
            decode saliency maps and boundaries
            compute supervised losses and update trainable parameters
        evaluate on the validation split

The optimizer, training losses and checkpoint selection are omitted.
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["EORSSD", "ORSSD", "ORSI-4199"], default="EORSSD")
    print(OUTLINE.format(dataset=parser.parse_args().dataset))
