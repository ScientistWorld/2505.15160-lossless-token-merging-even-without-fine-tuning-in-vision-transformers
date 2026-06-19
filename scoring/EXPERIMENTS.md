# Experiment Overview

## deit_tiny_imagenet
Tests the paper's central claim on the smallest DeiT classifier. The experiment establishes whether an ImageNet classifier can use less inference computation without materially reducing pretrained classification accuracy or increasing model size. This corresponds one-to-one with the `deit_tiny_imagenet` entry in `scoring/scores.json`.

## deit_small_imagenet
Tests whether the same claim holds on a larger DeiT classifier. This setting checks that the result is not specific to the smallest backbone and that the efficiency benefit remains meaningful when the base model has higher computational cost. This corresponds one-to-one with the `deit_small_imagenet` entry in `scoring/scores.json`.
