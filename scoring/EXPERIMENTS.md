# Experiment Overview

## deit_tiny_imagenet
Tests the paper's central claim on the smallest DeiT classifier: the method should reduce inference computation on ImageNet validation without materially reducing pretrained classification accuracy or increasing model size.

## deit_small_imagenet
Tests whether the same claim holds on a larger DeiT classifier. This setting checks that the result is not specific to the smallest backbone and that the efficiency benefit remains meaningful when the base model has higher computational cost.
