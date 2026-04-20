# Microsoft LoRA Study Guide

This guide summarizes the Microsoft LoRA reference implementation that was used during the study.

## Main topics

- `loralib/layers.py`
- `loralib/utils.py`
- Example injection patterns for attention layers

## Notes

- Focus on how LoRA is attached to existing modules.
- Study the merge/unmerge behavior between train and eval mode.
