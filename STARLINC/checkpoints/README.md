# Checkpoints

The repository includes pretrained classifier and U-Net weights:

```text
checkpoints/
├── starlinc_resnet34.pth
└── starlinc_unet.pth
```

Expected architectures:

- `starlinc_resnet34.pth`: `TrailClassifier(backbone="resnet34", num_comparisons=29)`
- `starlinc_unet.pth`: `UNetSmall(in_channels=3, out_channels=1, base=32)`

Both a raw PyTorch state dictionary and a dictionary containing `state_dict`,
`model_state_dict`, `model`, or `net` are accepted. DataParallel's `module.` prefix
is removed automatically.

SHA-256 checksums:

```text
b63268392f9fdf20f3182e5c5da62c170a81242ce63b7f1ba72d6906047ab17b  starlinc_resnet34.pth
074da8a0aa7d5d451a9f99b85c241150121c35be3533e14ba2d20e9ed0e6f839  starlinc_unet.pth
```

Classifier training: batch size 8, learning rate 1e-4, up to 300 epochs,
ReduceLROnPlateau factor 0.5, early-stopping patience 10. The selected checkpoint
was from epoch 23 (validation loss 0.4197189).

Segmenter training: batch size 8, learning rate 1e-4, up to 400 epochs, validation
ratio 0.2, seed 828062144, mask thickness 3.
