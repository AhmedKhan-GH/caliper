# First Look

This replay displays a recorded 14-epoch MNIST run from PyTorch directly in the browser through WebGPU. Its panels show loss, accuracy, `conv1` filters, `conv1` activations, 3-D digit embeddings from `fc1`, and `fc1` weight histograms.

<div>
<script type="module" src="../../assets/caliper-replay/caliper-replay.js"></script>
<caliper-replay
  src="../../assets/caliper-replay/mnist/recording.calrec"
  wasm-base="../../assets/caliper-replay/wasm/"
  fallback="../../assets/caliper-replay/mnist/fallback.png"
  height="260"
></caliper-replay>
</div>

Move the replay bar to step across epochs, while browsers without WebGPU display a static fallback image automatically. Read [Installation](installation.md) for setup, then open [Python](../python/index.md) for view calls or [MNIST](../examples/mnist.md) for the full example.
