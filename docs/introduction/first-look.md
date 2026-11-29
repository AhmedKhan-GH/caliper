# First Look

This replay shows the first training epoch of the MNIST example, recorded at every step, directly in the browser through WebGPU. Its panels show the 3-D digit embeddings from `fc1` and the `conv1` filters first, then the `conv1` activations, loss, accuracy, and `fc1` weight histograms.

<div>
<script type="module" src="../../assets/caliper-replay/caliper-replay.js"></script>
<caliper-replay
  src="../../assets/caliper-replay/mnist/recording.calrec"
  views="embedding,conv1.filters,conv1.act,loss,accuracy,fc1.weight.hist"
  wasm-base="../../assets/caliper-replay/wasm/"
  fallback="../../assets/caliper-replay/mnist/fallback.png"
  height="260"
></caliper-replay>
</div>

Play advances one training step per frame, and Reset returns every view to the first step. A browser without WebGPU shows a static screenshot with a notice that gives the reason. Read [Installation](installation.md) for setup, then open [Python](../python/index.md) for view calls or [MNIST](../examples/mnist.md) for the full example.
