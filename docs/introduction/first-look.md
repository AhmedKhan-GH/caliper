# First Look

This Caliper Web replay shows the first training epoch of the MNIST example, recorded at every step, directly in the browser through WebGPU. Its first row shows the `conv1` activations and the 3-D digit embeddings from `fc1`. The second row shows the loss and accuracy curves, and the third row shows the `conv1` filters and the `fc1` weight histogram.

<div>
<script type="module" src="../../assets/caliper-replay/caliper-replay.js"></script>
<caliper-replay
  src="../../assets/caliper-replay/mnist/recording.calrec"
  views="conv1.act,embedding,loss,accuracy,conv1.filters,fc1.weight.hist"
  wasm-base="../../assets/caliper-replay/wasm/"
  fallback="../../assets/caliper-replay/mnist/fallback.png"
  height="260"
></caliper-replay>
</div>

Play advances one training step per frame, and Reset returns every view to the first step. A browser without WebGPU shows a static screenshot with a notice that gives the reason. Read [Installation](installation.md) for setup, then open [Caliper Python](../python/index.md) for view calls or [MNIST](../examples/mnist.md) for the full example.
