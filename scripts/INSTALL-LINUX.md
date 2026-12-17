# Caliper Desktop for Linux

The Linux aarch64 package targets the NVIDIA GB10. Use an Xorg session on the desktop. The NVIDIA driver must support CUDA 13.2 and Vulkan. The Vulkan device must support host memory import and presentation to the Xorg display.

Extract the archive. Open a terminal in the extracted folder. Use a writable installation prefix. The command below uses the standard local prefix for your account.

```sh
sh install.sh --prefix "$HOME/.local" --demos mnist
```

The installer puts Caliper and its command tools in the bin folder of the prefix. It installs a private Python 3.12 runtime under share/caliper. The MNIST option installs the CUDA versions of PyTorch and TorchVision. The first installation needs network access for Python and its packages unless you supply a local uv cache. The first run needs the MNIST data set.

Start the application from your desktop session.

```sh
"$HOME/.local/bin/caliper"
```

Open **Demos**, select **MNIST**, then select **Launch**. Caliper starts the model and opens Class Separation. Use the instrument tabs to inspect Decision Boundary, Digit Occlusion, Spatial Robustness and Stroke Evidence.

To upgrade, close Caliper. Extract the new archive in a separate folder. Run the same installation command from that folder with the same prefix.
