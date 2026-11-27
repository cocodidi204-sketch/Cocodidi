# Dark Video AI
Private, mobile-friendly text-to-video prototype for original non-explicit scenes.

## Run on a cloud GPU
1. Create an NVIDIA CUDA PyTorch GPU instance (24 GB VRAM recommended as a starting point; allow substantial RAM and 50 GB or more storage). RunPod or another GPU host can work.
2. Upload/extract this project or clone your own GitHub repository containing these files.
3. In the project directory run `pip install -r requirements.txt`. The GPU image must already include compatible CUDA-enabled PyTorch.
4. Set `APP_PASSWORD` to a strong unique password in the host's secret settings or shell environment.
5. Run `python app.py` and expose HTTP port 7860 using the host's authenticated HTTPS proxy. Open that HTTPS address on your phone and log in as admin.
6. Stop the instance when finished to avoid ongoing compute charges.

The model downloads on first generation. Outputs are silent MP4, 480p-class, approximately 2–5 seconds. Download results before stopping the instance. This prototype is for private trusted use only; it has no production content moderation, per-user isolation, automatic file cleanup or billing controls. Do not expose to the public. GPU inference has not been tested in this environment. Portrait performance may vary. No cloud account or repository has been provisioned.

Model: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers
