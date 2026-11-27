import os, uuid, tempfile
import gradio as gr
import torch
from diffusers import WanPipeline, AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.utils import export_to_video

pipe = None
MODEL = 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers'

def generate(prompt, style, orientation, duration, steps, seed):
    global pipe
    if not prompt.strip():
        raise gr.Error('Enter a scene description.')
    if not torch.cuda.is_available():
        raise gr.Error('A CUDA GPU is required.')
    if pipe is None:
        vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder='vae', torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        pipe.enable_model_cpu_offload()
    h, w = (480, 832) if orientation == 'Landscape' else (832, 480)
    frames = pipe(prompt=f'{style}. {prompt}', negative_prompt='blurry, distorted, low quality, flickering', height=h, width=w, num_frames=16*int(duration)+1, num_inference_steps=int(steps), guidance_scale=5.0, generator=torch.Generator(device='cpu').manual_seed(int(seed))).frames[0]
    path = os.path.join(tempfile.gettempdir(), f'dark-{uuid.uuid4().hex}.mp4')
    export_to_video(frames, path, fps=16)
    return path

with gr.Blocks(theme=gr.themes.Base(), css='body, .gradio-container {background:#090909 !important; color:#eee;}') as app:
    gr.Markdown('# DARK VIDEO AI\nCreate original, non-explicit cinematic scenes. Silent video output.')
    prompt = gr.Textbox(label='Scene description', lines=4, placeholder='A lone knight walks through a moonlit forest...')
    style = gr.Dropdown(['Anime', 'Cinematic realism', 'Dark fantasy', '3D animation'], value='Anime', label='Style')
    orientation = gr.Radio(['Landscape','Portrait'], value='Portrait', label='Format (480p class)')
    duration = gr.Radio([2,4,5], value=2, label='Approximate seconds')
    steps = gr.Slider(20,50,value=30,step=1,label='Quality steps')
    seed = gr.Number(value=42,precision=0,label='Seed')
    btn = gr.Button('Generate video', variant='primary')
    video = gr.Video(label='Result', format='mp4')
    btn.click(generate,[prompt,style,orientation,duration,steps,seed],video,concurrency_limit=1)
if __name__ == '__main__':
    password = os.environ.get('APP_PASSWORD')
    if not password: raise RuntimeError('Set APP_PASSWORD before launch.')
    app.queue(max_size=4).launch(server_name='0.0.0.0',server_port=7860,auth=('admin',password),share=False)
