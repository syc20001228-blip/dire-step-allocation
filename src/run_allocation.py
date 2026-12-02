"""Single-device Windows/Linux DIRE extraction and synchronized benchmark."""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'guided-diffusion'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--configs', default='20:20,15:15,20:10,10:20,10:10,15:5,5:15,5:5,8:2,2:8')
    p.add_argument('--mode', choices=['aligned','legacy'], default='aligned')
    p.add_argument('--endpoint', type=int, default=950)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--device', default='cuda')
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--official-crop', action='store_true',
                   help='use the upstream PIL resize-then-center-crop preprocessing')
    p.add_argument('--skip-existing', action='store_true', help='resume by skipping inputs whose target residual PNG already exists')
    a = p.parse_args()
    configs = [tuple(map(int,c.split(':'))) for c in a.configs.split(',')]
    if any(len(c)!=2 or min(c)<1 for c in configs) or min(a.batch_size,a.repeats)<1 or a.warmup<0:
        p.error('invalid budgets, batch size, repeats or warmup')
    if a.mode=='legacy' and (len(configs)!=1 or configs[0][0]!=configs[0][1]):
        p.error('legacy requires a single symmetric DDIM step count')
    if not a.checkpoint.is_file() or not a.images.is_dir():
        p.error('checkpoint file and input directory must exist')
    import numpy as np
    import torch
    from PIL import Image
    from guided_diffusion.script_util import model_and_diffusion_defaults, create_model_and_diffusion
    from step_allocation import aligned_reconstruct, CountedModel
    torch.manual_seed(0)
    device = torch.device(a.device)
    fp16 = device.type=='cuda' and not a.fp32
    opts = model_and_diffusion_defaults()
    opts.update(image_size=256,num_channels=256,num_res_blocks=2,
                attention_resolutions='32,16,8',num_head_channels=64,
                learn_sigma=True,resblock_updown=True,dropout=0.1,use_fp16=fp16,
                timestep_respacing=f'ddim{configs[0][0]}' if a.mode=='legacy' else '')
    model,diffusion = create_model_and_diffusion(**opts)
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True))
    model.to(device).eval()
    if fp16:
        model.convert_to_fp16()
    files = sorted(x for x in a.images.rglob('*') if x.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
    if a.limit>0:
        files=files[:a.limit]
    if not files:
        raise ValueError('no input images')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'manifest.json').write_text(json.dumps({'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'files':[str(x.relative_to(a.images)) for x in files], 'model_options':opts,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'},indent=2),encoding='utf-8')

    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)

    def load(paths):
        arrays=[]
        for path in paths:
            with Image.open(path) as im:
                im=im.convert('RGB')
                if a.official_crop:
                    while min(im.size)>=512:
                        im=im.resize(tuple(x//2 for x in im.size),resample=Image.Resampling.BOX)
                    scale=256/min(im.size)
                    im=im.resize(tuple(round(x*scale) for x in im.size),resample=Image.Resampling.BICUBIC)
                    arr=np.asarray(im)
                    top=(arr.shape[0]-256)//2
                    left=(arr.shape[1]-256)//2
                    arrays.append(arr[top:top+256,left:left+256].copy())
                    continue
                # Upstream center crop to square, then bicubic resize.
                w,h=im.size; s=min(w,h)
                im=im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
                arrays.append(np.asarray(im).copy())
        tensors=[]
        for arr in arrays:
            x=torch.from_numpy(arr).permute(2,0,1).float().unsqueeze(0)/127.5-1
            tensors.append(torch.nn.functional.interpolate(x,size=(256,256),mode='bicubic',align_corners=False))
        return torch.cat(tensors).to(device)

    def reconstruct(x,inv,rec):
        if a.mode=='aligned': return aligned_reconstruct(model,diffusion,x,inv,rec,a.endpoint)
        counted=CountedModel(model)
        z=diffusion.ddim_reverse_sample_loop(counted,x.shape,noise=x,device=device)
        y=diffusion.ddim_sample_loop(counted,x.shape,noise=z,device=device)
        return y,{'nfe':counted.calls,'inv_grid':diffusion.timestep_map,'rec_grid':diffusion.timestep_map[::-1], 'warning':'upstream legacy endpoint mismatch retained'}

    rows=[]
    with torch.inference_mode():
        for inv,rec in configs:
            target=a.output/f'{a.mode}_{inv}_{rec}'; target.mkdir(exist_ok=True)
            active_files=files
            if a.skip_existing:
                def pending(path):
                    dst=target/'dire'/path.relative_to(a.images)
                    return not dst.with_name(dst.name+'.png').is_file()
                active_files=[path for path in files if pending(path)]
            if not active_files:
                print(json.dumps({'mode':a.mode,'inv':inv,'rec':rec,'skipped_existing':len(files),'status':'complete'}),flush=True)
                continue
            x=load(active_files[:a.batch_size])
            for _ in range(a.warmup): reconstruct(x,inv,rec)
            sync()
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            runs=[]; extraction=[]
            for repeat in range(a.repeats):
                elapsed=0.; sync(); start=time.perf_counter()
                for offset in range(0,len(active_files),a.batch_size):
                    paths=active_files[offset:offset+a.batch_size]; x=load(paths)
                    sync(); tick=time.perf_counter()
                    y,meta=reconstruct(x,inv,rec)
                    residual=(x-y).abs()
                    sync(); elapsed+=time.perf_counter()-tick
                    if True:  # Include identical PNG export work in every pipeline repeat.
                        residual=(residual*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()
                        for path,arr in zip(paths,residual):
                            dst=target/'dire'/path.relative_to(a.images)
                            dst=dst.with_name(dst.name+'.png'); dst.parent.mkdir(parents=True,exist_ok=True)
                            Image.fromarray(arr).save(dst)
                sync(); runs.append(time.perf_counter()-start); extraction.append(elapsed)
            (target/'schedule.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
            row={'mode':a.mode,'inv':inv,'rec':rec,'nfe_per_batch':meta['nfe'],'images':len(active_files),
                 'batch_size':a.batch_size,'extract_seconds':statistics.mean(extraction),
                 'extract_std':statistics.stdev(extraction) if len(extraction)>1 else 0,
                 'extract_ms_per_image':statistics.mean(extraction)*1000/len(active_files),
                 'images_per_second':len(active_files)/statistics.mean(extraction),
                 'pipeline_seconds_mean':statistics.mean(runs),
                 'peak_allocated_mb':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0}
            rows.append(row); print(json.dumps(row),flush=True)
            with (a.output/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=row.keys()); writer.writeheader(); writer.writerows(rows)


if __name__=='__main__': main()
