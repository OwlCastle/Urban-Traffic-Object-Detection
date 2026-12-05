"""HW5 helpers. Adapted from the instructor starter and Ultralytics (AGPL-3.0).
https://github.com/ultralytics/ultralytics
"""
from pathlib import Path
import json, math, shutil, zipfile, random, time, csv, gc
from copy import deepcopy
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt


def prepare_data(archive, root):
    root = Path(root)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    found = list(raw.rglob('train.json'))
    if not found:
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (raw / member.filename).resolve()
                if not target.is_relative_to(raw.resolve()):
                    raise ValueError('Unsafe archive path')
            z.extractall(raw)
        found = list(raw.rglob('train.json'))
    if len(found) != 1:
        raise ValueError(f'Expected one train.json, found {found}')
    source = found[0].parent
    data = root / 'D2-City'
    train = json.loads((source / 'train.json').read_text())
    cats = train['categories']
    mapping = {c['id']: i for i, c in enumerate(cats)}
    names = [c['name'] for c in cats]
    for split, expected in [('train', 10000), ('val', 1000)]:
        d = json.loads((source / f'{split}.json').read_text())
        assert d['categories'] == cats, 'Category mapping differs across splits'
        assert len(d['images']) == expected
        grouped = {}
        for a in d['annotations']:
            grouped.setdefault(a['image_id'], []).append(a)
        labels = data / 'labels' / split
        labels.mkdir(parents=True, exist_ok=True)
        for im in d['images']:
            w, h = im['width'], im['height']
            rows = []
            for a in grouped.get(im['id'], []):
                x, y, bw, bh = map(float, a['bbox'])
                assert all(math.isfinite(v) for v in (x,y,bw,bh))
                x1, y1 = max(0., x), max(0., y)
                x2, y2 = min(float(w), x+bw), min(float(h), y+bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                vals = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
                rows.append(str(mapping[a['category_id']]) + ' ' + ' '.join(f'{v:.8f}' for v in vals))
            (labels / (Path(im['file_name']).stem + '.txt')).write_text('\n'.join(rows))
            assert (source / split / im['file_name']).is_file(), im['file_name']
        print(f'{split}: {len(d["images"])} images, {len(d["annotations"])} annotations')
    (data / 'images').mkdir(parents=True, exist_ok=True)
    for split in ['train', 'val', 'test']:
        dst = data / 'images' / split
        if not dst.exists():
            dst.symlink_to((source / split).resolve(), target_is_directory=True)
    assert len(list((data / 'images/test').glob('*.jpg'))) == 1000
    import yaml
    cfg = {'path': str(data.resolve()), 'train':'images/train', 'val':'images/val',
           'test':'images/test', 'names':dict(enumerate(names))}
    yaml_path = root / 'd2-city.yaml'
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (root / 'category_mapping.json').write_text(json.dumps(
        {'coco_to_yolo': mapping, 'names': names}, indent=2))
    return data, yaml_path, names


def show_labels(data, names, count=3):
    files = sorted((Path(data)/'images/val').glob('*.jpg'))[:count]
    fig, axes = plt.subplots(1, count, figsize=(6*count, 5), squeeze=False)
    for ax, f in zip(axes.flat, files):
        im = Image.open(f).convert('RGB'); draw = ImageDraw.Draw(im)
        w,h = im.size
        for line in (Path(data)/'labels/val'/f'{f.stem}.txt').read_text().splitlines():
            c,x,y,bw,bh = map(float,line.split())
            box = [(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]
            draw.rectangle(box,outline='lime',width=3)
            draw.text((box[0],max(0,box[1]-12)),names[int(c)],fill='red')
        ax.imshow(im); ax.set_title(f.name); ax.axis('off')
    plt.tight_layout(); plt.show()


def run_experiment(exp, root, yaml_path, epochs=50, batch=32, workers=8):
    import torch, ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    # Save ONLY the best inference weights; no last.pt, optimizer or resume state.
    class BestOnlyTrainer(DetectionTrainer):
        def save_model(self):
            if self.fitness != self.best_fitness:
                return False
            weights = deepcopy(self.ema.ema).half()
            if hasattr(weights, 'criterion'):
                weights.criterion = None
            self.wdir.mkdir(parents=True, exist_ok=True)
            torch.save({'model': weights, 'ema': None, 'optimizer': None,
                        'epoch': -1, 'best_fitness': self.best_fitness,
                        'train_args': vars(self.args), 'version': ultralytics.__version__}, self.best)
            return True
    root = Path(root)
    out = root/'runs'/exp['name']
    if (out/'results.csv').exists():
        raise FileExistsError(f'{out} already contains training results. Use a new RUN_TAG to rerun.')
    model = YOLO(exp['model'])
    clocks = []
    def epoch_start(t):
        t._hw5_start = time.perf_counter()
    def epoch_end(t):
        if not hasattr(t, '_hw5_start') or t.epoch >= t.epochs:
            return
        seconds = time.perf_counter()-t._hw5_start
        clocks.append(seconds)
        if len(clocks) > 1:
            typical = float(np.median(clocks[1:]))
            print(f'\n[TIMING] {exp["name"]}: epoch {t.epoch+1}/{t.epochs}, '
                  f'{seconds:.1f}s incl. validation; estimated remaining '
                  f'{typical*(t.epochs-t.epoch-1)/60:.1f} min', flush=True)
    model.add_callback('on_train_epoch_start', epoch_start)
    model.add_callback('on_fit_epoch_end', epoch_end)
    started = time.perf_counter()
    model.train(trainer=BestOnlyTrainer, data=str(yaml_path),
                epochs=epochs, imgsz=exp['imgsz'], batch=batch, device=0,
                workers=workers, project=str(root/'runs'), name=exp['name'],
                pretrained=exp['pretrained'], amp=True, optimizer='AdamW',
                lr0=0.001, lrf=0.01, seed=42, deterministic=True,
                patience=epochs+1, close_mosaic=min(10,epochs),
                save=True, save_period=-1, plots=True, cache=False,
                exist_ok=False, resume=False)
    elapsed = time.perf_counter()-started
    out = Path(model.trainer.save_dir)
    best = out/'weights/best.pt'
    assert best.exists(), f'Best weights not found at {best}'
    best_model = YOLO(str(best))
    # One common evaluation resolution for fair model comparison.
    metrics = best_model.val(data=str(yaml_path), split='val', imgsz=640,
                             batch=batch, device=0, workers=workers,
                             project=str(root/'evaluations'), name=exp['name'],
                             plots=True, exist_ok=True)
    row = dict(exp, epochs=epochs, batch=batch, optimizer='AdamW', lr0=0.001,
               evaluation_imgsz=640, amp=True, seed=42,
               mAP50=float(metrics.box.map50), mAP50_95=float(metrics.box.map),
               precision=float(metrics.box.mp), recall=float(metrics.box.mr),
               train_seconds=elapsed, typical_epoch_seconds=float(np.median(clocks[1:] or clocks)),
               best_weights=str(best))
    (out/'summary.json').write_text(json.dumps(row,indent=2))
    ap_rows=[]
    for pos, cls in enumerate(metrics.box.ap_class_index):
        ap_rows.append({'class':best_model.names[int(cls)],
                       'AP50':float(metrics.box.ap50[pos]),
                       'AP50_95':float(metrics.box.ap[pos].mean())})
    with (out/'per_class_ap.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['class','AP50','AP50_95'])
        writer.writeheader();writer.writerows(ap_rows)
    testfiles=sorted((root/'D2-City/images/test').glob('*.jpg'))
    chosen=random.Random(42).sample(testfiles,8)
    best_model.predict([str(f) for f in chosen],imgsz=640,conf=0.25,device=0,
                       save=True,save_txt=True,save_conf=True,
                       project=str(root/'predictions'),name=exp['name'],exist_ok=True)
    print('\nRESULT:',json.dumps(row,indent=2),flush=True)
    del model,best_model,metrics
    gc.collect();torch.cuda.empty_cache()
    return row


def summarize(root):
    import pandas as pd
    root=Path(root)
    rows=[json.loads(p.read_text()) for p in sorted((root/'runs').glob('*/summary.json'))]
    df=pd.DataFrame(rows)
    if df.empty:
        raise ValueError('No completed experiments')
    df.to_csv(root/'comparison.csv',index=False)
    display_cols=['name','epochs','imgsz','mAP50','mAP50_95','precision','recall','train_seconds']
    from IPython.display import display
    display(df[display_cols])
    fig,ax=plt.subplots(figsize=(10,4))
    df.set_index('name')[['mAP50','mAP50_95']].plot.bar(ax=ax,rot=15)
    ax.set_ylim(0,1);ax.set_ylabel('Validation mAP');fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=160);plt.show()
    return df


def prepare_mllm(root):
    root=Path(root); out=root/'mllm/images';out.mkdir(parents=True,exist_ok=True)
    files=sorted((root/'D2-City/images/test').glob('*.jpg'))
    selected=random.Random(42).sample(files,5)
    for f in selected:
        im=Image.open(f).convert('RGB');w,h=im.size
        left=(w-h)//2
        im.crop((left,0,left+h,h)).resize((1024,1024)).save(out/f.name)
    names=json.loads((root/'category_mapping.json').read_text())['names']
    prompt=('Detect all visible objects belonging to these categories in this 1024x1024 image. '
            'Use the exact zero-based category IDs below. Return ONLY valid JSON in this form: '
            '{"annotations":[{"category_id":0,"bbox":[x,y,width,height]}]}. '
            'bbox uses absolute pixel coordinates of this uploaded image: top-left x,y and positive width,height; '
            'do not use xyxy or normalized coordinates. Boxes must stay inside 0..1024. '
            'Include each object once, including small or partially occluded objects when recognizable. '
            'Do not invent invisible objects. Categories: '+json.dumps(dict(enumerate(names))))
    (root/'mllm/prompt.txt').write_text(prompt)
    manifest=[{'image_id':f.stem,'source':str(f),'processed':str(out/f.name)} for f in selected]
    (root/'mllm/manifest.json').write_text(json.dumps(manifest,indent=2))
    resultfile=root/'mllm/results.json'
    if not resultfile.exists(): resultfile.write_text('{}')
    print(prompt)
    print('Upload these 5 processed images to your MLLM:',[f.name for f in selected])
    return manifest


def visualize_mllm(root, results, model_name):
    root=Path(root)
    names=json.loads((root/'category_mapping.json').read_text())['names']
    manifest=json.loads((root/'mllm/manifest.json').read_text())
    assert set(results)=={x['image_id'] for x in manifest}, 'Provide results for exactly the 5 selected images'
    assert model_name.strip(), 'Record the actual MLLM name'
    (root/'mllm/results.json').write_text(json.dumps(results,indent=2))
    (root/'mllm/model.txt').write_text(model_name)
    fig,axes=plt.subplots(5,1,figsize=(10,50))
    for ax,item in zip(axes,manifest):
        im=Image.open(item['processed']).convert('RGB'); draw=ImageDraw.Draw(im)
        for a in results[item['image_id']]['annotations']:
            c=a['category_id'];x,y,w,h=a['bbox']
            assert isinstance(c,int) and 0<=c<len(names)
            assert all(math.isfinite(v) for v in [x,y,w,h])
            assert x>=0 and y>=0 and w>0 and h>0 and x+w<=1024 and y+h<=1024
            color=tuple(int(v) for v in plt.cm.tab20(c)[:3]*np.array([255]*3))
            draw.rectangle((x,y,x+w,y+h),outline=color,width=3)
            draw.text((x,max(0,y-12)),names[c],fill=color)
        im.save(root/'mllm'/f'{item["image_id"]}_detection.jpg')
        ax.imshow(im);ax.set_title(item['image_id']);ax.axis('off')
    plt.tight_layout();plt.show()


def package_results(root, code_dir):
    root=Path(root);code_dir=Path(code_dir)
    dest=root/'hw5_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['runs','evaluations','predictions','mllm']:
            for f in (root/folder).rglob('*'):
                if not f.is_file() or f.suffix in {'.pt','.pth','.onnx'}: continue
                # Only annotated predictions and the 5 MLLM inputs, never the dataset.
                z.write(f,f.relative_to(root))
        for name in ['comparison.csv','comparison.png','d2-city.yaml','category_mapping.json','environment.txt']:
            f=root/name
            if f.exists():z.write(f,name)
        for f in code_dir.iterdir():
            if f.suffix in {'.py','.ipynb','.yaml','.txt','.md'} and f.is_file():
                z.write(f,'code/'+f.name)
    print('Result ZIP (no dataset or model weights):',dest)
    from IPython.display import FileLink,display
    display(FileLink(str(dest)))
    return dest
