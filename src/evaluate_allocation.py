"""Evaluate residuals with an explicitly supplied DIRE ResNet50 checkpoint."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dire',type=Path,required=True,help='residual directory containing 0_real and 1_fake')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threshold',type=float,default=0.5,help='freeze using validation set; never tune on test')
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    import torch
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, confusion_matrix
    from networks.resnet import resnet50
    model=resnet50(pretrained=False,num_classes=1)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if 'model' in state: state=state['model']
    model.load_state_dict(state); model.to(a.device).eval()
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    records=[]
    with torch.inference_mode():
        for label,folder in [(0,'0_real'),(1,'1_fake')]:
            for path in sorted((a.dire/folder).rglob('*.png')):
                with Image.open(path) as im: x=transform(im.convert('RGB')).unsqueeze(0).to(a.device)
                score=model(x).sigmoid().item()
                records.append({'path':str(path.relative_to(a.dire)),'label':label,'score':score})
    y=[r['label'] for r in records]; scores=[r['score'] for r in records]
    if set(y)!={0,1}: raise ValueError('both 0_real and 1_fake must contain images')
    pred=[int(s>=a.threshold) for s in scores]
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    metrics={'auc':roc_auc_score(y,scores),'ap':average_precision_score(y,scores),
             'acc':accuracy_score(y,pred),'f1':f1_score(y,pred,zero_division=0),
             'racc':tn/(tn+fp),'facc':tp/(tp+fn),'threshold':a.threshold,
             'real_count':int(tn+fp),'fake_count':int(tp+fn),
             'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    with (a.output/'scores.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','label','score']); w.writeheader(); w.writerows(records)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()
