"""Matched-budget ResNet50 training with validation-only checkpoint selection."""
import argparse
import json
import random
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--val',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init',type=Path,help='optional common detector initialization or baseline for fine tuning')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if min(a.epochs,a.batch_size)<1 or a.lr<=0: p.error('positive epochs, batch-size and lr required')
    if a.train.resolve()==a.val.resolve(): p.error('training and validation must be separate')
    import numpy as np
    import torch
    from torchvision import datasets, transforms
    from sklearn.metrics import roc_auc_score,average_precision_score
    from networks.resnet import resnet50
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark=False
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=datasets.ImageFolder(a.train,transform=transform)
    val=datasets.ImageFolder(a.val,transform=transform)
    for dataset in (train,val):
        if dataset.class_to_idx!={'0_real':0,'1_fake':1}:
            raise ValueError('each split must contain exactly 0_real and 1_fake')
    if set(Path(x).resolve() for x,_ in train.samples)&set(Path(x).resolve() for x,_ in val.samples):
        raise ValueError('training and validation overlap')
    loader=torch.utils.data.DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=0,
             generator=torch.Generator().manual_seed(a.seed))
    validation=torch.utils.data.DataLoader(val,batch_size=a.batch_size,num_workers=0)
    model=resnet50(pretrained=False,num_classes=1)
    if a.init:
        state=torch.load(a.init,map_location='cpu',weights_only=True)
        model.load_state_dict(state.get('model',state))
    model.to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr)
    loss_fn=torch.nn.BCEWithLogitsLoss()
    a.output.mkdir(parents=True,exist_ok=True)
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    manifest.update(train_samples=train.samples,val_samples=val.samples,
                    initialization='checkpoint' if a.init else 'random; no ImageNet pretraining',
                    selection='validation AUC only; final test is never read')
    (a.output/'training_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    history=[]; best=-1
    for epoch in range(a.epochs):
        model.train(); total=0.
        for images,labels in loader:
            images=images.to(a.device); labels=labels.to(a.device).float()
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(images).flatten(),labels)
            loss.backward(); optimizer.step(); total+=loss.item()*len(images)
        model.eval(); ys=[]; scores=[]
        with torch.inference_mode():
            for images,labels in validation:
                scores.extend(model(images.to(a.device)).sigmoid().flatten().cpu().tolist())
                ys.extend(labels.tolist())
        auc=roc_auc_score(ys,scores)
        row={'epoch':epoch+1,'train_loss':total/len(train),'val_auc':auc,'val_ap':average_precision_score(ys,scores)}
        history.append(row); print(json.dumps(row),flush=True)
        if auc>best:
            best=auc
            torch.save({'model':model.state_dict()},a.output/'best.pth')
        (a.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')


if __name__=='__main__': main()
