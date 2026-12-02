# Data and model downloads

Get DiffusionForensics from the dataset links in the [author's DIRE repository](https://github.com/ZhendongWang6/DIRE). The linked Baidu mirror uses extraction code `dire`. Keep the original archive order and release to match the recorded runs.

    DiffusionForensics/
      images/train/imagenet/{real,adm}.tar.gz
      images/val/imagenet/{real,adm}.tar.gz
      images/test/imagenet/{real,adm,sdv1}.tar.gz
      images/test/lsun_bedroom/{real,ldm}.tar.gz
      checkpoints/imagenet_adm.pth

Both .tar and .tar.gz filenames are accepted. The validation and test subsets are kept separate from training. Download 256x256_diffusion_uncond.pt from [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion#download-pre-trained-models). This is the ADM reconstruction model. The detector initialization, imagenet_adm.pth, comes with DiffusionForensics. The auxiliary LSUN experiments use lsun_bedroom.pt from OpenAI and lsun_adm.pth from DiffusionForensics. No archive or checkpoint is bundled.
