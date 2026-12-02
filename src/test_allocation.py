import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'guided-diffusion'))
import numpy as np
import torch
from step_allocation import CONFIGS, aligned_reconstruct, grid, CountedModel
from guided_diffusion.script_util import create_gaussian_diffusion


class AllocationTests(unittest.TestCase):
    def test_all_grids_and_counts(self):
        class Oracle:
            num_timesteps=1000
            alphas_cumprod=np.cumprod(1-np.linspace(.0001,.02,1000))
            def p_mean_variance(self,model,x,t,**kw):
                model(x,t)
                return {'pred_xstart':torch.full_like(x,.2)}
        for inv,rec in CONFIGS:
            output,meta=aligned_reconstruct(lambda x,t: x,Oracle(),torch.rand(2,3,8,8),inv,rec)
            self.assertEqual(meta['nfe'],inv+rec)
            self.assertEqual(meta['inv_grid'][-1],meta['rec_grid'][0])
            self.assertTrue(torch.allclose(output,torch.full_like(output,.2)))
            self.assertEqual(len(set(grid(inv))),inv+1)

    def test_invalid_steps(self):
        for n in [0,-1,951]:
            with self.assertRaises(ValueError): grid(n)

    def test_legacy_wrapper_equivalence(self):
        diffusion=create_gaussian_diffusion(timestep_respacing='ddim20')
        def model(x,t): return torch.zeros_like(x)
        x=torch.randn(1,3,8,8)
        with torch.no_grad():
            z=diffusion.ddim_reverse_sample_loop(model,x.shape,noise=x,device='cpu')
            ref=diffusion.ddim_sample_loop(model,x.shape,noise=z,device='cpu')
            counted=CountedModel(model)
            z2=diffusion.ddim_reverse_sample_loop(counted,x.shape,noise=x,device='cpu')
            actual=diffusion.ddim_sample_loop(counted,x.shape,noise=z2,device='cpu')
        self.assertTrue(torch.equal(ref,actual))
        self.assertEqual(counted.calls,40)

    def test_native_diffusion_finite(self):
        diffusion=create_gaussian_diffusion()
        x=torch.randn(1,3,8,8).clamp(-1,1)
        out,meta=aligned_reconstruct(lambda x,t:torch.zeros_like(x),diffusion,x,15,5)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(meta['nfe'],20)

    def test_small_unet_integration(self):
        from guided_diffusion.unet import UNetModel
        model=UNetModel(image_size=8,in_channels=3,model_channels=32,
                        out_channels=3,num_res_blocks=1,attention_resolutions=(),
                        channel_mult=(1,),num_heads=1).eval()
        diffusion=create_gaussian_diffusion()
        out,meta=aligned_reconstruct(model,diffusion,torch.zeros(1,3,8,8),2,3)
        self.assertEqual(out.shape,(1,3,8,8))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(meta['nfe'],5)


if __name__=='__main__': unittest.main()
