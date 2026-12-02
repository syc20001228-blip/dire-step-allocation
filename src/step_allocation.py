"""Independent DDIM budgets, using the original ADM model and alpha schedule."""
import numpy as np
import torch


CONFIGS = [(20,20),(15,15),(20,10),(10,20),(10,10),(15,5),(5,15),(5,5),(8,2),(2,8)]


def grid(steps, endpoint=950, include_endpoint=True):
    if not 1 <= steps <= endpoint:
        raise ValueError('steps must be between 1 and endpoint')
    # Inversion uses steps edges between steps+1 states; reconstruction uses
    # steps model evaluations, ending at the clean alpha=1 boundary.
    count = steps + 1 if include_endpoint else steps
    return np.rint(np.linspace(0, endpoint, count)).astype(int).tolist()


class CountedModel:
    def __init__(self, model):
        self.model, self.calls = model, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.model(*args, **kwargs)


@torch.no_grad()
def aligned_reconstruct(model, diffusion, images, inv_steps, rec_steps, endpoint=950):
    """Native (unrespaced) diffusion required. Fixed shared finite-noise endpoint.

    Like upstream inversion, input is evaluated at native t=0 (not alpha=1).
    Unlike upstream's last alpha_next=0 jump, stop at alpha[endpoint].
    Reconstruction starts at exactly that alpha and ends at alpha=1.
    """
    if diffusion.num_timesteps <= endpoint:
        raise ValueError('endpoint outside native diffusion schedule')
    if hasattr(diffusion, 'timestep_map') and diffusion.timestep_map != list(range(diffusion.num_timesteps)):
        raise ValueError('aligned mode requires unrespaced native diffusion')
    inv_grid = grid(inv_steps, endpoint)
    rec_grid = grid(rec_steps, endpoint, False)[::-1]
    if rec_steps == 1:
        rec_grid = [endpoint]
    counted = CountedModel(model)

    def jump(x, source, target):
        t = torch.full((len(x),), source, dtype=torch.long, device=x.device)
        out = diffusion.p_mean_variance(counted, x, t, clip_denoised=True)
        x0 = out['pred_xstart']
        a = float(diffusion.alphas_cumprod[source])
        b = 1.0 if target == -1 else float(diffusion.alphas_cumprod[target])
        eps = (x - a**0.5 * x0) / (1-a)**0.5
        return b**0.5 * x0 + (1-b)**0.5 * eps

    x = images
    for start, end in zip(inv_grid[:-1], inv_grid[1:]):
        x = jump(x, start, end)
    for start, end in zip(rec_grid, rec_grid[1:] + [-1]):
        x = jump(x, start, end)
    return x, {'inv_grid':inv_grid, 'rec_grid':rec_grid, 'nfe':counted.calls,
               'terminal_alpha':float(diffusion.alphas_cumprod[endpoint])}
