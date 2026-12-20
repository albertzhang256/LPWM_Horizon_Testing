"""
Evaluate per-timestep image metrics (LPIPS, PSNR, SSIM) and LPWM particle diagnostics
(on_l1, smu, kp_vel) across extended autoregressive rollout horizons.
"""

# set workdir / locate lpwm repo
import os
import sys

sys.path.append(os.getcwd())
_lpwm_hint = None
if "--lpwm_dir" in sys.argv:
    _idx = sys.argv.index("--lpwm_dir")
    if _idx + 1 < len(sys.argv):
        _lpwm_hint = sys.argv[_idx + 1]
if _lpwm_hint:
    sys.path.insert(0, os.path.abspath(_lpwm_hint))
else:
    _sibling_lpwm = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "lpwm"))
    if os.path.isdir(_sibling_lpwm) and _sibling_lpwm not in sys.path:
        sys.path.append(_sibling_lpwm)
import argparse
import json
import numpy as np
from tqdm import tqdm
from models import DLP
from utils.util_func import get_config
# datasets
from datasets.get_dataset import get_video_dataset, get_image_dataset

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from piqa import PSNR, LPIPS, SSIM
except ImportError:
    print("piqa library required to compute image metrics")
    raise SystemExit


class ImageMetrics(nn.Module):
    """
    A class to calculate visual metrics between generated and ground-truth images
    """

    def __init__(self, metrics=('ssim', 'psnr', 'lpips')):
        super().__init__()
        self.metrics = metrics
        self.ssim = SSIM(reduction='none') if 'ssim' in self.metrics else None
        self.psnr = PSNR(reduction='none') if 'psnr' in self.metrics else None
        self.lpips = LPIPS(network='vgg', reduction='none') if 'lpips' in self.metrics else None

    @torch.no_grad()
    def forward(self, x, y):
        # x, y: [batch_size, 3, im_size, im_size] in [0,1]
        results = {}
        if self.ssim is not None:
            results['ssim'] = self.ssim(x, y)
        if self.psnr is not None:
            results['psnr'] = self.psnr(x, y)
        if self.lpips is not None:
            results['lpips'] = self.lpips(x, y)
        return results


def eval_lpwm_im_metric(model, device, config, timestep_horizon=50, val_mode='val', eval_dir='./',
                        cond_steps=10, use_all_ctx=False,
                        metrics=('ssim', 'psnr', 'lpips'), batch_size=32, verbose=False, accelerator=None,
                        deterministic=True, max_clips=None, save_tag="", num_save_clips=5):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    n_views = config.get('n_views', 1)
    root = config['root']  # dataset root
    action_condition = config.get('action_condition', False)
    language_condition = config.get('language_condition', False)
    img_goal_condition = config.get('image_goal_condition', False)

    dataset = get_video_dataset(ds, root, seq_len=timestep_horizon, mode=val_mode, image_size=image_size)
    if max_clips is not None and max_clips > 0:
        dataset = torch.utils.data.Subset(dataset, range(min(max_clips, len(dataset))))
    dataloader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=0, drop_last=False)
    model_timestep_horizon = model.timestep_horizon
    cond_steps = model_timestep_horizon if cond_steps is None else cond_steps
    T_pred = timestep_horizon - cond_steps

    # image metric instance
    evaluator = ImageMetrics(metrics=metrics).to(device)

    results = {}
    ssims = []
    psnrs = []
    lpipss = []
    on_l1s = []
    smus = []
    kp_vels = []

    # Track sample clips online: always keep clip 0 + top (num_save_clips - 1) worst LPIPS clips
    first_clip = None
    worst_clips = []  # list of (mean_lpips, clip_dict)
    clip_offset = 0

    if accelerator is not None and not accelerator.is_main_process:
        disable_pbar = True
    else:
        disable_pbar = False

    for i, batch in enumerate(tqdm(dataloader, disable=disable_pbar)):
        x = batch[0][:, :timestep_horizon].to(device)
        actions = None if not action_condition else batch[1][:, :timestep_horizon].to(device)
        lang_str = None if not language_condition else batch[2]
        lang_embed = None if not language_condition else batch[3].to(device)
        x_goal = None if not img_goal_condition else batch[3].to(device)
        if n_views > 1:
            # expect: [bs, T, n_views, ...]
            x = x.permute(0, 2, 1, 3, 4, 5)
            x = x.reshape(-1, *x.shape[2:])  # [bs * n_views, T, ...]
            if x_goal is not None:
                x_goal = x_goal.reshape(-1, *x_goal.shape[2:])  # [bs * n_views, ...]
            if actions is not None:
                actions = actions.permute(0, 2, 1, 3)
                actions = actions.reshape(-1, *actions.shape[2:])
        B = x.shape[0]
        with torch.no_grad():
            generated, z_out = model.sample_from_x(
                x, cond_steps=cond_steps, num_steps=T_pred,
                use_all_ctx=use_all_ctx, actions=actions, lang_embed=lang_embed,
                x_goal=x_goal, deterministic=deterministic, return_z=True
            )
            generated = generated.clamp(0, 1)
            assert x.shape[1] == generated.shape[1], "prediction and gt frames shape don't match"
            batch_res = evaluator(
                x[:, cond_steps:].reshape(-1, *x.shape[2:]),
                generated[:, cond_steps:].reshape(-1, *generated.shape[2:])
            )

            # Per-frame image metrics: [B, T_pred]
            if 'ssim' in metrics:
                b_ssim = batch_res['ssim'].view(B, T_pred).cpu()
                ssims.append(b_ssim)
            if 'psnr' in metrics:
                b_psnr = batch_res['psnr'].view(B, T_pred).cpu()
                psnrs.append(b_psnr)
            if 'lpips' in metrics:
                b_lpips = batch_res['lpips'].view(B, T_pred).cpu()
                lpipss.append(b_lpips)
            else:
                b_lpips = None

            # Per-frame particle diagnostics across full rollout [B, T]
            z_obj_on = z_out['z_obj_on']  # [B, T, n_kp, 1] or [B, T, n_kp]
            z_scale = z_out['z_scale']    # [B, T, n_kp, 2]
            z_pos = z_out['z_pos']        # [B, T, n_kp, 2]

            b_on_l1 = z_obj_on.squeeze(-1).sum(dim=-1).cpu()                     # [B, T]
            b_smu = torch.sigmoid(z_scale).mean(dim=(-1, -2)).cpu()              # [B, T]
            b_kp_vel = (z_pos[:, 1:] - z_pos[:, :-1]).norm(dim=-1).mean(dim=-1).cpu()  # [B, T-1]

            on_l1s.append(b_on_l1)
            smus.append(b_smu)
            kp_vels.append(b_kp_vel)

            # Save representative & worst clips for failure filmstrips
            if num_save_clips > 0:
                for j in range(B):
                    clip_idx = clip_offset + j
                    score = float(b_lpips[j].mean().item()) if b_lpips is not None else 0.0
                    need_first = (first_clip is None)
                    max_worst = max(num_save_clips - 1, 0)
                    need_worst = (not need_first) and max_worst > 0 and (
                        len(worst_clips) < max_worst or score > worst_clips[-1][0]
                    )
                    if need_first or need_worst:
                        clip_data = {
                            'clip_idx': clip_idx,
                            'mean_lpips': score,
                            'gt': (x[j].detach().cpu().clamp(0, 1) * 255).to(torch.uint8),
                            'pred': (generated[j].detach().cpu().clamp(0, 1) * 255).to(torch.uint8),
                            'z_pos': z_pos[j].detach().cpu().half(),
                            'z_scale': z_scale[j].detach().cpu().half(),
                            'z_obj_on': z_obj_on[j].detach().cpu().half(),
                            'on_l1': b_on_l1[j],
                            'smu': b_smu[j],
                            'lpips': b_lpips[j] if b_lpips is not None else None,
                            'psnr': b_psnr[j] if 'psnr' in metrics else None,
                            'ssim': b_ssim[j] if 'ssim' in metrics else None,
                        }
                        if need_first:
                            first_clip = clip_data
                        else:
                            worst_clips.append((score, clip_data))
                            worst_clips.sort(key=lambda item: item[0], reverse=True)
                            worst_clips = worst_clips[:max_worst]
            clip_offset += B

    npz_data = {
        'cond_steps': np.array(cond_steps),
        'timestep_horizon': np.array(timestep_horizon),
        'model_timestep_horizon': np.array(model_timestep_horizon),
    }

    if 'ssim' in metrics:
        ssims_t = torch.cat(ssims, dim=0)  # [N, T_pred]
        results['ssim'] = ssims_t.mean().item()
        results['ssim_std'] = ssims_t.std().item()
        results['ssim_per_step'] = ssims_t.mean(dim=0).tolist()
        results['ssim_per_step_std'] = ssims_t.std(dim=0).tolist()
        npz_data['ssim'] = ssims_t.numpy()
    if 'psnr' in metrics:
        psnrs_t = torch.cat(psnrs, dim=0)  # [N, T_pred]
        results['psnr'] = psnrs_t.mean().item()
        results['psnr_std'] = psnrs_t.std().item()
        results['psnr_per_step'] = psnrs_t.mean(dim=0).tolist()
        results['psnr_per_step_std'] = psnrs_t.std(dim=0).tolist()
        npz_data['psnr'] = psnrs_t.numpy()
    if 'lpips' in metrics:
        lpipss_t = torch.cat(lpipss, dim=0)  # [N, T_pred]
        results['lpips'] = lpipss_t.mean().item()
        results['lpips_std'] = lpipss_t.std().item()
        results['lpips_per_step'] = lpipss_t.mean(dim=0).tolist()
        results['lpips_per_step_std'] = lpipss_t.std(dim=0).tolist()
        npz_data['lpips'] = lpipss_t.numpy()

    on_l1s_t = torch.cat(on_l1s, dim=0)    # [N, T]
    smus_t = torch.cat(smus, dim=0)        # [N, T]
    kp_vels_t = torch.cat(kp_vels, dim=0)  # [N, T-1]

    results['on_l1_per_step'] = on_l1s_t.mean(dim=0).tolist()
    results['on_l1_per_step_std'] = on_l1s_t.std(dim=0).tolist()
    results['smu_per_step'] = smus_t.mean(dim=0).tolist()
    results['smu_per_step_std'] = smus_t.std(dim=0).tolist()
    results['kp_vel_per_step'] = kp_vels_t.mean(dim=0).tolist()
    results['kp_vel_per_step_std'] = kp_vels_t.std(dim=0).tolist()

    results['cond_steps'] = cond_steps
    results['timestep_horizon'] = timestep_horizon
    results['model_timestep_horizon'] = model_timestep_horizon
    results['num_clips'] = int(on_l1s_t.shape[0])
    results['use_all_ctx'] = use_all_ctx
    results['deterministic'] = deterministic

    npz_data['on_l1'] = on_l1s_t.numpy()
    npz_data['smu'] = smus_t.numpy()
    npz_data['kp_vel'] = kp_vels_t.numpy()

    # save results
    if accelerator is not None:
        save_metric = accelerator.is_main_process
    else:
        save_metric = True
    if save_metric:
        mode_tag = 'ctx' if use_all_ctx else ('det' if deterministic else 'sample')
        tag = save_tag if save_tag else f'h{timestep_horizon}_c{cond_steps}_{mode_tag}'

        json_path = os.path.join(eval_dir, f'horizon_metrics_{tag}.json')
        with open(json_path, "w") as outfile:
            json.dump(results, outfile, indent=2)

        npz_path = os.path.join(eval_dir, f'horizon_curves_{tag}.npz')
        np.savez_compressed(npz_path, **npz_data)

        if num_save_clips > 0 and first_clip is not None:
            saved_clips = [first_clip] + [c for _, c in worst_clips]
            clips_path = os.path.join(eval_dir, f'sample_clips_{tag}.pt')
            torch.save({
                'cond_steps': cond_steps,
                'timestep_horizon': timestep_horizon,
                'model_timestep_horizon': model_timestep_horizon,
                'clips': saved_clips,
            }, clips_path)
            print(f'Saved sample clips ({len(saved_clips)}) -> {clips_path}')

        print(f'Saved metrics JSON -> {json_path}')
        print(f'Saved per-clip NPZ -> {npz_path}')

    del evaluator  # clear memory

    return results


def eval_dlp_im_metric(model, device, config, val_mode='val', eval_dir='./',
                       metrics=('ssim', 'psnr', 'lpips'), batch_size=32, verbose=False, accelerator=None):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    root = config['root']  # dataset root
    # use_tracking = config['use_tracking']
    dataset = get_image_dataset(ds, root, mode=val_mode, image_size=image_size)

    dataloader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=0, drop_last=False)

    # image metric instance
    evaluator = ImageMetrics(metrics=metrics).to(device)

    results = {}
    ssims = []
    psnrs = []
    lpipss = []
    if accelerator is not None and not accelerator.is_main_process:
        disable_pbar = True
    else:
        disable_pbar = False

    for i, batch in enumerate(tqdm(dataloader, disable=disable_pbar)):
        x = batch[0].to(device)
        if len(x.shape) == 4:
            # [bs, ch, h, w]
            x = x.unsqueeze(1)
        with torch.no_grad():
            output = model(x, deterministic=True)
            generated = output['rec_rgb'].clamp(0, 1)
            if len(x.shape) == 5:
                # [bs, T, ch, h, w]
                x = x.view(-1, *x.shape[2:])
            results = evaluator(x, generated)
        # [batch_size * T]
        if 'ssim' in metrics:
            ssims.append(results['ssim'])
        if 'psnr' in metrics:
            psnrs.append(results['psnr'])
        if 'lpips' in metrics:
            lpipss.append(results['lpips'])

    if 'ssim' in metrics:
        ssims = torch.cat(ssims, dim=0)
        mean_ssim = ssims.mean().data.cpu().item()
        std_ssim = ssims.std().data.cpu().item()
        results['ssim'] = mean_ssim
        results['ssim_std'] = std_ssim
    if 'psnr' in metrics:
        psnrs = torch.cat(psnrs, dim=0)
        mean_psnr = psnrs.mean().data.cpu().item()
        std_psnr = psnrs.std().data.cpu().item()
        results['psnr'] = mean_psnr
        results['psnr_std'] = std_psnr
    if 'lpips' in metrics:
        lpipss = torch.cat(lpipss, dim=0)
        mean_lpips = lpipss.mean().data.cpu().item()
        std_lpips = lpipss.std().data.cpu().item()
        results['lpips'] = mean_lpips
        results['lpips_std'] = std_lpips

    # save results
    if accelerator is not None:
        save_metric = accelerator.is_main_process
    else:
        save_metric = True
    if save_metric:
        path_to_conf = os.path.join(eval_dir, 'last_val_image_metrics.json')
        with open(path_to_conf, "w") as outfile:
            json.dump(results, outfile, indent=2)

    del evaluator  # clear memory

    return results


def load_dlp_from_config(conf_path, ckpt_path=None, model_type='gddlp'):
    # load config
    try:
        config = get_config(conf_path)
    except FileNotFoundError:
        raise SystemExit("config file not found")
    # hparams = config  # to save a copy of the hyper-parameters
    ch = config['ch']  # image channels
    image_size = config['image_size']
    n_views = config.get('n_views', 1)
    # model
    timestep_horizon = config['timestep_horizon'] if model_type == 'gddlp' else 1
    num_static_frames = config['num_static_frames']
    pad_mode = config['pad_mode']
    n_kp_per_patch = config['n_kp_per_patch']  # kp per patch in prior, best to leave at 1
    n_kp_prior = config['n_kp_prior']  # number of prior kp to filter for the kl
    n_kp_enc = config['n_kp_enc']  # total posterior kp
    patch_size = config['patch_size']  # prior patch size
    anchor_s = config['anchor_s']  # posterior patch/glimpse ratio of image size
    # visual latent features
    features_dist = config.get('features_dist', 'gauss')
    learned_feature_dim = config['learned_feature_dim']
    learned_bg_feature_dim = config.get('learned_bg_feature_dim', learned_feature_dim)
    n_fg_categories = config.get('n_fg_categories', 8)  # Number of foreground feature categories (if categorical)
    n_fg_classes = config.get('n_fg_classes', 4)  # Number of foreground feature classes per category
    n_bg_categories = config.get('n_bg_categories', 4)  # Number of background feature categories
    n_bg_classes = config.get('n_bg_classes', 4)
    # latent context
    context_dist = config.get('context_dist', 'gauss')
    context_dim = config['context_dim']
    ctx_pool_mode = config.get("ctx_pool_mode", "none")
    n_ctx_categories = config.get('n_ctx_categories', 8)  # Number of context feature categories (if categorical)
    n_ctx_classes = config.get('n_ctx_classes', 4)  # Number of context feature classes per category
    dropout = config['dropout']
    use_resblock = config['use_resblock']
    # priors
    scale_std = config['scale_std']
    offset_std = config['offset_std']
    obj_on_alpha = config['obj_on_alpha']  # transparency beta distribution "a"
    obj_on_beta = config['obj_on_beta']  # transparency beta distribution "b"
    # transformer - PINT
    pint_enc_layers = config['pint_enc_layers']
    pint_enc_heads = config['pint_enc_heads']
    pint_ctx_layers = config['pint_ctx_layers']
    pint_ctx_heads = config['pint_ctx_heads']
    pint_dyn_layers = config['pint_dyn_layers']
    pint_dyn_heads = config['pint_dyn_heads']
    pint_dim = config['pint_dim']

    predict_delta = config['predict_delta']  # dynamics module predicts the delta from previous step

    normalize_rgb = config['normalize_rgb']
    obj_res_from_fc = config["obj_res_from_fc"]
    obj_ch_mult = config["obj_ch_mult"]
    obj_ch_mult_prior = config.get("obj_ch_mult_prior", obj_ch_mult)
    obj_base_ch = config["obj_base_ch"]
    obj_final_cnn_ch = config["obj_final_cnn_ch"]
    bg_res_from_fc = config["bg_res_from_fc"]
    bg_ch_mult = config["bg_ch_mult"]
    bg_base_ch = config["bg_base_ch"]
    bg_final_cnn_ch = config["bg_final_cnn_ch"]
    num_res_blocks = config["num_res_blocks"]
    cnn_mid_blocks = config.get('cnn_mid_blocks', False)
    mlp_hidden_dim = config.get('mlp_hidden_dim', 256)

    # actions
    action_condition = config.get('action_condition', False)
    action_dim = config.get('action_dim', 0)
    null_action_embed = config.get('null_action_embed', False)

    random_action_condition = config.get('random_action_condition', False)
    random_action_dim = config.get('random_action_dim', 0)

    # language
    language_condition = config.get('language_condition', False)
    language_embed_dim = config.get('language_embed_dim', 0)
    language_max_len = config.get('language_max_len', 32)

    # image goal condition
    img_goal_condition = config.get('image_goal_condition', False)

    # model
    model = DLP(cdim=ch,  # Number of input image channels
                image_size=image_size,  # Input image size (assumed square)
                normalize_rgb=normalize_rgb,  # If True, normalize RGB to [-1, 1], else keep [0, 1]
                n_views=n_views,  # number of input views (e.g., multiple cameras)

                # Keypoint and patch configuration
                n_kp_per_patch=n_kp_per_patch,  # Number of proposal/prior keypoints to extract per patch
                patch_size=patch_size,  # Size of patches for keypoint proposal network
                anchor_s=anchor_s,  # Glimpse size ratio relative to image size
                n_kp_enc=n_kp_enc,  # Number of posterior keypoints to learn
                n_kp_prior=n_kp_prior,  # Number of keypoints to filter from prior proposals

                # Network configuration
                pad_mode=pad_mode,  # Padding mode for CNNs ('zeros' or 'replicate')
                dropout=dropout,  # Dropout rate for transformers

                # Feature representation
                features_dist=features_dist,  # Distribution type for features ('gauss' or 'categorical')
                learned_feature_dim=learned_feature_dim,  # Dimension of learned visual features
                learned_bg_feature_dim=learned_bg_feature_dim,
                # Background feature dimension (if None, equals learned_feature_dim)
                n_fg_categories=n_fg_categories,  # Number of foreground feature categories (if categorical)
                n_fg_classes=n_fg_classes,  # Number of foreground feature classes per category
                n_bg_categories=n_bg_categories,  # Number of background feature categories
                n_bg_classes=n_bg_classes,  # Number of background feature classes per category

                # Prior distributions parameters
                scale_std=scale_std,  # Prior standard deviation for scale
                offset_std=offset_std,  # Prior standard deviation for offset
                obj_on_alpha=obj_on_alpha,  # Alpha parameter for transparency Beta distribution
                obj_on_beta=obj_on_beta,  # Beta parameter for transparency Beta distribution

                # Object decoder architecture
                obj_res_from_fc=obj_res_from_fc,  # Initial resolution for object encoder-decoder
                obj_ch_mult_prior=obj_ch_mult_prior,  # Channel multipliers for prior patch encoder (kp proposals)
                obj_ch_mult=obj_ch_mult,  # Channel multipliers for object encoder-decoder
                obj_base_ch=obj_base_ch,  # Base channels for object encoder-decoder
                obj_final_cnn_ch=obj_final_cnn_ch,  # Final CNN channels for object encoder-decoder

                # Background decoder architecture
                bg_res_from_fc=bg_res_from_fc,  # Initial resolution for background encoder-decoder
                bg_ch_mult=bg_ch_mult,  # Channel multipliers for background encoder-decoder
                bg_base_ch=bg_base_ch,  # Base channels for background encoder-decoder
                bg_final_cnn_ch=bg_final_cnn_ch,  # Final CNN channels for background encoder-decoder

                # Network architecture options
                use_resblock=use_resblock,  # Use residual blocks in encoders-decoders
                num_res_blocks=num_res_blocks,  # Number of residual blocks per resolution
                cnn_mid_blocks=cnn_mid_blocks,  # Use middle blocks in CNN
                mlp_hidden_dim=mlp_hidden_dim,  # Hidden dimension for MLPs

                # Particle interaction transformer (PINT) configuration
                pint_enc_layers=pint_enc_layers,  # Number of PINT encoder layers
                pint_enc_heads=pint_enc_heads,  # Number of PINT encoder attention heads

                # Dynamics configuration
                timestep_horizon=timestep_horizon,  # Number of timesteps to predict ahead
                n_static_frames=num_static_frames,  # Number of initial frames for static KL optimization
                predict_delta=predict_delta,  # Predict position deltas instead of absolute positions
                context_dim=context_dim,  # Context latent dimension (if None, equals learned_feature_dim)
                ctx_dist=context_dist,  # Context distribution type ('gauss' or 'categorical')
                n_ctx_categories=n_ctx_categories,  # Number of context categories (if categorical)
                n_ctx_classes=n_ctx_classes,  # Number of context classes per category
                ctx_pool_mode=ctx_pool_mode,  # Context pooling mode ('none' = per-particle context)

                # Context and dynamics transformer configuration
                pint_dyn_layers=pint_dyn_layers,  # Number of dynamics transformer layers
                pint_dyn_heads=pint_dyn_heads,  # Number of dynamics transformer heads
                pint_dim=pint_dim,  # Hidden dimension for PINT
                pint_ctx_layers=pint_ctx_layers,  # Number of context transformer layers
                pint_ctx_heads=pint_ctx_heads,

                # external conditioning
                action_condition=action_condition,  # condition on actions
                action_dim=action_dim,  # dimension of input actions
                null_action_embed=null_action_embed,
                random_action_condition=random_action_condition,
                random_action_dim=random_action_dim,
                # learn a "no-input-action" embedding, to learn on action-free videos as well
                language_condition=language_condition,  # condition on language embedding
                language_embed_dim=language_embed_dim,  # embedding dimension for each token
                language_max_len=language_max_len,  # maximum tokens per prompt
                img_goal_condition=img_goal_condition,  # condition the future on image goal
                )
    if ckpt_path is not None:
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=torch.device('cpu'), weights_only=False))
            print("loaded dlp model from checkpoint")
        except:
            print("dlp model checkpoint not found")

    return model



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DLPWM Video Prediction Evaluation")
    parser.add_argument("-d", "--dataset", type=str, default='balls',
                        help="dataset to use: ['balls', 'traffic', 'clevrer', 'obj3d128', ...]")
    parser.add_argument("--model_type", type=str, default='ddlp',
                        help="dataset to use: ['dlp', 'ddlp']")
    parser.add_argument("-p", "--path", type=str,
                        help="path to model directory, e.g. ./310822_141959_balls_ddlp")
    parser.add_argument("--checkpoint", type=str,
                        help="direct path to model checkpoint, e.g. ./checkpoints/ddlp-obj3d128/obj3d_ddlp.pth",
                        default="")
    parser.add_argument("--use_last", action='store_true',
                        help="use the last checkpoint instead of best")
    parser.add_argument("--use_best_elbo", action='store_true',
                        help="use the best checkpoint according to elbo value")
    parser.add_argument("--use_train", action='store_true',
                        help="use the train set for the predictions")
    parser.add_argument("--sample", action='store_true',
                        help="use stochastic (non-deterministic) predictions")
    parser.add_argument("--cpu", action='store_true',
                        help="use cpu for inference")
    parser.add_argument("--ctx", action='store_true',
                        help="use context for inference")
    parser.add_argument("-c", "--cond_steps", type=int, help="the initial number of frames for predictions", default=-1)
    parser.add_argument("-b", "--batch_size", type=int, help="batch size", default=10)
    parser.add_argument("--horizon", type=int, help="timestep horizon for prediction", default=50)
    parser.add_argument("--prefix", type=str, default='',
                        help="prefix used for model saving")
    parser.add_argument("--max_clips", type=int, default=50,
                        help="maximum number of clips to evaluate (-1 for all)")
    parser.add_argument("--tag", type=str, default='',
                        help="optional tag for saved output files")
    parser.add_argument("--num_save_clips", type=int, default=5,
                        help="number of sample/worst clips to save for failure filmstrips (0 to disable)")
    parser.add_argument("--lpwm_dir", type=str, default='',
                        help="optional path to the upstream lpwm repository root")
    args = parser.parse_args()
    # parse input
    dir_path = args.path
    checkpoint_path = args.checkpoint
    ds = args.dataset
    model_type = args.model_type
    use_train = args.use_train
    cond_steps = args.cond_steps
    timestep_horizon = args.horizon
    batch_size = args.batch_size
    use_cpu = args.cpu
    use_ctx = args.ctx
    use_best_lpips = not args.use_best_elbo
    deterministic = not args.sample
    max_clips = args.max_clips
    save_tag = args.tag
    num_save_clips = args.num_save_clips
    prefix = args.prefix
    # load model config
    if model_type == 'dlp' or model_type == 'gdlp':
        pref = model_type = 'gdlp'
    else:
        pref = model_type = 'gddlp'
    model_ckpt_name = f'{ds}_{pref}{prefix}.pth'
    if use_best_lpips:
        model_best_ckpt_name = f'{ds}_{pref}{prefix}_best_lpips.pth'
    else:
        model_best_ckpt_name = f'{ds}_{pref}{prefix}_best.pth'
    use_last = args.use_last if os.path.exists(os.path.join(dir_path, f'saves/{model_best_ckpt_name}')) else True
    conf_path = os.path.join(dir_path, 'hparams.json')
    with open(conf_path, 'r') as f:
        config = json.load(f)
    if use_cpu:
        device = torch.device("cpu")
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")

    if checkpoint_path.endswith('.pth'):
        ckpt_path = checkpoint_path
    else:
        ckpt_path = os.path.join(dir_path, f'saves/{model_ckpt_name if use_last else model_best_ckpt_name}')

    print(f'ckpt path: {ckpt_path}')
    model = load_dlp_from_config(conf_path, ckpt_path, pref)
    model = model.to(device)
    model.eval()

    # create dir for results
    pred_dir = os.path.join(dir_path, 'eval')
    os.makedirs(pred_dir, exist_ok=True)

    # conditional frames
    cond_steps = cond_steps if cond_steps > 0 else config['timestep_horizon']
    val_mode = 'train' if use_train else 'test'
    if model_type == 'dlp':
        results = eval_dlp_im_metric(model, device, val_mode=val_mode,
                                     config=config,
                                     eval_dir=pred_dir, metrics=('ssim', 'psnr', 'lpips'),
                                     batch_size=batch_size)
    else:
        results = eval_lpwm_im_metric(model, device, timestep_horizon=timestep_horizon, val_mode=val_mode,
                                      config=config,
                                      eval_dir=pred_dir, cond_steps=cond_steps, metrics=('ssim', 'psnr', 'lpips'),
                                      batch_size=batch_size, use_all_ctx=use_ctx, deterministic=deterministic,
                                      max_clips=max_clips, save_tag=save_tag, num_save_clips=num_save_clips)
    print(f'summary: ssim={results.get("ssim"):.4f}, psnr={results.get("psnr"):.2f}, lpips={results.get("lpips"):.4f}')
