import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import numpy as np
import torch
import torch.nn as nn
import math
import copy

import torch.nn.functional as F
from pdb import set_trace as stx
import numbers
from einops import rearrange
from torch.utils import model_zoo
from backbone.pvt import pvt_v2_b4
from transformers import CLIPModel, CLIPTokenizer
from timm.models import create_model
import collections
import cv2

class RevealabilityLoss(nn.Module):
    def __init__(self, margin=0.1, lambda_bg=0.05, lambda_fg=0.02, delta_scale=5.0):
        super().__init__()
        self.margin = margin
        self.lambda_bg = lambda_bg
        self.lambda_fg = lambda_fg
        self.delta_scale = delta_scale

    def forward(self, Delta_k_tensor, mask, pi_k=None):
        B, K = Delta_k_tensor.shape[:2]
        eps = 1e-6
        branch_losses = []

        for k in range(K):
            Delta_k = Delta_k_tensor[:, k]
            Delta_k = self.delta_scale * torch.tanh(Delta_k / self.delta_scale)

            if Delta_k.shape[2:] != mask.shape[2:]:
                curr_mask = F.interpolate(mask, size=Delta_k.shape[2:], mode='bilinear', align_corners=False)
            else:
                curr_mask = mask

            fg_mask = curr_mask
            bg_mask = 1.0 - curr_mask

            fg_mean = (Delta_k * fg_mask).sum(dim=(2, 3)) / (fg_mask.sum(dim=(2, 3)) + eps)
            bg_mean = (Delta_k * bg_mask).sum(dim=(2, 3)) / (bg_mask.sum(dim=(2, 3)) + eps)
            bg_energy = (Delta_k.abs() * bg_mask).sum(dim=(2, 3)) / (bg_mask.sum(dim=(2, 3)) + eps)

            loss_rank = F.softplus(self.margin - (fg_mean - bg_mean))
            loss_bg = bg_energy
            loss_fg = F.softplus(self.margin - fg_mean)

            branch_loss = loss_rank + self.lambda_bg * loss_bg + self.lambda_fg * loss_fg
            branch_losses.append(branch_loss.mean(dim=1))

        branch_losses = torch.stack(branch_losses, dim=1)

        if pi_k is not None:
            weights = pi_k.detach()
            weights = weights / (weights.sum(dim=1, keepdim=True) + eps)
            loss = (branch_losses * weights).sum(dim=1).mean()
        else:
            loss = branch_losses.mean()

        return loss


# ====================================================================
# (Concealment Prompt Learner)
# ====================================================================
class ConcealmentPromptLearner(nn.Module):
    def __init__(self, ctx_dim=512):
        super(ConcealmentPromptLearner, self).__init__()
        classnames = [
            "texture mimicry",       
            "background matching",   
            "disruptive coloration", 
            "countershading"
        ]
        self.num_attributes = len(classnames)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        local_clip_path = "./clip_weights"  
        self.clip_model = CLIPModel.from_pretrained(local_clip_path).to(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(local_clip_path)
        self.clip_model.eval()
        
        for param in self.clip_model.parameters():
            param.requires_grad = False 
            
        prompts = [f"A photo of a hidden object concealed by {name}" for name in classnames]
        
        inputs = self.tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True) 
        
        self.register_buffer("text_features", text_features.float())
        self.ctx_offset = nn.Parameter(torch.zeros(self.num_attributes, ctx_dim))
        nn.init.normal_(self.ctx_offset, std=0.02) 

    def forward(self):
        q_k = self.text_features + self.ctx_offset
        return q_k

class ConcealmentAttributeRouter(nn.Module):
    def __init__(self, in_channels=512, d_model=256, tau=0.3):
        super(ConcealmentAttributeRouter, self).__init__()
        # self.W_f 和 self.W_q 将图像特征和文本查询映射到同一个 d 维空间
        self.W_f = nn.Conv2d(in_channels, d_model, kernel_size=1)
        self.W_q = nn.Linear(in_channels, d_model)
        self.u = nn.Conv2d(d_model, 1, kernel_size=1, bias=False)
        self.null_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, d_model // 4, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 4, 1, kernel_size=1)
        )
        # Explicit "no active concealment mechanism" option.
        self.null_bias = nn.Parameter(torch.zeros(1))
        # Keep the new null branch conservative at the start. The learnable
        # image-dependent head is zero-initialized, so it adds capacity without
        # changing the initial routing behavior abruptly.
        self.null_bias_offset = -0.2
        self.tau = tau
        nn.init.zeros_(self.null_head[-1].weight)
        nn.init.zeros_(self.null_head[-1].bias)

    def forward(self, F_img, q_k):
        B, C, H, W = F_img.shape
        K = q_k.shape[0]

        proj_F = self.W_f(F_img)              
        proj_q = self.W_q(q_k)                

        proj_q = proj_q.view(1, K, -1, 1, 1)  
        proj_F_exp = proj_F.unsqueeze(1)      
        
    
        feat = torch.tanh(proj_F_exp + proj_q) 
        feat = feat.view(B * K, -1, H, W)      
        
        s = self.u(feat)                       
        s = s.view(B, K, H, W)                 

        A_k = torch.sigmoid(s)  
        e_k = s.mean(dim=(2, 3))               
        null_logit = self.null_head(F_img).flatten(1) + self.null_bias + self.null_bias_offset
        pi_all = F.softmax(torch.cat([null_logit, e_k], dim=1) / self.tau, dim=1)
        pi_null = pi_all[:, :1]
        pi_k = pi_all[:, 1:]

        return A_k, pi_k, pi_null

class SharedDecoder(nn.Module):
    def __init__(self, in_channels=[64, 128, 320, 512], embed_dim=128):
        super(SharedDecoder, self).__init__()
        self.reduce4 = nn.Conv2d(in_channels[3], embed_dim, 1)
        self.reduce3 = nn.Conv2d(in_channels[2], embed_dim, 1)
        self.reduce2 = nn.Conv2d(in_channels[1], embed_dim, 1)
        self.reduce1 = nn.Conv2d(in_channels[0], embed_dim, 1)

        self.fuse3 = self._make_fusion_block(embed_dim)
        self.fuse2 = self._make_fusion_block(embed_dim)
        self.fuse1 = self._make_fusion_block(embed_dim)

        self.pred_head = nn.Conv2d(embed_dim, 1, 1)

    def _make_fusion_block(self, dim):
        return nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, dim), 
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, dim), 
            nn.ReLU(inplace=True)
        )

    def forward(self, f1, f2, f3, f_high):
        c4 = self.reduce4(f_high)
        c3 = self.reduce3(f3)
        c2 = self.reduce2(f2)
        c1 = self.reduce1(f1)

        c4_up = F.interpolate(c4, size=c3.shape[2:], mode='bilinear', align_corners=False)
        f_3 = self.fuse3(torch.cat([c4_up, c3], dim=1))

        f_3_up = F.interpolate(f_3, size=c2.shape[2:], mode='bilinear', align_corners=False)
        f_2 = self.fuse2(torch.cat([f_3_up, c2], dim=1))

        f_2_up = F.interpolate(f_2, size=c1.shape[2:], mode='bilinear', align_corners=False)
        f_1 = self.fuse1(torch.cat([f_2_up, c1], dim=1))

        logit = self.pred_head(f_1) 
        return logit
    
# ====================================================================
#     S: countershading/background-like evidence to suppress.
#     R: recovery evidence, optionally projected orthogonal to q_k.
# ====================================================================
class CounterfactualIntervention(nn.Module):
    def __init__(self, channels=512, num_attributes=4, rank=64, clip_ratio=0.25, init_gate=0.02):
        super(CounterfactualIntervention, self).__init__()
        self.channels = channels
        self.clip_ratio = clip_ratio
        self.init_gate = init_gate
        self.gate_offset = math.log(init_gate / (1.0 - init_gate))
        self.eta = nn.Parameter(torch.tensor(0.5)) 

        def make_spatial_lowrank():
            return nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, rank, kernel_size=1, bias=False)
            )
        
        self.S_in = nn.ModuleList([make_spatial_lowrank() for _ in range(num_attributes)])
        self.S_out = nn.ModuleList([nn.Conv2d(rank, channels, 1) for _ in range(num_attributes)])
        
        self.R_in = nn.ModuleList([make_spatial_lowrank() for _ in range(num_attributes)])
        self.R_out = nn.ModuleList([nn.Conv2d(rank, channels, 1) for _ in range(num_attributes)])

        self.orthogonal_strength = nn.Parameter(torch.zeros(num_attributes))
        self.bg_strength = nn.Parameter(torch.zeros(num_attributes))
        self.clip_strength = nn.Parameter(torch.zeros(num_attributes))
        self._init_depthwise_lowpass()

    def _gate(self, raw_gate):
        return torch.sigmoid(raw_gate + self.gate_offset)

    def gate_stats(self):
        with torch.no_grad():
            return {
                'orthogonal_gate_mean': self._gate(self.orthogonal_strength).mean().item(),
                'bg_gate_mean': self._gate(self.bg_strength).mean().item(),
                'clip_gate_mean': self._gate(self.clip_strength).mean().item(),
            }

    def _init_depthwise_lowpass(self):
        kernel = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.0
        for branch in list(self.S_in) + list(self.R_in):
            depthwise = branch[0]
            with torch.no_grad():
                depthwise.weight.zero_()
                depthwise.weight[:, 0, :, :] = kernel.to(depthwise.weight.device)

    def _resize_q(self, q):
        if q.numel() == self.channels:
            return q
        q = q.view(1, 1, -1)
        q = F.interpolate(q, size=self.channels, mode='linear', align_corners=False)
        return q.view(-1)

    def _orthogonal_recovery(self, R_k, q, branch_id):
        q_c = self._resize_q(q).to(dtype=R_k.dtype, device=R_k.device)
        q_c = q_c / (q_c.norm(p=2) + 1e-6)
        q_c = q_c.view(1, -1, 1, 1)
        parallel = (R_k * q_c).sum(dim=1, keepdim=True) * q_c
        projected = R_k - parallel
        gate = self._gate(self.orthogonal_strength[branch_id])
        return R_k + gate * (projected - R_k)

    def _background_proxy(self, F_img):
        return F.avg_pool2d(F_img, kernel_size=7, stride=1, padding=3)

    def _clip_delta(self, F_img, delta, branch_id):
        feat_norm = F_img.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1)
        delta_norm = delta.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1)
        max_norm = self.clip_ratio * feat_norm + 1e-6
        clipped = delta * torch.clamp(max_norm / (delta_norm + 1e-6), max=1.0)
        gate = self._gate(self.clip_strength[branch_id])
        return delta + gate * (clipped - delta)

    def forward(self, F_img, A_k, U, q_k):
        K = A_k.shape[1]
        F_intervened_list = []
        bg_proxy = self._background_proxy(F_img)
        
        for k in range(K):
            A = A_k[:, k:k+1, :, :]
            X_k = F_img * A
            S_k = self.S_out[k](self.S_in[k](X_k))
            R_k = self.R_out[k](self.R_in[k](X_k))
            R_k = self._orthogonal_recovery(R_k, q_k[k], k)

            bg_gate = self._gate(self.bg_strength[k])
            S_k = S_k + bg_gate * A * (F_img - bg_proxy)

            delta = self.eta * U * (R_k - S_k)
            delta = self._clip_delta(F_img, delta, k)
            F_k = F_img + delta
            F_intervened_list.append(F_k)
            
        return F_intervened_list

class RevealabilityConsensus(nn.Module):
    def __init__(self, local_kernel=5, init_spatial_gate=0.02):
        super(RevealabilityConsensus, self).__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.xi = nn.Parameter(torch.tensor(0.5))
        self.spatial_consensus_strength = nn.Parameter(torch.zeros(1))
        self.init_spatial_gate = init_spatial_gate
        self.spatial_gate_offset = math.log(init_spatial_gate / (1.0 - init_spatial_gate))
        self.local_kernel = local_kernel
        self.epsilon = 0.1 

    def _spatial_gate(self):
        return torch.sigmoid(self.spatial_consensus_strength + self.spatial_gate_offset)

    def gate_stats(self):
        with torch.no_grad():
            return {
                'spatial_consensus_gate': self._spatial_gate().item(),
                'beta': self.beta.item(),
                'xi': self.xi.item(),
            }

    def _local_variance(self, x):
        pad = self.local_kernel // 2
        mean = F.avg_pool2d(x, self.local_kernel, stride=1, padding=pad)
        mean_sq = F.avg_pool2d(x * x, self.local_kernel, stride=1, padding=pad)
        return torch.clamp(mean_sq - mean * mean, min=0.0)

    def forward(self, l_0, l_k_list, U, A_k, pi_k, pi_null):
        B, K = pi_k.shape
        spatial_logits = []
        Delta_k_list = []
        H, W = l_0.shape[2:]
        A_k = F.interpolate(A_k, size=(H, W), mode='bilinear', align_corners=False)
        active_pi = pi_k / (pi_k.sum(dim=1, keepdim=True) + 1e-8)
        global_logits = []
        
        for k in range(K):
            Delta_k = U * (l_k_list[k] - l_0)
            Delta_k_list.append(Delta_k)

            gap_delta = Delta_k.mean(dim=(1, 2, 3))
            var_delta = Delta_k.view(B, -1).var(dim=1)
            global_r = torch.log(active_pi[:, k] + 1e-8) + self.beta * gap_delta - self.xi * var_delta
            global_logits.append(global_r.unsqueeze(1))

            local_var = self._local_variance(Delta_k)
            prior = torch.log(active_pi[:, k:k+1] + 1e-8).view(B, 1, 1, 1)
            evidence = self.beta * torch.tanh(Delta_k) - self.xi * torch.tanh(local_var)
            r_k = prior + A_k[:, k:k+1] * evidence
            spatial_logits.append(r_k)

        global_weights = F.softmax(torch.cat(global_logits, dim=1) / self.epsilon, dim=1)
        global_logit = l_0.clone()
        for k in range(K):
            global_logit = global_logit + global_weights[:, k:k+1, None, None] * Delta_k_list[k]

        null_logit = torch.log(pi_null + 1e-8).view(B, 1, 1, 1).expand(B, 1, H, W)
        all_logits = torch.cat([null_logit] + spatial_logits, dim=1)
        all_weights = F.softmax(all_logits / self.epsilon, dim=1)
        w_null = all_weights[:, :1]
        w_k = all_weights[:, 1:]
        
        spatial_logit = l_0.clone()
        for k in range(K):
            spatial_logit = spatial_logit + w_k[:, k:k+1] * Delta_k_list[k]

        spatial_gate = self._spatial_gate()
        final_logit = global_logit + spatial_gate.view(1, 1, 1, 1) * (spatial_logit - global_logit)
            
        return final_logit, Delta_k_list, w_null

class DeCamoNetwork(torch.nn.Module): 
    def __init__(self, trainsize):
        super(DeCamoNetwork, self).__init__()
        self.trainsize = trainsize
        
        self.encoder = pvt_v2_b4()
        try:
            pretrained_dict = torch.load('./backbone/pvt_v2_b4.pth', map_location='cpu')  
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in self.encoder.state_dict()}
            self.encoder.load_state_dict(pretrained_dict)
        except Exception:
            pass

        self.prompt_learner = ConcealmentPromptLearner()
        self.num_attributes = self.prompt_learner.num_attributes

        self.router = ConcealmentAttributeRouter()
        self.decoder = SharedDecoder()
        
        
        self.intervention_f4 = CounterfactualIntervention(channels=512, num_attributes=self.num_attributes)
    
        self.intervention_f3 = CounterfactualIntervention(channels=320, num_attributes=self.num_attributes)
        
        self.consensus = RevealabilityConsensus()

    def forward(self, rgb):
        if isinstance(rgb, list): 
            rgb = rgb[0]
        elif rgb.shape[1] > 3:
            rgb = rgb[:, :3, :, :]

        features = self.encoder(rgb) 
        f4, f3, f2, f1 = features[0], features[1], features[2], features[3]
        q_k = self.prompt_learner()

        
        A_k, pi_k, pi_null = self.router(f4, q_k)

        l_0 = self.decoder(f1, f2, f3, f4) 
        P_0 = torch.sigmoid(l_0)
        
        U = 1.0 - torch.abs(2.0 * P_0 - 1.0)
        
        
        U_f4 = F.adaptive_avg_pool2d(U, f4.shape[2:])
        U_f3 = F.adaptive_avg_pool2d(U, f3.shape[2:])
        
        A_k_f3 = F.interpolate(A_k, size=f3.shape[2:], mode='bilinear', align_corners=False)

        
        F4_intervened_list = self.intervention_f4(f4, A_k, U_f4, q_k)
        F3_intervened_list = self.intervention_f3(f3, A_k_f3, U_f3, q_k)

        l_k_list = []

        for F4_k, F3_k in zip(F4_intervened_list, F3_intervened_list):
            l_k = self.decoder(f1, f2, F3_k, F4_k)
            l_k_list.append(l_k)

        final_logit, Delta_k_list, w_null = self.consensus(l_0, l_k_list, U, A_k, pi_k, pi_null)

        H, W = rgb.shape[2:]
        final_out = F.interpolate(final_logit, size=(H, W), mode='bilinear', align_corners=False)

        if self.training:
            Delta_k_tensor = torch.stack(Delta_k_list, dim=1)
            base_out = F.interpolate(l_0, size=(H, W), mode='bilinear', align_corners=False)
            w_null = F.interpolate(w_null, size=(H, W), mode='bilinear', align_corners=False)
            return final_out, Delta_k_tensor, pi_k, pi_null, base_out, w_null
        else:
            return torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out)
