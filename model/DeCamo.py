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
from backbone.pvt import pvt_v2_b2, pvt_v2_b4
from transformers import CLIPModel, CLIPTokenizer
from timm.models import create_model
import collections
import cv2

# ====================================================================
#  (Revealability Loss) 
# ====================================================================
class RevealabilityLoss(nn.Module):
    def __init__(self, margin=0.1):
        super(RevealabilityLoss, self).__init__()
        self.margin = margin 

    def forward(self, Delta_k_tensor, mask):
        loss = 0.0
        K = Delta_k_tensor.shape[1]
        eps = 1e-6 
        
        for i in range(K):
            Delta_k = Delta_k_tensor[:, i, :, :, :]
            if Delta_k.shape[2:] != mask.shape[2:]:
                curr_mask = F.interpolate(mask, size=Delta_k.shape[2:], mode='bilinear', align_corners=False)
            else:
                curr_mask = mask
                
            fg_mask = curr_mask
            bg_mask = 1.0 - curr_mask
            
            fg_sum = (Delta_k * fg_mask).sum(dim=(2, 3))
            fg_count = fg_mask.sum(dim=(2, 3)) + eps
            fg_mean = fg_sum / fg_count
            
            bg_sum = (Delta_k * bg_mask).sum(dim=(2, 3))
            bg_count = bg_mask.sum(dim=(2, 3)) + eps
            bg_mean = bg_sum / bg_count
            
            branch_loss = F.relu(self.margin - (fg_mean - bg_mean))
            loss += branch_loss.mean()
            
        return loss / K

# ====================================================================
#  (Concealment Prompt Learner)
# ====================================================================
class ConcealmentPromptLearner(nn.Module):
    def __init__(self, ctx_dim=512):
        super(ConcealmentPromptLearner, self).__init__()
        classnames = [
            "texture mimicry",       
            "background matching",   
            "disruptive coloration", 
            "shadow elimination"     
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
    def __init__(self, in_channels=512, d_model=256):
        super(ConcealmentAttributeRouter, self).__init__()
        self.W_f = nn.Conv2d(in_channels, d_model, kernel_size=1)
        self.W_q = nn.Linear(in_channels, d_model)
        self.u = nn.Conv2d(d_model, 1, kernel_size=1, bias=False)
        self.tau = 0.1 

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
        pi_k = F.softmax(e_k / self.tau, dim=1) 

        return A_k, pi_k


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
    
class CounterfactualIntervention(nn.Module):
    def __init__(self, channels=512, num_attributes=4, rank=64):
        super(CounterfactualIntervention, self).__init__()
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
        
    def forward(self, F_img, A_k, U):
        K = A_k.shape[1]
        F_intervened_list = []
        
        for k in range(K):
            X_k = F_img * A_k[:, k:k+1, :, :]
            S_k = self.S_out[k](self.S_in[k](X_k))
            R_k = self.R_out[k](self.R_in[k](X_k))
            F_k = F_img + self.eta * U * (R_k - S_k)
            F_intervened_list.append(F_k)
            
        return F_intervened_list

class RevealabilityConsensus(nn.Module):
    def __init__(self):
        super(RevealabilityConsensus, self).__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.xi = nn.Parameter(torch.tensor(0.5))
        self.epsilon = 0.1 

    def forward(self, l_0, l_k_list, U, pi_k):
        B, K = pi_k.shape
        w_k_logits = []
        Delta_k_list = []
        
        for k in range(K):
            Delta_k = U * (l_k_list[k] - l_0)
            Delta_k_list.append(Delta_k)
            
            gap_delta = Delta_k.mean(dim=(1, 2, 3)) 
            var_delta = Delta_k.view(B, -1).var(dim=1) 
            
            r_k = torch.log(pi_k[:, k] + 1e-8) + self.beta * gap_delta - self.xi * var_delta
            w_k_logits.append(r_k.unsqueeze(1))
            
        w_k_logits = torch.cat(w_k_logits, dim=1) 
        w_k = F.softmax(w_k_logits / self.epsilon, dim=1) 
        
        final_logit = l_0.clone()
        for k in range(K):
            final_logit = final_logit + w_k[:, k:k+1, None, None] * Delta_k_list[k]
            
        return final_logit, Delta_k_list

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

        A_k, pi_k = self.router(f4, q_k)

        l_0 = self.decoder(f1, f2, f3, f4) 
        P_0 = torch.sigmoid(l_0)
        
        U = 1.0 - torch.abs(2.0 * P_0 - 1.0)
        
        U_f4 = F.adaptive_avg_pool2d(U, f4.shape[2:])
        U_f3 = F.adaptive_avg_pool2d(U, f3.shape[2:])

        A_k_f3 = F.interpolate(A_k, size=f3.shape[2:], mode='bilinear', align_corners=False)

        F4_intervened_list = self.intervention_f4(f4, A_k, U_f4)
        F3_intervened_list = self.intervention_f3(f3, A_k_f3, U_f3)

        l_k_list = []

        for F4_k, F3_k in zip(F4_intervened_list, F3_intervened_list):
            l_k = self.decoder(f1, f2, F3_k, F4_k)
            l_k_list.append(l_k)

        final_logit, Delta_k_list = self.consensus(l_0, l_k_list, U, pi_k)

        H, W = rgb.shape[2:]
        final_out = F.interpolate(final_logit, size=(H, W), mode='bilinear', align_corners=False)

        if self.training:
            Delta_k_tensor = torch.stack(Delta_k_list, dim=1)
            return final_out, Delta_k_tensor
        else:
            return torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out), torch.sigmoid(final_out)