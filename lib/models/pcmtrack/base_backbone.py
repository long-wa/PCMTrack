from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import resize_pos_embed
# from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.layers import DropPath, to_2tuple, trunc_normal_

from lib.models.layers.patch_embed import PatchEmbed
from lib.models.pcmtrack.utils import combine_tokens, recover_tokens


class BaseBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        # for original ViT
        self.pos_embed = None
        self.img_size = [224, 224]
        self.patch_size = 16
        self.embed_dim = 384

        # ++++++++++++++++++++++
        self.num=0
        self.use_layer = 4
        self.theta = 0.4
        self.nbins = None
        self.sample_N = 5
        self.time_bin_num = 4
        self.num_tokens = None
        self.prompt_embeddings_state = None
        # self.prompt_embeddings_bbox = None
        self.prompt_bbox_proj = None
        self.prompt_bbox_mlp = None
        self.prompt_embedding_text = None
        self.prompt_gru = None
        self.prompt_gru_fc = None
        # self.prompt_temp1 = None
        # self.prompt_temp2 = None
        self.prompt_ot_layer = None
        # ++++++++++++++++++++++

        self.cat_mode = 'direct'

        self.pos_embed_z = None
        self.pos_embed_x = None

        self.template_segment_pos_embed = None
        self.search_segment_pos_embed = None

        self.return_inter = False
        self.return_stage = [2, 5, 8, 11]

        self.add_cls_token = False
        self.add_sep_seg = False

    def finetune_track(self, cfg, patch_start_index=1):

        search_size = to_2tuple(cfg.DATA.SEARCH.SIZE)
        template_size = to_2tuple(cfg.DATA.TEMPLATE.SIZE)
        new_patch_size = cfg.MODEL.BACKBONE.STRIDE

        self.cat_mode = cfg.MODEL.BACKBONE.CAT_MODE
        self.return_inter = cfg.MODEL.RETURN_INTER
        self.return_stage = cfg.MODEL.RETURN_STAGES
        self.add_sep_seg = cfg.MODEL.BACKBONE.SEP_SEG

        # resize patch embedding
        if new_patch_size != self.patch_size:
            print('Inconsistent Patch Size With The Pretrained Weights, Interpolate The Weight!')
            old_patch_embed = {}
            for name, param in self.patch_embed.named_parameters():
                if 'weight' in name:
                    param = nn.functional.interpolate(param, size=(new_patch_size, new_patch_size),
                                                      mode='bicubic', align_corners=False)
                    param = nn.Parameter(param)
                old_patch_embed[name] = param
            self.patch_embed = PatchEmbed(img_size=self.img_size, patch_size=new_patch_size, in_chans=3,
                                          embed_dim=self.embed_dim)
            self.patch_embed.proj.bias = old_patch_embed['proj.bias']
            self.patch_embed.proj.weight = old_patch_embed['proj.weight']

        # for patch embedding
        patch_pos_embed = self.pos_embed[:, patch_start_index:, :]
        patch_pos_embed = patch_pos_embed.transpose(1, 2)
        B, E, Q = patch_pos_embed.shape
        P_H, P_W = self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size
        patch_pos_embed = patch_pos_embed.view(B, E, P_H, P_W)

        # for search region
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        search_patch_pos_embed = nn.functional.interpolate(patch_pos_embed, size=(new_P_H, new_P_W), mode='bicubic',
                                                           align_corners=False)
        search_patch_pos_embed = search_patch_pos_embed.flatten(2).transpose(1, 2)

        # for template region
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        template_patch_pos_embed = nn.functional.interpolate(patch_pos_embed, size=(new_P_H, new_P_W), mode='bicubic',
                                                             align_corners=False)
        template_patch_pos_embed = template_patch_pos_embed.flatten(2).transpose(1, 2)

        self.pos_embed_z = nn.Parameter(template_patch_pos_embed)
        self.pos_embed_x = nn.Parameter(search_patch_pos_embed)

        # for cls token (keep it but not used)
        if self.add_cls_token and patch_start_index > 0:
            cls_pos_embed = self.pos_embed[:, 0:1, :]
            self.cls_pos_embed = nn.Parameter(cls_pos_embed)

        # separate token and segment token
        if self.add_sep_seg:
            self.template_segment_pos_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.template_segment_pos_embed = trunc_normal_(self.template_segment_pos_embed, std=.02)
            self.search_segment_pos_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.search_segment_pos_embed = trunc_normal_(self.search_segment_pos_embed, std=.02)

        # self.cls_token = None
        # self.pos_embed = None

        if self.return_inter:
            for i_layer in self.return_stage:
                if i_layer != 11:
                    norm_layer = partial(nn.LayerNorm, eps=1e-6)
                    layer = norm_layer(self.embed_dim)
                    layer_name = f'norm{i_layer}'
                    self.add_module(layer_name, layer)

    def forward_features(self, z, x, ref_bbox_coord):
        # print('=============')
        # self.num += 1
        # print(self.num)
        # print(self.prompt_embeddings_state)
        # print('=============')
        # if self.num == 86:
        #     print('ok')

        B, H, W = x.shape[0], x.shape[2], x.shape[3]

        x = self.patch_embed(x)  # (2,576,768)
        z = self.patch_embed(z)  # (2,144,768)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z += self.pos_embed_z
        x += self.pos_embed_x

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed

        x = combine_tokens(z, x, mode=self.cat_mode)  # (2,720,768)
        x = torch.cat((self.prompt_embeddings_state.expand(B, -1, -1), x), dim=1)  # (2,760,768)
        if self.add_cls_token:
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_drop(x)
        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        # +++++++++++++ 拼接时序的文本提示和bbox ++++++++
        text_prompt, text_prompt_tgt = self.cat_time_prompt_bbox(ref_bbox_coord, self.prompt_embedding_text)  #  (2,40,768)

        for i, blk in enumerate(self.blocks):
            if i < self.use_layer:
                x = blk(x)
                text_prompt = blk(text_prompt)
            elif i == self.use_layer:
                feat_prompt = x[:, :self.num_tokens, :]  # (2,40,768)
                z = x[:, self.num_tokens:self.num_tokens+lens_z, :]  # (2,144,768)
                x = x[:, -lens_x:, :]  # (2,576,768)
                text_prompt_loss,  tp_con_loss, tp_kl_loss = self.state_contrastive_kl_loss(text_prompt, feat_prompt)
                # ot_loss = self.optimal_transport_loss(z, feat_prompt)
                # with torch.no_grad():
                feat_prompt = self.prompt_ot_layer(feat_prompt, z)
                text_prompt = self.prompt_ot_layer(text_prompt, z)

                text_prompt_pred, text_prompt = self.temporal_prompts(feat_prompt, text_prompt)
                text_pred_loss = self.text_pred_loss(text_prompt_pred, text_prompt_tgt)
                feat_prompt = (1 - self.theta)*feat_prompt + self.theta*text_prompt
                x = torch.cat((text_prompt_pred, feat_prompt, z, x), dim=1)  # (2,760,768)
                x = blk(x)
            else:
                x = blk(x)

        # lens_z = self.pos_embed_z.shape[1]
        # lens_x = self.pos_embed_x.shape[1]
        x = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)

        aux_dict = {"attn": None,
                    "text_prompt_loss": text_prompt_loss,
                    "tp_con_loss": tp_con_loss,
                    "tp_kl_loss": tp_kl_loss,
                    # "ot_loss": ot_loss,
                    'text_pred_loss': text_pred_loss
                    }
        return self.norm(x), aux_dict

    def forward_features_test(self, z, x, ref_bbox_coord):
        # print('=============')
        # self.num += 1
        # print(self.num)
        # print(self.prompt_embeddings_state)
        # print('=============')
        # if self.num == 86:
        #     print('ok')

        B, H, W = x.shape[0], x.shape[2], x.shape[3]

        x = self.patch_embed(x)  # (2,576,768)
        z = self.patch_embed(z)  # (2,144,768)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z += self.pos_embed_z
        x += self.pos_embed_x

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed

        x = combine_tokens(z, x, mode=self.cat_mode)  # (2,720,768)
        x = torch.cat((self.prompt_embeddings_state.expand(B, -1, -1), x), dim=1)  # (2,760,768)
        if self.add_cls_token:
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_drop(x)
        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        # +++++++++++++ 拼接时序的文本提示和bbox ++++++++
        text_prompt, _ = self.cat_time_prompt_bbox(ref_bbox_coord,
                                                                 self.prompt_embedding_text, test_phase=True)  # (2,40,768)
        for i, blk in enumerate(self.blocks):
            if i < self.use_layer:
                x = blk(x)
                text_prompt = blk(text_prompt)
            elif i == self.use_layer:
                feat_prompt = x[:, :self.num_tokens, :]  # (2,40,768)
                z = x[:, self.num_tokens:self.num_tokens + lens_z, :]  # (2,144,768)
                x = x[:, -lens_x:, :]  # (2,576,768)
                # text_prompt_loss, tp_con_loss, tp_kl_loss = self.state_contrastive_kl_loss(text_prompt, feat_prompt)
                # ot_loss = self.optimal_transport_loss(z, feat_prompt)
                # with torch.no_grad():
                feat_prompt = self.prompt_ot_layer(feat_prompt, z)
                text_prompt = self.prompt_ot_layer(text_prompt, z)

                text_prompt_pred, text_prompt = self.temporal_prompts(feat_prompt, text_prompt)
                feat_prompt = (1 - self.theta) * feat_prompt + self.theta * text_prompt
                x = torch.cat((text_prompt_pred, feat_prompt, z, x), dim=1)  # (2,760,768)
                x = blk(x)
            else:
                x = blk(x)

        # lens_z = self.pos_embed_z.shape[1]
        # lens_x = self.pos_embed_x.shape[1]
        x = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)

        aux_dict = {"attn": None,
                    }
        return self.norm(x), aux_dict

    def forward(self, z, x,  ref_bbox_coord=None, tv_state_target=None, gt_bbox=None, train_phase=None, **kwargs):
        """
        Joint feature extraction and relation modeling for the basic ViT backbone.
        Args:
            z (torch.Tensor): template feature, [B, C, H_z, W_z]
            x (torch.Tensor): search region feature, [B, C, H_x, W_x]

        Returns:
            x (torch.Tensor): merged template and search region feature, [B, L_z+L_x, C]
            attn : None
        """
        if train_phase == 'test':
            x, aux_dict = self.forward_features_test(z, x, ref_bbox_coord=ref_bbox_coord)
        else:
            x, aux_dict = self.forward_features(z, x, ref_bbox_coord=ref_bbox_coord)


        return x, aux_dict

    # def bbox_to_tgt(self, bbox_coord):
    #     bbox_coord = bbox_coord.clamp(min=0.01, max=0.99)  # 阈值截断
    #
    #     bbox_coord[:, 0] = bbox_coord[:, 0] * self.nbins
    #     bbox_coord[:, 1] = (bbox_coord[:, 1] + 1) * self.nbins
    #     bbox_coord[:, 2] = bbox_coord[:, 2] * self.nbins
    #     bbox_coord[:, 3] = (bbox_coord[:, 3] + 1) * self.nbins
    #     bbox_coord = bbox_coord.to(torch.long)
    #
    #     return bbox_coord

    # def bbox_to_tgt(self, bbox_coord):
    #     # 限制范围并映射到 [0, 799]
    #     bbox_coord = bbox_coord.clamp(min=0.0, max=0.99)
    #     bbox_coord[:, 0] = bbox_coord[:, 0] * self.nbins
    #     bbox_coord[:, 1] = (bbox_coord[:, 1] + 1) * self.nbins
    #     bbox_coord[:, 2] = bbox_coord[:, 2] * self.nbins
    #     bbox_coord[:, 3] = (bbox_coord[:, 3] + 1) * self.nbins
    #     bbox_coord = bbox_coord.to(torch.long)
    #
    #     # 对每个坐标单独嵌入
    #     bbox_gt_embedded_list = [self.prompt_embeddings_bbox(bbox_coord[:, i]) for i in range(4)]
    #     bbox_gt_embedded = torch.stack(bbox_gt_embedded_list, dim=1)  # (B, 4, 768)
    #     return bbox_gt_embedded

    # def bbox_to_tgt(self, bbox_coord):
    #     # 创建一个新的张量，而不是在原张量上进行原地操作
    #     # 先进行阈值截断
    #     bbox_clamped = torch.clamp(bbox_coord, min=0.01, max=0.99)
    #
    #     # 创建一个新的浮点型张量，避免原地操作
    #     bbox_scaled = torch.zeros_like(bbox_clamped)
    #     bbox_scaled[:, 0] = bbox_clamped[:, 0] * self.nbins
    #     bbox_scaled[:, 1] = (bbox_clamped[:, 1] + 1) * self.nbins
    #     bbox_scaled[:, 2] = bbox_clamped[:, 2] * self.nbins
    #     bbox_scaled[:, 3] = (bbox_clamped[:, 3] + 1) * self.nbins
    #
    #     # 转换为整数类型
    #     bbox_long = bbox_scaled.to(torch.long)
    #
    #     return bbox_long

    # @torch.no_grad()
    def cat_time_prompt_bbox(self, text_bbox_traj, prompt_text, test_phase=False):  # shuru (6,B,4)
        # torch.autograd.set_detect_anomaly(True)
        B = text_bbox_traj.shape[1]  #
        # ------------------------------------------------
        text_bbox_time = torch.unbind(text_bbox_traj, dim=0)
        text_prompt_time = torch.unbind(prompt_text, dim=0)
        text_bbox_time_list = []
        for bbox_t in text_bbox_time:
            # bbox_gt = self.bbox_to_tgt(bbox_t)
            # print(torch.max(bbox_gt))
            # print(f"Before embedding: {self.prompt_embeddings_bbox._version}")
            # bbox_gt = self.prompt_embeddings_bbox(bbox_gt.clone())
            # print(f"After embedding: {self.prompt_embeddings_bbox._version}")
            # bbox_gt = bbox_gt.requires_grad_(True)

            bbox_t = bbox_t.unsqueeze(-1)  # (2,4,1)
            bbox_t = self.prompt_bbox_proj(bbox_t)  # (2,4,768)
            bbox_t = self.prompt_bbox_mlp(bbox_t)
            text_bbox_time_list.append(bbox_t)
        # text_bbox_time = [self.bbox_to_tgt(bbox_t) for bbox_t in text_bbox_time]
        text_prompt_cur = text_bbox_time_list[-1]
        text_prompt_list2 = []
        if test_phase:
            for prompt_, bbox_ in zip(text_prompt_time, text_bbox_time_list):
                text_p_cat = torch.cat([prompt_.expand(B, -1, -1), bbox_], dim=1)
                text_prompt_list2.append(text_p_cat)
        else:
            for prompt_, bbox_ in zip(text_prompt_time, text_bbox_time_list[:self.sample_N]):
                text_p_cat = torch.cat([prompt_.expand(B, -1, -1), bbox_], dim=1)
                text_prompt_list2.append(text_p_cat)
        text_prompt = torch.cat(text_prompt_list2, dim=1)
        # text_prompt = [torch.cat([prompt_.expand(B, -1, -1), bbox_], dim=1) for prompt_, bbox_ in zip(text_prompt_time, text_bbox_time_list[:5])]
        # text_prompt = torch.cat(text_prompt, dim=1)
        return text_prompt, text_prompt_cur

    def cat_time_prompt_bbox_test(self, text_bbox_traj, prompt_text):  # shuru (6,B,4)
        # torch.autograd.set_detect_anomaly(True)
        B = text_bbox_traj.shape[1]  #
        # ------------------------------------------------
        text_bbox_time = torch.unbind(text_bbox_traj, dim=0)
        text_prompt_time = torch.unbind(prompt_text, dim=0)
        text_bbox_time_list = []
        for bbox_t in text_bbox_time:
            # bbox_gt = self.bbox_to_tgt(bbox_t)
            # print(torch.max(bbox_gt))
            # print(f"Before embedding: {self.prompt_embeddings_bbox._version}")
            # bbox_gt = self.prompt_embeddings_bbox(bbox_gt.clone())
            # print(f"After embedding: {self.prompt_embeddings_bbox._version}")
            # bbox_gt = bbox_gt.requires_grad_(True)

            bbox_t = bbox_t.unsqueeze(-1)  # (2,4,1)
            bbox_t = self.prompt_bbox_proj(bbox_t)  # (2,4,768)
            bbox_t = self.prompt_bbox_mlp(bbox_t)
            text_bbox_time_list.append(bbox_t)
        # text_bbox_time = [self.bbox_to_tgt(bbox_t) for bbox_t in text_bbox_time]
        text_prompt_cur = text_bbox_time_list[-1]
        text_prompt_list2 = []
        for prompt_, bbox_ in zip(text_prompt_time, text_bbox_time_list[:5]):
            text_p_cat = torch.cat([prompt_.expand(B, -1, -1), bbox_], dim=1)
            text_prompt_list2.append(text_p_cat)
        text_prompt = torch.cat(text_prompt_list2, dim=1)
        # text_prompt = [torch.cat([prompt_.expand(B, -1, -1), bbox_], dim=1) for prompt_, bbox_ in zip(text_prompt_time, text_bbox_time_list[:5])]
        # text_prompt = torch.cat(text_prompt, dim=1)
        return text_prompt, text_prompt_cur

    def temporal_prompts(self, global_prompt, local_prompt):
        temporal, refined = self.prompt_gru(global_prompt, local_prompt)
        position = self.prompt_gru_fc(temporal[:, -1])
        return position.reshape(temporal.size(0), 4, self.embed_dim), refined

    def compute_cosine_similarity(self, feat_t, feat_p, epsilon):
        """
        计算提示特征 feat_p 和图像特征 feat_z 的余弦相似度矩阵
        feat_t: [B, 144, 768] (文本特征)
        feat_p: [B, 40, 768] (图像特征)
        返回: [B, 144, 40] (相似度矩阵)
        """
        # 归一化特征向量（余弦相似度需要单位向量）
        # print("feat_t min/max:", feat_t.min().item(), feat_t.max().item())
        # print("feat_p min/max:", feat_p.min().item(), feat_p.max().item())
        feat_t = F.normalize(feat_t, p=2, dim=-1)  # [B, 144, 768]
        feat_p = F.normalize(feat_p, p=2, dim=-1)  # [B, 40, 768]

        # 计算相似度 (x @ z.transpose(-2, -1))
        similarity = torch.bmm(feat_t, feat_p.transpose(-2, -1))  # [B, 144, 40]  值在[-1,1]
        # print("Similarity matrix S1111 min/max:", similarity.min().item(), similarity.max().item())  # 调试输出
        similarity = -torch.log(torch.clamp(similarity, epsilon))
        # print(self.prompt_temp1)
        return similarity

    def sinkhorn_knopp(self, similarity, num_iterations=30, epsilon=1e-3):
        """
        Sinkhorn-Knopp 算法求解最优传输矩阵
        similarity: [B, 144, 40] (相似度矩阵)
        num_iterations: 迭代次数
        epsilon: 正则化系数 (防止数值不稳定)
        返回: [B, 144, 40] (传输矩阵 P)
        """
        B, N, M = similarity.shape

        # 初始化传输矩阵 (均匀分布)
        P = torch.ones_like(similarity) / M  # [B, 144, 40]

        # 迭代归一化 (行和列)
        for _ in range(num_iterations):
            # 行归一化 (每个文本描述的总概率为1)
            P = P / P.sum(dim=-1, keepdim=True).clamp(min=epsilon)

            # 列归一化 (每张图片的总概率为1)
            P = P / P.sum(dim=-2, keepdim=True).clamp(min=epsilon)

            # 乘以相似度矩阵 (Sinkhorn 更新)
            P = P * similarity

        # 最终归一化
        P = P / P.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return P

    def optimal_transport_loss(self, feat_t, feat_p, num_iterations=30, epsilon=1e-3):
        """
        计算最优传输对齐损失（最小化传输成本）
        x: [B, 144, 768] (文本特征)
        z: [B, 40, 768] (图像特征)
        返回: 标量损失值
        """
        # 计算相似度矩阵
        S = self.compute_cosine_similarity(feat_t, feat_p, epsilon)  # [B, 144, 40]
        # S_clipped = torch.clamp(S, min=epsilon)
        # S = -torch.log(torch.max(epsilon, S))
        # print("Similarity matrix S min/max:", S.min().item(), S.max().item())  # 调试输出


        # 计算传输矩阵 P
        P = self.sinkhorn_knopp(S, num_iterations, epsilon)  # [B, 144, 40]
        # print("Transport matrix P min/max:", P.min().item(), P.max().item())  # 调试输出
        # 计算损失 (最小化传输成本)
        loss = (P * S).sum()  # 等价于 <P, S>
        return loss

    def state_contrastive_kl_loss(self, s1, s2, alpha=5):  # s2为标签  (2,144,768)
        """
        Args:
            s1: Query tensor, shape [B, N, C]
            s2: Key tensor, shape [B, N, C]
            temp: Temperature parameter for contrastive loss (scalar)
            alpha: Weight for KL divergence loss (scalar, e.g., 0.5)
        Returns:
            total_loss: Combined loss (contrastive + KL)
            contrastive_loss: Batch-level contrastive loss (InfoNCE)
            kl_loss: KL divergence loss
        """

        # 1. 归一化（在特征维度 C 上）
        # B, _, _ = s1.shape
        s1 = s1.flatten(1)  # (2,30720)
        s2 = s2.flatten(1)  # (2,30720)
        s1_n = F.normalize(s1, dim=-1)  # [B, NC]
        s2_n = F.normalize(s2, dim=-1)  # [B, NC]

        # # 2. 对 N 维度取平均（得到 [B, C]）
        # s1_avg = s1.mean(dim=1)  # [B, C]
        # s2_avg = s2.mean(dim=1)  # [B, C]
        #
        # s1_var = s1.var(dim=1)  # [B, C]
        # s2_var = s2.var(dim=1)  # [B, C]
        #
        # s1_combined = torch.cat([s1_avg, s1_var], dim=-1)  # [B, 2*C]
        # s2_combined = torch.cat([s2_avg, s2_var], dim=-1)  # [B, 2*C]

        # s1_combined = s1_avg / s1_var  # [B, 2*C]
        # s2_combined = s2_avg / s2_var  # [B, 2*C]

        # ===== 对比损失（InfoNCE） =====
        # 3. 计算相似度矩阵 [B, B]
        sim_matrix = torch.mm(s1_n, s2_n.T)   # [B, B]
        # print(self.prompt_temp1)

        # 4. 正样本对：对角线（sim_matrix[b][b]）
        sim_target = torch.zeros(sim_matrix.size()).to(s1.device)
        sim_target.fill_diagonal_(1)  # 标签

        # 6. 计算交叉熵损失（InfoNCE）
        state_contrastive_loss = F.cross_entropy(sim_matrix, sim_target)

        # ===== KL 散度损失 =====
        # 7. 计算 s1 和 s2 的 KL 散度（KL(s1 || s2)）
        # 注意：KL 散度是非对称的，这里计算 KL(s1_avg || s2_avg)

        state_kl_loss =  -torch.sum(F.log_softmax(s1, dim=1) * F.softmax(s2, dim=1), dim=1).mean()

        # state_kl_loss = F.kl_div(
        #     input=F.log_softmax(s1, dim=-1),  # 输入分布（log_softmax）
        #     target=F.softmax(s2, dim=-1),  # 目标分布（softmax）
        #     reduction='batchmean'  # 对批次取平均
        # )

        # 8. 加权组合损失
        total_loss = state_contrastive_loss + state_kl_loss
        return total_loss, state_contrastive_loss, state_kl_loss

    def bbox_feat_loss(self, f1, f2):  # (B,C)
        f1 = F.normalize(f1, dim=-1)  # [B, C]
        f2 = F.normalize(f2, dim=-1)  # [B, C]

        sim_matrix = torch.mm(f1, f2.T)   # [B, B]
        sim_target = torch.zeros(sim_matrix.size()).to(f1.device)
        sim_target.fill_diagonal_(1)  # 标签
        bbox_feat_loss = F.cross_entropy(sim_matrix, sim_target)

        return bbox_feat_loss


    # def state_sim_loss(self, s1, s2, alpha=0.4):  # s2 为标签
    #     s1 = s1.flatten(1)
    #     s2 = s2.flatten(1)
    #     s1 = F.normalize(s1, dim=1)
    #     s2 = F.normalize(s2, dim=1)
    #
    #     p_m = s1 @ s2.transpose(0, 1) / (self.prompt_temp1+0.001)
    #     sim_target = torch.zeros(p_m.size()).to(s1.device)
    #     sim_target.fill_diagonal_(1)
    #     # 交叉熵损失
    #     state_loss_sim = -torch.sum(F.log_softmax(p_m, dim=1) * sim_target, dim=1).mean()
    #     # kl散度损失
    #     state_loss_kl = -torch.sum(F.log_softmax(s1, dim=1) * F.softmax(s2, dim=1), dim=1).mean()
    #
    #     state_loss = (1 - alpha) * state_loss_sim + alpha * state_loss_kl
    #
    #     return state_loss, state_loss_sim, state_loss_kl
