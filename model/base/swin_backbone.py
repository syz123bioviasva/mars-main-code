import torch
import torch.nn as nn
from .swin_transformer import SwinStage, PatchEmbed, PatchMerging
from misc.log import log

class SwinBackbone(nn.Module):
    def __init__(self, w, r, n):
        super().__init__()
        # 基础配置
        img_size = 640
        embed_dim = int(96 * w)  # 基础通道数
        depths = [2, 2, 6, 2]
        num_heads = [3, 6, 12, 24]
        window_size = 7
        
        log.inf(f"Creating Swin-T backbone with w={w}, img_size={img_size}, embed_dim={embed_dim}")
        
        # 创建各个阶段的层
        self.layers = nn.ModuleList()
        
        # Stage 1: Patch Embedding + 额外的下采样
        self.layers.append(
            nn.Sequential(
                PatchEmbed(
                    in_c=3,
                    embed_dim=embed_dim,
                    patch_size=4,
                    norm_layer=nn.LayerNorm
                ),
                # 添加额外的下采样以匹配YOLOv5的8倍下采样
                PatchMerging(
                    dim=embed_dim,
                    c2=embed_dim * 2,
                    norm_layer=nn.LayerNorm
                ),
                # 添加1x1卷积调整通道数回embed_dim
                nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1),
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=True)
            )
        )
        
        # 构建Swin Transformer的各个阶段
        dpr = [x.item() for x in torch.linspace(0, 0.2, sum(depths))]  # stochastic depth decay rule
        cur = 0
        
        for i_layer in range(len(depths)):
            # 添加Swin Transformer块
            layer = SwinStage(
                dim=int(embed_dim * 2 ** i_layer),
                c2=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=4.0,
                qkv_bias=True,
                drop=0.0,
                attn_drop=0.0,
                drop_path=dpr[cur:cur + depths[i_layer]],
                norm_layer=nn.LayerNorm,
                use_checkpoint=False
            )
            self.layers.append(layer)
            cur += depths[i_layer]
            
            # 除了最后一层，每层后添加PatchMerging
            if i_layer < len(depths) - 1:
                self.layers.append(
                    PatchMerging(
                        dim=int(embed_dim * 2 ** i_layer),
                        c2=int(embed_dim * 2 ** (i_layer + 1)),
                        norm_layer=nn.LayerNorm
                    )
                )
        
        # 获取每个stage的输出通道数
        self.out_channels = [
            embed_dim,        # 96 for w=1.0
            embed_dim * 2,    # 192 for w=1.0
            embed_dim * 4,    # 384 for w=1.0
        ]
        
        # 添加调整层以匹配预期的通道数
        target_channels = [
            embed_dim,        # 96 for w=1.0
            embed_dim * 2,    # 192 for w=1.0
            embed_dim * 4,    # 384 for w=1.0
        ]
        self.adjust_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ) for in_ch, out_ch in zip(self.out_channels, target_channels)
        ])
        
        log.inf("Swin output channels: {}".format(self.out_channels))
        log.inf("Target output channels: {}".format(target_channels))

    def forward(self, x):
        """Forward function."""
        # 存储各阶段的特征图
        features = []
        stage_count = 0
        
        # 通过各个stage
        for i, layer in enumerate(self.layers):
            if isinstance(layer, SwinStage):
                # 将序列格式转换为卷积格式
                B, L, C = x.shape
                H = W = int(L ** 0.5)
                x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
                # 通过SwinStage
                x = layer(x)
                # 只收集前三个stage的特征图
                if stage_count < 3:
                    features.append(x)
                stage_count += 1
                # 将卷积格式转换回序列格式
                B, C, H, W = x.shape
                x = x.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)
            elif isinstance(layer, nn.Sequential) and any(isinstance(m, PatchEmbed) for m in layer):
                # 第一个stage (包含PatchEmbed) 输出的是 (B, C, H, W) 格式
                x = layer(x)
                # 转换为序列格式 (B, H*W, C) 给后续的Transformer使用
                B, C, H, W = x.shape
                x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
            else:
                # PatchMerging层需要(B, C, H, W)格式
                B, L, C = x.shape
                H = W = int(L ** 0.5)
                x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
                x = layer(x)  # PatchMerging输出(B, 2*C, H/2, W/2)
                B, C, H, W = x.shape
                x = x.flatten(2).transpose(1, 2)  # 转回(B, H*W, C)格式
        
        # 调整通道数
        adjusted_features = []
        for i, feat in enumerate(features):
            adjusted_features.append(self.adjust_layers[i](feat))
        
        return tuple(adjusted_features)  # 返回元组形式的特征图列表 