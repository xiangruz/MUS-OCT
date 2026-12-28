"""Original MUS-OCT cascaded U-Net architecture, with unused classes removed."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import init

class AttnBlock(nn.Module):
    """
    Transformer-style MHSA + FFN block for 3D feature maps.
    Input/Output: (B, C, H, W, D)
    """
    def __init__(self, in_ch: int, num_heads: int = 4, mlp_ratio: float = 4.0, gn_groups: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert in_ch % num_heads == 0, f"in_ch ({in_ch}) must be divisible by num_heads ({num_heads})"
        self.in_ch = in_ch
        self.num_heads = num_heads
        self.head_dim = in_ch // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.GroupNorm(num_groups=min(gn_groups, in_ch), num_channels=in_ch)

        self.qkv = nn.Conv3d(in_ch, 3 * in_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.proj = nn.Conv3d(in_ch, in_ch, kernel_size=1, stride=1, padding=0, bias=True)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.norm2 = nn.GroupNorm(num_groups=min(gn_groups, in_ch), num_channels=in_ch)

        hidden = int(in_ch * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv3d(in_ch, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Conv3d(hidden, in_ch, kernel_size=1, bias=True),
            nn.Dropout(proj_drop),
        )

        self.initialize()

    def initialize(self):
        init.xavier_uniform_(self.qkv.weight)
        init.zeros_(self.qkv.bias)
        init.xavier_uniform_(self.proj.weight, gain=1e-5)
        init.zeros_(self.proj.bias)

        for m in self.mlp:
            if isinstance(m, nn.Conv3d):
                init.xavier_uniform_(m.weight)
                init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W, D)
        """
        B, C, H, W, D = x.shape
        N = H * W * D

        h = self.norm1(x)
        qkv = self.qkv(h)  # (B, 3C, H, W, D)

        qkv = qkv.view(B, 3, self.num_heads, self.head_dim, N).permute(0, 1, 2, 4, 3)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each: (B, heads, N, head_dim)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)  # (B, heads, N, head_dim)
        out = out.transpose(2, 3).contiguous().view(B, C, N)  # (B, C, N)
        out = out.view(B, C, H, W, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        x = x + out  # residual

        h2 = self.norm2(x)
        x = x + self.mlp(h2)  # residual

        return x


class Block(nn.Module):
    def __init__(self, in_channels, features, name, attn = False):
        super().__init__()

        self.conv1 =  nn.Conv3d(in_channels=in_channels, out_channels=features, kernel_size=3, padding=1)

        self.norm1 = nn.InstanceNorm3d(num_features=in_channels)

        self.conv2 = nn.Conv3d(in_channels=features, out_channels=features, kernel_size=3, padding=1)

        self.norm2 = nn.InstanceNorm3d(num_features=features)

        self.Relu  = nn.LeakyReLU(0.1)

        self.shortcut = nn.Conv3d(in_channels=in_channels, out_channels=features, kernel_size=1)


        if attn:
            self.attn = AttnBlock(features)
        else:
            self.attn = nn.Identity()

    def forward(self, x):
        h = self.conv1(self.Relu(self.norm1(x)))

        h = self.conv2(self.Relu(self.norm2(h)))

        h = self.attn(h)

        h = h + self.shortcut(x)

        return h


class Single_Unet(nn.Module):
    def __init__(self, in_channels=1, init_features=16, attn1 = False, attn2 = False, attn3 = False):
        super(Single_Unet, self).__init__()

        features = init_features
        self.encoder1 = Block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder2 = Block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder3 = Block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder4 = Block(features * 4, features * 8, name="enc4", attn = attn1)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = Block(features * 8, features * 16, name="bottleneck", attn = attn2)

        self.upconv4 = nn.ConvTranspose3d(
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.decoder4 = Block((features * 8) * 2, features * 8, name="dec4", attn = attn3)
        self.upconv3 = nn.ConvTranspose3d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = Block((features * 4) * 2, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose3d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = Block((features * 2) * 2, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose3d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = Block(features * 2, features, name="dec1")

        self.conv0 = nn.Conv3d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)



    def forward(self, x):
        enc1 = self.encoder1(self.conv0(x))
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return dec1




class Single_Unet_feature(nn.Module):
    def __init__(self, in_channels=1, init_features=16, attn1 = False, attn2 = False, attn3 = False):
        super(Single_Unet_feature, self).__init__()

        features = init_features
        self.encoder1 = Block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder2 = Block(features * 2, features * 2, name="enc2")
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder3 = Block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder4 = Block(features * 4, features * 8, name="enc4", attn = attn1)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = Block(features * 8, features * 16, name="bottleneck", attn = attn2)

        self.upconv4 = nn.ConvTranspose3d(
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.decoder4 = Block((features * 8) * 2, features * 8, name="dec4", attn = attn3)
        self.upconv3 = nn.ConvTranspose3d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = Block((features * 4) * 2, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose3d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = Block((features * 2) * 2, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose3d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = Block(features * 2, features, name="dec1")

        self.conv0 = nn.Conv3d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)



    def forward(self, x, feature):
        enc1 = self.encoder1(self.conv0(x))
        enc2 = self.encoder2(torch.cat((self.pool1(enc1), feature), dim=1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return dec1


class Single_Unet_feature_Upsample(nn.Module):
    def __init__(self, in_channels=1, init_features=16, attn1 = False, attn2 = False, attn3 = False):
        super(Single_Unet_feature_Upsample, self).__init__()

        features = init_features
        self.encoder1 = Block(in_channels + features, features, name="enc1")
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder2 = Block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder3 = Block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoder4 = Block(features * 4, features * 8, name="enc4", attn = attn1)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = Block(features * 8, features * 16, name="bottleneck", attn = attn2)

        self.upconv4 = nn.ConvTranspose3d(
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.decoder4 = Block((features * 8) * 2, features * 8, name="dec4", attn = attn3)
        self.upconv3 = nn.ConvTranspose3d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = Block((features * 4) * 2, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose3d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = Block((features * 2) * 2, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose3d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = Block(features * 2, features, name="dec1")

        self.conv0 = nn.Conv3d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)



    def forward(self, x, feature):
        enc1 = self.encoder1(torch.cat((self.conv0(x), feature), dim=1))
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return dec1


class Multiresolution_Unet_Upsample(nn.Module):

    def __init__(self, in_channels=1, out_channels=34, init_features=16, attn1 = False, attn2 = False, attn3 = False):
        super(Multiresolution_Unet_Upsample, self).__init__()

        features = init_features

        self.upsample1 = nn.ConvTranspose3d(features * 1, features * 1, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose3d(features * 1, features * 1, kernel_size=2, stride=2)
        self.upsample3 = nn.ConvTranspose3d(features * 1, features * 1, kernel_size=2, stride=2)
        self.upsample4 = nn.ConvTranspose3d(features * 1, features * 1, kernel_size=2, stride=2)

        self.conv0 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv1 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv2 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv3 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv4 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)

        self.unet0 = Single_Unet(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet1 = Single_Unet_feature_Upsample(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet2 = Single_Unet_feature_Upsample(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet3 = Single_Unet_feature_Upsample(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet4 = Single_Unet_feature_Upsample(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)




    def forward(self, v0, v1, v2, v3, v4, coords1, coords2, coords3, coords4):
        dec0 = self.unet0(v0)

        fea1 = torch.cat([dec0[i:i+1, :, coords1[i,0] : coords1[i,0] + dec0.shape[-1] // 2, coords1[i,1] : coords1[i,1] + dec0.shape[-1] // 2, coords1[i,2] : coords1[i,2] + dec0.shape[-1] // 2] for i in range(dec0.shape[0])], dim = 0)
        fea1 = self.upsample1(fea1)


        dec1 = self.unet1(v1, fea1)

        fea2 = torch.cat([dec1[i:i+1, :, coords2[i,0] : coords2[i,0] + dec1.shape[-1] // 2, coords2[i,1] : coords2[i,1] + dec1.shape[-1] // 2, coords2[i,2] : coords2[i,2] + dec1.shape[-1] // 2] for i in range(dec1.shape[0])], dim = 0)
        fea2 = self.upsample2(fea2)


        dec2 = self.unet2(v2, fea2)

        fea3 = torch.cat([dec2[i:i+1, :, coords3[i,0] : coords3[i,0] + dec2.shape[-1] // 2, coords3[i,1] : coords3[i,1] + dec2.shape[-1] // 2, coords3[i,2] : coords3[i,2] + dec2.shape[-1] // 2] for i in range(dec2.shape[0])], dim = 0)
        fea3 = self.upsample3(fea3)


        dec3 = self.unet3(v3, fea3)

        fea4 = torch.cat([dec3[i:i+1, :, coords4[i,0] : coords4[i,0] + dec3.shape[-1] // 2, coords4[i,1] : coords4[i,1] + dec3.shape[-1] // 2, coords4[i,2] : coords4[i,2] + dec3.shape[-1] // 2] for i in range(dec3.shape[0])], dim = 0)
        fea4 = self.upsample4(fea4)


        dec4 = self.unet4(v4, fea4)


        return torch.nn.functional.softmax(self.conv0(dec0), dim=1), torch.nn.functional.softmax(self.conv1(dec1), dim=1), torch.nn.functional.softmax(self.conv2(dec2), dim=1), torch.nn.functional.softmax(self.conv3(dec3), dim=1), torch.nn.functional.softmax(self.conv4(dec4), dim=1)


class Multiresolution_Unet(nn.Module):

    def __init__(self, in_channels=1, out_channels=34, init_features=16, attn1 = False, attn2 = False, attn3 = False):
        super(Multiresolution_Unet, self).__init__()

        features = init_features

        self.conv0 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv1 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv2 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv3 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)
        self.conv4 = nn.Conv3d(in_channels=features * 1, out_channels=out_channels, kernel_size=1)

        self.unet0 = Single_Unet(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet1 = Single_Unet_feature(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet2 = Single_Unet_feature(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet3 = Single_Unet_feature(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)
        self.unet4 = Single_Unet_feature(in_channels=in_channels, init_features=init_features, attn1 = attn1, attn2 = attn2, attn3 = attn3)




    def forward(self, v0, v1, v2, v3, v4, coords1, coords2, coords3, coords4):
        dec0 = self.unet0(v0)

        fea1 = torch.cat([dec0[i:i+1, :, coords1[i,0] : coords1[i,0] + dec0.shape[-1] // 2, coords1[i,1] : coords1[i,1] + dec0.shape[-1] // 2, coords1[i,2] : coords1[i,2] + dec0.shape[-1] // 2] for i in range(dec0.shape[0])], dim = 0)


        dec1 = self.unet1(v1, fea1)

        fea2 = torch.cat([dec1[i:i+1, :, coords2[i,0] : coords2[i,0] + dec1.shape[-1] // 2, coords2[i,1] : coords2[i,1] + dec1.shape[-1] // 2, coords2[i,2] : coords2[i,2] + dec1.shape[-1] // 2] for i in range(dec1.shape[0])], dim = 0)


        dec2 = self.unet2(v2, fea2)

        fea3 = torch.cat([dec2[i:i+1, :, coords3[i,0] : coords3[i,0] + dec2.shape[-1] // 2, coords3[i,1] : coords3[i,1] + dec2.shape[-1] // 2, coords3[i,2] : coords3[i,2] + dec2.shape[-1] // 2] for i in range(dec2.shape[0])], dim = 0)


        dec3 = self.unet3(v3, fea3)

        fea4 = torch.cat([dec3[i:i+1, :, coords4[i,0] : coords4[i,0] + dec3.shape[-1] // 2, coords4[i,1] : coords4[i,1] + dec3.shape[-1] // 2, coords4[i,2] : coords4[i,2] + dec3.shape[-1] // 2] for i in range(dec3.shape[0])], dim = 0)


        dec4 = self.unet4(v4, fea4)


        return torch.nn.functional.softmax(self.conv0(dec0), dim=1), torch.nn.functional.softmax(self.conv1(dec1), dim=1), torch.nn.functional.softmax(self.conv2(dec2), dim=1), torch.nn.functional.softmax(self.conv3(dec3), dim=1), torch.nn.functional.softmax(self.conv4(dec4), dim=1)

