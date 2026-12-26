import torch
import torch.nn as nn

NUM_CLASSES = 8

# ── MODEL COMPONENTS ────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels//reduction,1,bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels,1,bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
    def forward(self, x):
        avg = self.fc(self.avg(x))
        mx  = self.fc(self.max(x))
        return self.sigmoid(avg+mx)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2,1,kernel_size,padding=kernel_size//2,bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(1,keepdim=True)
        mx,_= x.max(1,keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg,mx],1)))

class CrossModalityAttentionFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # multi-scale RGB
        self.rgb_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        # multi-scale SAR
        self.sar_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        # interaction
        self.rgb2sar = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar2rgb = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        # attention
        self.rgb_ca = ChannelAttention(channels)
        self.rgb_sa = SpatialAttention()
        self.sar_ca = ChannelAttention(channels)
        self.sar_sa = SpatialAttention()
        self.cross_ca= ChannelAttention(channels*2)
        self.cross_sa= SpatialAttention()
        # enhancement
        self.rgb_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
        self.sar_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
        # fusion + gating
        self.fuse = nn.Sequential(nn.Conv2d(channels*2,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                  nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.gate = nn.Sequential(nn.Conv2d(channels*2,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels,2,1), nn.Sigmoid())
        self.dropout = nn.Dropout2d(0.1)
    def forward(self, rgb, sar):
        r1 = self.rgb_b1(rgb); r2 = self.rgb_b2(rgb); r3 = self.rgb_b3(rgb)
        s1 = self.sar_b1(sar); s2 = self.sar_b2(sar); s3 = self.sar_b3(sar)
        rm = self.rgb_agg(torch.cat([r1,r2,r3],1))
        sm = self.sar_agg(torch.cat([s1,s2,s3],1))
        rc = self.rgb2sar(rm); sc = self.sar2rgb(sm)
        r_att = rc * self.rgb_ca(rc) * self.rgb_sa(rc)
        s_att = sc * self.sar_ca(sc) * self.sar_sa(sc)
        re = rgb + self.dropout(self.rgb_en(r_att))
        se = sar + self.dropout(self.sar_en(s_att))
        cat = torch.cat([re,se],1)
        ca = self.cross_ca(cat); sa = self.cross_sa(cat)
        cat2 = cat * ca * sa
        g = self.gate(cat2)
        gr = re * g[:,0:1]
        gs = se * g[:,1:2]
        fused = self.fuse(torch.cat([gr,gs],1))
        return fused

class DeepEncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_se=True):
        super().__init__()
        mid = out_ch//2
        self.conv1 = nn.Conv2d(in_ch, mid,3,padding=1); self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid,3,padding=1); self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out_ch,3,padding=1); self.bn3 = nn.BatchNorm2d(out_ch)
        self.short = nn.Sequential()
        if in_ch!=out_ch:
            self.short = nn.Sequential(nn.Conv2d(in_ch,out_ch,1), nn.BatchNorm2d(out_ch))
        self.use_se = use_se
        if use_se:
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(out_ch,out_ch//16,1), nn.ReLU(),
                                     nn.Conv2d(out_ch//16,out_ch,1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(0.1)
    def forward(self, x):
        res = self.short(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.use_se:
            out = out * self.se(out)
        out = self.relu(out+res)
        return self.drop(out)

class CLAIRE(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.rgb1 = DeepEncoderBlock(4,64); self.rgb2 = DeepEncoderBlock(64,128); self.rgb3=DeepEncoderBlock(128,256)
        self.sar1 = DeepEncoderBlock(2,64); self.sar2 = DeepEncoderBlock(64,128); self.sar3=DeepEncoderBlock(128,256)
        self.pool = nn.MaxPool2d(2)
        self.rgb_ref= nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                    nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.sar_ref= nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                    nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.cmaf  = CrossModalityAttentionFusion(256)
        self.up1   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1  = DeepEncoderBlock(256,128)
        self.up2   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2  = DeepEncoderBlock(128,64)
        self.dec3  = DeepEncoderBlock(64,32)
        self.dec4  = DeepEncoderBlock(32,16)
        self.head  = nn.Sequential(nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                                   nn.Conv2d(32,num_classes,1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if isinstance(m, nn.BatchNorm2d): nn.init.constant_(m.weight,1); nn.init.constant_(m.bias,0)
    def forward(self, rgb, sar):
        r = self.pool(self.rgb2(self.pool(self.rgb1(rgb))))
        r = self.rgb_ref(self.rgb3(r))
        s = self.pool(self.sar2(self.pool(self.sar1(sar))))
        s = self.sar_ref(self.sar3(s))
        f = self.cmaf(r,s)
        x = self.dec1(self.up1(f))
        x = self.dec2(self.up2(x))
        x = self.dec3(x)
        x = self.dec4(x)
        return self.head(x)
