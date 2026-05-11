import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class DetailBranch(nn.Module):
    def __init__(self):
        super(DetailBranch, self).__init__()
        self.S1 = nn.Sequential(
            ConvBNReLU(3, 64, ks=3, stride=2, padding=1),
            ConvBNReLU(64, 64, ks=3, stride=1, padding=1),
        )
        self.S2 = nn.Sequential(
            ConvBNReLU(64, 64, ks=3, stride=2, padding=1),
            ConvBNReLU(64, 64, ks=3, stride=1, padding=1),
            ConvBNReLU(64, 64, ks=3, stride=1, padding=1),
        )
        self.S3 = nn.Sequential(
            ConvBNReLU(64, 128, ks=3, stride=2, padding=1),
            ConvBNReLU(128, 128, ks=3, stride=1, padding=1),
            ConvBNReLU(128, 128, ks=3, stride=1, padding=1),
        )

    def forward(self, x):
        feat = self.S1(x)
        feat = self.S2(feat)
        feat = self.S3(feat)
        return feat

class StemBlock(nn.Module):
    def __init__(self):
        super(StemBlock, self).__init__()
        self.conv = ConvBNReLU(3, 16, 3, stride=2)
        self.left = nn.Sequential(
            ConvBNReLU(16, 8, 1, stride=1, padding=0),
            ConvBNReLU(8, 16, 3, stride=2),
        )
        self.right = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.fuse = ConvBNReLU(32, 16, 3, stride=1)

    def forward(self, x):
        feat = self.conv(x)
        feat_left = self.left(feat)
        feat_right = self.right(feat)
        feat = torch.cat([feat_left, feat_right], dim=1)
        feat = self.fuse(feat)
        return feat

class CEBlock(nn.Module):
    def __init__(self):
        super(CEBlock, self).__init__()
        self.bn = nn.BatchNorm2d(128)
        self.conv_gap = ConvBNReLU(128, 128, 1, stride=1, padding=0)
        self.conv_last = ConvBNReLU(128, 128, 3, stride=1)

    def forward(self, x):
        feat = torch.mean(x, dim=(2, 3), keepdim=True)
        feat = self.bn(feat)
        feat = self.conv_gap(feat)
        feat = x + feat
        feat = self.conv_last(feat)
        return feat

class GelBlock(nn.Module):
    def __init__(self, in_chan, out_chan, exp_ratio=6):
        super(GelBlock, self).__init__()
        mid_chan = in_chan * exp_ratio
        self.conv1 = ConvBNReLU(in_chan, mid_chan, 3, stride=1)
        self.dwconv = nn.Sequential(
            nn.Conv2d(mid_chan, mid_chan, kernel_size=3, stride=1, padding=1, groups=mid_chan, bias=False),
            nn.BatchNorm2d(mid_chan),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_chan, out_chan, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_chan),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        feat = self.conv1(x)
        feat = self.dwconv(feat)
        feat = self.conv2(feat)
        feat = feat + x
        return self.relu(feat)

class SemanticBranch(nn.Module):
    def __init__(self):
        super(SemanticBranch, self).__init__()
        self.S1S2 = StemBlock()
        self.S3 = nn.Sequential(
            GelBlock(16, 16),
            GelBlock(16, 16),
        )
        self.S4 = nn.Sequential(
            ConvBNReLU(16, 64, 3, stride=2),
            GelBlock(64, 64),
            GelBlock(64, 64),
        )
        self.S5_4 = nn.Sequential(
            ConvBNReLU(64, 128, 3, stride=2),
            GelBlock(128, 128),
            GelBlock(128, 128),
            GelBlock(128, 128),
            GelBlock(128, 128),
        )
        self.S5_5 = CEBlock()

    def forward(self, x):
        feat2 = self.S1S2(x)
        feat3 = self.S3(feat2)
        feat4 = self.S4(feat3)
        feat5 = self.S5_4(feat4)
        feat5 = self.S5_5(feat5)
        return feat2, feat3, feat4, feat5

class BGA(nn.Module):
    def __init__(self):
        super(BGA, self).__init__()
        self.left1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
        )
        self.left2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1, ceil_mode=False)
        )
        self.right1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
        )
        self.right2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_d, x_s):
        # x_d is detail branch (larger resolution)
        # x_s is semantic branch (smaller resolution)
        left1 = self.left1(x_d)
        left2 = self.left2(x_d)
        right1 = self.right1(x_s)
        right2 = self.right2(x_s)
        
        # FIX: Interpolate right (small) to match left (large)
        if left1.size()[2:] != right1.size()[2:]:
            right1 = F.interpolate(right1, size=left1.size()[2:], mode='bilinear', align_corners=True)
            right2 = F.interpolate(right2, size=left2.size()[2:], mode='bilinear', align_corners=True)

        left = left1 * torch.sigmoid(right1)
        right = left2 * torch.sigmoid(right2)
        
        # Upsample right again just to be safe before adding
        right = F.interpolate(right, size=left.size()[2:], mode='bilinear', align_corners=True)
        
        out = self.conv(left + right)
        return out

class SegmentHead(nn.Module):
    def __init__(self, in_chan, n_classes, mid_chan=1024):
        super(SegmentHead, self).__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, 3, stride=1)
        self.drop = nn.Dropout(0.1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x, size=None):
        feat = self.conv(x)
        feat = self.drop(feat)
        feat = self.conv_out(feat)
        if size is not None:
            feat = F.interpolate(feat, size=size, mode='bilinear', align_corners=True)
        return feat

class BiSeNetV2(nn.Module):
    def __init__(self, n_classes, output_aux=True):
        super(BiSeNetV2, self).__init__()
        self.output_aux = output_aux
        self.detail = DetailBranch()
        self.segment = SemanticBranch()
        self.bga = BGA()
        
        self.head = SegmentHead(128, n_classes, 1024)
        if self.output_aux:
            self.aux2 = SegmentHead(16, n_classes, 16)
            self.aux3 = SegmentHead(32, n_classes, 64)
            self.aux4 = SegmentHead(64, n_classes, 256)
            self.aux5 = SegmentHead(128, n_classes, 1024)

    def forward(self, x):
        size = x.size()[2:]
        feat_d = self.detail(x)
        feat2, feat3, feat4, feat5 = self.segment(x)
        feat_head = self.bga(feat_d, feat5)

        logits = self.head(feat_head, size)
        
        if self.output_aux:
            logits_aux2 = self.aux2(feat2, size)
            logits_aux3 = self.aux3(feat3, size)
            logits_aux4 = self.aux4(feat4, size)
            logits_aux5 = self.aux5(feat5, size)
            return logits, logits_aux2, logits_aux3, logits_aux4, logits_aux5
        
        return logits
