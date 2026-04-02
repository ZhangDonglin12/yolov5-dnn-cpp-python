import torch
import torch.nn as nn
import math

# RTMDet 基础模块
class Conv(nn.Module):
    """Convolution with BN and SiLU activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DWConv(nn.Module):
    """Depthwise convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.dwconv = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, 
                                groups=in_channels, bias=False)
        self.pwconv = nn.Conv2d(in_channels, out_channels, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.pwconv(self.dwconv(x))))

class CSPLayer(nn.Module):
    """CSP Layer for RTMDet"""
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.cv2 = Conv(in_channels, hidden_channels, 1, 1)
        self.m = nn.Sequential(*[Bottleneck(hidden_channels, hidden_channels, shortcut) for _ in range(n)])
        self.cv3 = Conv(2 * hidden_channels, out_channels, 1, 1)
    
    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))

class Bottleneck(nn.Module):
    """Standard bottleneck"""
    def __init__(self, in_channels, out_channels, shortcut=True):
        super().__init__()
        self.cv1 = Conv(in_channels, out_channels, 3, 1)
        self.cv2 = Conv(out_channels, out_channels, 3, 1)
        self.add = shortcut and in_channels == out_channels
    
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class CSPNeXtBlock(nn.Module):
    """CSPNeXt block for RTMDet backbone"""
    def __init__(self, in_channels, out_channels, kernel_size=5, expand_ratio=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expand_ratio)
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = nn.Sequential(
            DWConv(hidden_channels, hidden_channels, kernel_size),
            DWConv(hidden_channels, hidden_channels, kernel_size),
            DWConv(hidden_channels, hidden_channels, kernel_size),
            DWConv(hidden_channels, hidden_channels, kernel_size),
        )
        self.conv3 = Conv(hidden_channels, out_channels, 1, 1)
    
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        return out + identity

class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast"""
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        c_ = in_channels // 2
        self.cv1 = Conv(in_channels, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    
    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], 1))

class RTMDetBackbone(nn.Module):
    """RTMDet Backbone based on CSPNeXt"""
    def __init__(self, depth_mult=1.0, width_mult=1.0):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            Conv(3, int(32 * width_mult), 3, 2),
            Conv(int(32 * width_mult), int(32 * width_mult), 3, 1),
            Conv(int(32 * width_mult), int(64 * width_mult), 3, 2),
        )
        
        # Stage 2 (P3)
        self.stage2 = nn.Sequential(
            CSPNeXtBlock(int(64 * width_mult), int(128 * width_mult)),
            *[CSPNeXtBlock(int(128 * width_mult), int(128 * width_mult)) 
              for _ in range(max(round(3 * depth_mult), 1))]
        )
        
        # Stage 3 (P4)
        self.stage3 = nn.Sequential(
            Conv(int(128 * width_mult), int(256 * width_mult), 3, 2),
            CSPNeXtBlock(int(256 * width_mult), int(256 * width_mult)),
            *[CSPNeXtBlock(int(256 * width_mult), int(256 * width_mult)) 
              for _ in range(max(round(3 * depth_mult), 1))]
        )
        
        # Stage 4 (P5)
        self.stage4 = nn.Sequential(
            Conv(int(256 * width_mult), int(512 * width_mult), 3, 2),
            CSPNeXtBlock(int(512 * width_mult), int(512 * width_mult)),
            *[CSPNeXtBlock(int(512 * width_mult), int(512 * width_mult)) 
              for _ in range(max(round(3 * depth_mult), 1))],
            SPPF(int(512 * width_mult), int(512 * width_mult), 5)
        )
        
        self.channels = [int(128 * width_mult), int(256 * width_mult), int(512 * width_mult)]
    
    def forward(self, x):
        x = self.stem(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p3, p4, p5

class RTMDetNeck(nn.Module):
    """RTMDet Neck - PANet with CSP layers"""
    def __init__(self, channels, depth_mult=1.0):
        super().__init__()
        c3, c4, c5 = channels
        
        # Top-down path
        self.reduce_conv5 = Conv(c5, c4, 1, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.top_down_csp = CSPLayer(c4 * 2, c4, max(round(3 * depth_mult), 1), shortcut=False)
        
        self.reduce_conv4 = Conv(c4, c3, 1, 1)
        self.top_down_csp2 = CSPLayer(c3 * 2, c3, max(round(3 * depth_mult), 1), shortcut=False)
        
        # Bottom-up path
        self.downsample_conv3 = Conv(c3, c3, 3, 2)
        self.bottom_up_csp = CSPLayer(c3 + c4, c4, max(round(3 * depth_mult), 1), shortcut=False)
        
        self.downsample_conv4 = Conv(c4, c4, 3, 2)
        self.bottom_up_csp2 = CSPLayer(c4 + c5, c5, max(round(3 * depth_mult), 1), shortcut=False)
    
    def forward(self, features):
        p3, p4, p5 = features
        
        # Top-down
        f4 = self.top_down_csp(torch.cat([self.upsample(self.reduce_conv5(p5)), p4], 1))
        f3 = self.top_down_csp2(torch.cat([self.upsample(self.reduce_conv4(f4)), p3], 1))
        
        # Bottom-up
        f4 = self.bottom_up_csp(torch.cat([self.downsample_conv3(f3), f4], 1))
        f5 = self.bottom_up_csp2(torch.cat([self.downsample_conv4(f4), p5], 1))
        
        return f3, f4, f5

class RTMHead(nn.Module):
    """RTMDet Detection Head - Decoupled head"""
    def __init__(self, num_classes=80, channels=(128, 256, 512)):
        super().__init__()
        self.num_classes = num_classes
        self.nl = len(channels)
        
        # Classification and regression convolutions for each scale
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_pred = nn.ModuleList()
        self.reg_pred = nn.ModuleList()
        
        for c in channels:
            self.cls_convs.append(nn.Sequential(
                Conv(c, c, 3),
                Conv(c, c, 3)
            ))
            self.reg_convs.append(nn.Sequential(
                Conv(c, c, 3),
                Conv(c, c, 3)
            ))
            self.cls_pred.append(nn.Conv2d(c, self.num_classes, 1))
            self.reg_pred.append(nn.Conv2d(c, 4, 1))
    
    def forward(self, features):
        cls_outputs = []
        reg_outputs = []
        
        for i, feat in enumerate(features):
            cls_out = self.cls_pred(self.cls_convs[i](feat))
            reg_out = self.reg_pred(self.reg_convs[i](feat))
            
            # Apply sigmoid to classification
            cls_out = torch.sigmoid(cls_out)
            
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)
        
        return cls_outputs, reg_outputs

class My_RTMDet(nn.Module):
    """Complete RTMDet Model"""
    def __init__(self, num_classes=80, depth_mult=1.0, width_mult=1.0, training=False):
        super().__init__()
        self.num_classes = num_classes
        self.training = training
        
        # Scale channels based on model size
        if width_mult == 0.375:  # tiny
            channels = [48, 96, 192]
        elif width_mult == 0.5:  # small
            channels = [96, 192, 384]
        elif width_mult == 0.75:  # medium
            channels = [128, 256, 512]
        elif width_mult == 1.0:  # large
            channels = [256, 512, 768]
        else:  # custom
            channels = [int(128 * width_mult), int(256 * width_mult), int(512 * width_mult)]
        
        self.backbone = RTMDetBackbone(depth_mult, width_mult)
        self.neck = RTMDetNeck(channels, depth_mult)
        self.head = RTMHead(num_classes, channels)
        self.yolo_layers = type('obj', (object,), {'ch': channels})()
    
    def forward(self, x):
        backbone_out = self.backbone(x)
        neck_out = self.neck(backbone_out)
        cls_out, reg_out = self.head(neck_out)
        
        if self.training:
            return cls_out, reg_out
        
        # For inference, decode predictions
        return self._decode_predictions(cls_out, reg_out, x.shape[2:])
    
    def _decode_predictions(self, cls_outputs, reg_outputs, img_size):
        """Decode network outputs to bounding boxes"""
        all_boxes = []
        
        for i, (cls_feat, reg_feat) in enumerate(zip(cls_outputs, reg_outputs)):
            bs, _, ny, nx = cls_feat.shape
            
            # Generate grid
            xv, yv = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing='xy')
            grid = torch.stack([xv, yv], dim=-1).to(cls_feat.device).float().view(1, 1, ny, nx, 2)
            
            # Calculate stride
            stride_h = img_size[0] / ny
            stride_w = img_size[1] / nx
            stride = torch.tensor([stride_w, stride_h]).to(cls_feat.device)
            
            # Reshape
            cls_pred = cls_feat.permute(0, 2, 3, 1).contiguous().view(bs, -1, self.num_classes)
            reg_pred = reg_feat.permute(0, 2, 3, 1).contiguous().view(bs, -1, 4)
            
            # Decode box coordinates
            lt = (grid.squeeze(0).squeeze(0) - reg_pred[..., :2]) * stride
            rb = (grid.squeeze(0).squeeze(0) + reg_pred[..., 2:]) * stride
            
            boxes = torch.cat([lt, rb], dim=-1)
            all_boxes.append(torch.cat([boxes, cls_pred], dim=-1))
        
        return torch.cat(all_boxes, dim=1)


# Model variants
def rtmdet_tiny(num_classes=80, training=False):
    return My_RTMDet(num_classes, depth_mult=0.33, width_mult=0.375, training=training)

def rtmdet_s(num_classes=80, training=False):
    return My_RTMDet(num_classes, depth_mult=0.33, width_mult=0.5, training=training)

def rtmdet_m(num_classes=80, training=False):
    return My_RTMDet(num_classes, depth_mult=0.67, width_mult=0.75, training=training)

def rtmdet_l(num_classes=80, training=False):
    return My_RTMDet(num_classes, depth_mult=1.0, width_mult=1.0, training=training)

def rtmdet_x(num_classes=80, training=False):
    return My_RTMDet(num_classes, depth_mult=1.0, width_mult=1.25, training=training)
