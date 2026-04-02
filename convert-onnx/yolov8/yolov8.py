import torch
import torch.nn as nn
import math

# YOLOv8 基础模块
class Conv(nn.Module):
    """Standard convolution with BN + SiLU activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    """Standard bottleneck for YOLOv8"""
    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.cv2 = Conv(hidden_channels, out_channels, 3, 1, groups=groups)
        self.add = shortcut and in_channels == out_channels
    
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    """C2f module for YOLOv8 - CSP bottleneck with 2 convolutions"""
    def __init__(self, in_channels, out_channels, n=1, shortcut=False, groups=1, expansion=0.5):
        super().__init__()
        self.c = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, out_channels, 1, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, groups, expansion=1.0) for _ in range(n))
    
    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv8"""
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

class DFL(nn.Module):
    """Distribution Focal Loss (DFL) module"""
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1
    
    def forward(self, x):
        b, c, a = x.shape
        x = x.view(b, 4, self.c1, a).transpose(2, 1)
        return self.conv(x.softmax(1)).view(b, 4, a)

class YOLOv8Backbone(nn.Module):
    """YOLOv8 Backbone"""
    def __init__(self, width_mult=1.0, depth_mult=1.0):
        super().__init__()
        self.channels = [256, 512, 1024]
        
        # Stem
        self.stem = Conv(3, int(64 * width_mult), 3, 2)
        
        # P2
        self.p2 = nn.Sequential(
            Conv(int(64 * width_mult), int(128 * width_mult), 3, 2),
            C2f(int(128 * width_mult), int(128 * width_mult), n=max(round(3 * depth_mult), 1), shortcut=True)
        )
        
        # P3
        self.p3 = nn.Sequential(
            Conv(int(128 * width_mult), int(256 * width_mult), 3, 2),
            C2f(int(256 * width_mult), int(256 * width_mult), n=max(round(6 * depth_mult), 1), shortcut=True)
        )
        
        # P4
        self.p4 = nn.Sequential(
            Conv(int(256 * width_mult), int(512 * width_mult), 3, 2),
            C2f(int(512 * width_mult), int(512 * width_mult), n=max(round(6 * depth_mult), 1), shortcut=True)
        )
        
        # P5
        self.p5 = nn.Sequential(
            Conv(int(512 * width_mult), int(512 * width_mult * 2), 3, 2),
            C2f(int(512 * width_mult * 2), int(512 * width_mult * 2), n=max(round(3 * depth_mult), 1), shortcut=True),
            SPPF(int(512 * width_mult * 2), int(512 * width_mult * 2), 5)
        )
    
    def forward(self, x):
        p2 = self.p2(self.stem(x))
        p3 = self.p3(p2)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return p3, p4, p5

class YOLOv8Neck(nn.Module):
    """YOLOv8 Neck - PANet"""
    def __init__(self, channels, depth_mult=1.0):
        super().__init__()
        c3, c4, c5 = channels
        
        # Top-down path
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2f_up1 = C2f(c5 + c4, c4, n=max(round(3 * depth_mult), 1), shortcut=False)
        self.c2f_up2 = C2f(c4 + c3, c3, n=max(round(3 * depth_mult), 1), shortcut=False)
        
        # Bottom-up path
        self.downsample = Conv(c3, c3, 3, 2)
        self.c2f_down1 = C2f(c4 + c3, c4, n=max(round(3 * depth_mult), 1), shortcut=False)
        self.downsample2 = Conv(c4, c4, 3, 2)
        self.c2f_down2 = C2f(c5 + c4, c5, n=max(round(3 * depth_mult), 1), shortcut=False)
    
    def forward(self, features):
        p3, p4, p5 = features
        
        # Top-down
        f4 = self.c2f_up1(torch.cat([self.upsample(p5), p4], 1))
        f3 = self.c2f_up2(torch.cat([self.upsample(f4), p3], 1))
        
        # Bottom-up
        f4 = self.c2f_down1(torch.cat([self.downsample(f3), f4], 1))
        f5 = self.c2f_down2(torch.cat([self.downsample2(f4), p5], 1))
        
        return f3, f4, f5

class YOLOv8Head(nn.Module):
    """YOLOv8 Detection Head"""
    def __init__(self, num_classes=80, channels=(256, 512, 1024)):
        super().__init__()
        self.nc = num_classes
        self.nl = len(channels)
        self.reg_max = 16
        self.no = num_classes + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        
        c2f_neck = [int(c * 1.0) for c in channels]
        
        # Classification and regression heads
        self.cls_convs = nn.ModuleList(
            nn.Sequential(
                Conv(c, c, 3),
                Conv(c, c, 3),
                nn.Conv2d(c, self.nc, 1)
            ) for c in c2f_neck
        )
        
        self.reg_convs = nn.ModuleList(
            nn.Sequential(
                Conv(c, c, 3),
                Conv(c, c, 3),
                nn.Conv2d(c, 4 * self.reg_max, 1)
            ) for c in c2f_neck
        )
        
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
    
    def forward(self, features):
        cls_outputs = []
        reg_outputs = []
        
        for i, feat in enumerate(features):
            cls_outputs.append(self.cls_convs[i](feat))
            reg_outputs.append(self.reg_convs[i](feat))
        
        return cls_outputs, reg_outputs

class My_YOLOv8(nn.Module):
    """Complete YOLOv8 Model"""
    def __init__(self, num_classes=80, width_mult=1.0, depth_mult=1.0, training=False):
        super().__init__()
        self.num_classes = num_classes
        self.training = training
        
        # Scale channels based on model size
        if width_mult == 0.25:  # n
            channels = [64, 128, 256]
        elif width_mult == 0.50:  # s
            channels = [128, 256, 512]
        elif width_mult == 0.75:  # m
            channels = [192, 384, 576]
        elif width_mult == 1.0:  # l
            channels = [256, 512, 768]
        else:  # x
            channels = [384, 768, 1152]
        
        self.backbone = YOLOv8Backbone(width_mult, depth_mult)
        self.neck = YOLOv8Neck(channels, depth_mult)
        self.head = YOLOv8Head(num_classes, channels)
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
            
            # Reshape
            cls_pred = cls_feat.permute(0, 2, 3, 1).contiguous().view(bs, -1, self.num_classes)
            reg_pred = reg_feat.permute(0, 2, 3, 1).contiguous().view(bs, -1, 4 * self.reg_max)
            
            # Decode boxes
            reg_pred = reg_pred.view(bs, -1, 4, self.reg_max).softmax(-1)
            reg_pred = self.head.dfl(reg_pred)
            
            # Apply sigmoid to classification
            cls_pred = cls_pred.sigmoid()
            
            # Calculate stride
            stride = torch.tensor([img_size[0] / ny, img_size[1] / nx]).to(cls_feat.device)
            
            # Decode box coordinates
            xy = (reg_pred[..., :2] + grid.squeeze(0).squeeze(0)) * stride[None, None, :]
            wh = reg_pred[..., 2:] * stride[None, None, :]
            boxes = torch.cat([xy - wh / 2, xy + wh / 2], dim=-1)
            
            all_boxes.append(torch.cat([boxes, cls_pred], dim=-1))
        
        return torch.cat(all_boxes, dim=1)


# Model variants
def yolov8n(num_classes=80, training=False):
    return My_YOLOv8(num_classes, width_mult=0.25, depth_mult=0.33, training=training)

def yolov8s(num_classes=80, training=False):
    return My_YOLOv8(num_classes, width_mult=0.50, depth_mult=0.33, training=training)

def yolov8m(num_classes=80, training=False):
    return My_YOLOv8(num_classes, width_mult=0.75, depth_mult=0.67, training=training)

def yolov8l(num_classes=80, training=False):
    return My_YOLOv8(num_classes, width_mult=1.0, depth_mult=1.0, training=training)

def yolov8x(num_classes=80, training=False):
    return My_YOLOv8(num_classes, width_mult=1.25, depth_mult=1.0, training=training)
