import torch
import argparse
import cv2
from rtmdet import My_RTMDet

class RTMDetExport(torch.nn.Module):
    """Wrapper for RTMDet ONNX export"""
    def __init__(self, model, num_classes=80):
        super().__init__()
        self.model = model
        self.num_classes = num_classes
    
    def forward(self, x):
        # Get backbone features
        p3, p4, p5 = self.model.backbone(x)
        
        # Neck
        f3, f4, f5 = self.model.neck((p3, p4, p5))
        features = [f3, f4, f5]
        
        # Head
        cls_outputs = []
        reg_outputs = []
        
        for i, feat in enumerate(features):
            cls_out = self.model.head.cls_pred[i](self.model.head.cls_convs[i](feat))
            reg_out = self.model.head.reg_pred[i](self.model.head.reg_convs[i](feat))
            
            # Apply sigmoid to classification
            cls_out = torch.sigmoid(cls_out)
            
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)
        
        return cls_outputs, reg_outputs


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    parser = argparse.ArgumentParser()
    parser.add_argument('--net_type', default='rtmdet_s', 
                       choices=['rtmdet_tiny', 'rtmdet_s', 'rtmdet_m', 'rtmdet_l', 'rtmdet_x'])
    parser.add_argument('--num_classes', default=80, type=int)
    parser.add_argument('--img_size', default=640, type=int)
    args = parser.parse_args()
    
    print(f"Exporting {args.net_type} with {args.num_classes} classes")
    
    # Create model
    width_mult_map = {
        'rtmdet_tiny': 0.375, 'rtmdet_s': 0.5, 'rtmdet_m': 0.75,
        'rtmdet_l': 1.0, 'rtmdet_x': 1.25
    }
    depth_mult_map = {
        'rtmdet_tiny': 0.33, 'rtmdet_s': 0.33, 'rtmdet_m': 0.67,
        'rtmdet_l': 1.0, 'rtmdet_x': 1.0
    }
    
    model = My_RTMDet(
        num_classes=args.num_classes,
        width_mult=width_mult_map[args.net_type],
        depth_mult=depth_mult_map[args.net_type],
        training=False
    ).to(device).eval()
    
    # Load weights if available
    pth_file = f'{args.net_type}_param.pth'
    try:
        state_dict = torch.load(pth_file, map_location=device)
        # Filter out anchor-related keys if present
        filtered_state = {k: v for k, v in state_dict.items() 
                         if 'anchor' not in k.lower()}
        model.load_state_dict(filtered_state, strict=False)
        print(f"Loaded weights from {pth_file}")
    except FileNotFoundError:
        print(f"No weight file found at {pth_file}, using random initialization")
    
    # Wrap for export
    export_model = RTMDetExport(model, args.num_classes).to(device).eval()
    
    # Export to ONNX
    output_onnx = f'{args.net_type}.onnx'
    dummy_input = torch.randn(1, 3, args.img_size, args.img_size).to(device)
    
    torch.onnx.export(
        export_model,
        dummy_input,
        output_onnx,
        verbose=False,
        opset_version=12,
        input_names=['images'],
        output_names=['cls_out0', 'cls_out1', 'cls_out2', 'reg_out0', 'reg_out1', 'reg_out2'],
        dynamic_axes={
            'images': {0: 'batch', 2: 'height', 3: 'width'},
        }
    )
    
    print(f'Convert {output_onnx} to ONNX finished!!!')
    
    # Verify ONNX model
    try:
        net = cv2.dnn.readNet(output_onnx)
        print('Read ONNX success')
    except Exception as e:
        print(f'Read failed: {e}')
